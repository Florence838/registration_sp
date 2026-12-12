#!/usr/bin/env python3
"""Config-driven cross-modal H&E to CODEX registration."""
from __future__ import annotations
import argparse, csv, json, logging, re, sys, time, os
from pathlib import Path
import cv2
import numpy as np
import tifffile
import yaml

LOG = logging.getLogger("register_pair")
cv2.setNumThreads(2)
MASK_METHOD_VERSION = "border_connected_dark_v1"

def expand_env(value):
    """Expand ${NAME} and $NAME variables in configuration values."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value

def read_he(path):
    with tifffile.TiffFile(path) as tif:
        s = tif.series[0]; axes = s.axes.upper(); image = s.asarray()
    if axes in {"YXS", "YXC"}: rgb = image[..., :3]
    elif axes in {"CYX", "SYX"} and image.shape[0] >= 3: rgb = np.moveaxis(image[:3], 0, -1)
    else: raise ValueError(f"Unsupported H&E axes/shape: {axes}, {image.shape}")
    if rgb.ndim != 3 or rgb.shape[-1] != 3: raise ValueError(f"Expected RGB H&E, got {rgb.shape}")
    return np.asarray(rgb)

def he_content_mask(rgb, threshold):
    """Remove dark regions connected to the image border, while retaining dark tissue."""
    dark = (rgb.max(axis=2) <= threshold).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark, connectivity=8)
    border = np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
    ]))
    return ~np.isin(labels, border[border != 0])

def read_sp(path, channel, z_indices):
    with tifffile.TiffFile(path) as tif:
        s = tif.series[0]; axes, shape = s.axes.upper(), tuple(s.shape)
        if axes == "CYX":
            if not 0 <= channel < shape[0]: raise ValueError(f"SP channel {channel} outside {shape}")
            pages = [tif.pages[channel].asarray()]
        elif axes in {"ZCYX", "TCYX"}:
            zdim, cdim = shape[:2]
            if not 0 <= channel < cdim: raise ValueError(f"SP channel {channel} outside {shape}")
            zs = list(range(zdim)) if z_indices is None else [int(z) for z in z_indices]
            if not zs or any(z < 0 or z >= zdim for z in zs): raise ValueError(f"Invalid Z indices {zs}")
            pages = [tif.pages[z * cdim + channel].asarray() for z in zs]
        elif axes == "YX": pages = [s.asarray()]
        else: raise ValueError(f"Unsupported SP axes/shape: {axes}, {shape}")
    return np.maximum.reduce(pages)

def robust_u8(image):
    if image.ndim == 2:
        step=max(1,max(image.shape)//1200); lo,hi=np.percentile(image[::step,::step],[.5,99.7])
        return np.uint8(np.clip((image.astype(np.float32)-lo)/max(float(hi-lo),1e-6),0,1)*255)
    out=np.empty(image.shape,np.uint8)
    for c in range(image.shape[-1]):
        p=image[...,c];step=max(1,max(p.shape)//1200);lo,hi=np.percentile(p[::step,::step],[.5,99.7])
        out[...,c]=np.uint8(np.clip((p.astype(np.float32)-lo)/max(float(hi-lo),1e-6),0,1)*255)
    return out

def he_signal(rgb):
    step=max(1,max(rgb.shape[:2])//1000)
    sample=rgb[::step,::step,:].astype(np.float32)
    scale=255.0 if np.percentile(sample,99.9)<=512 else 65535.0
    f=rgb.astype(np.float32)
    od=-np.log(np.clip((f+1)/(scale+1),1e-4,1.0))
    return np.maximum(0,0.650*od[...,0]+0.704*od[...,1]+0.286*od[...,2]).astype(np.float32)

def sp_signal(a):
    a=np.log1p(np.maximum(a.astype(np.float32),0)); lo,hi=np.percentile(a,[1,99.7])
    if hi<=lo: raise ValueError("SP nuclear plane has no usable dynamic range")
    return np.clip((a-lo)/(hi-lo),0,1).astype(np.float32)

def proxies(he,sp,max_side):
    scale=min(1.0,float(max_side)/max(*he.shape,*sp.shape))
    def resize(a):
        h,w=a.shape[:2]; size=(max(1,round(w*scale)),max(1,round(h*scale)))
        return cv2.resize(a,size,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    return resize(he),resize(sp),scale

def structural(a):
    b=cv2.GaussianBlur(a,(0,0),1.1); gx=cv2.Sobel(b,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(b,cv2.CV_32F,0,1,ksize=3)
    v=.55*b+.45*cv2.magnitude(gx,gy); lo,hi=np.percentile(v,[1,99.5])
    return np.clip((v-lo)/max(float(hi-lo),1e-6),0,1).astype(np.float32)

def estimate(fixed,moving,cfg):
    to8=lambda a: np.uint8(np.clip(a,0,1)*255)
    sift=cv2.SIFT_create(nfeatures=int(cfg.get("max_features",16000)),contrastThreshold=.006)
    kf,df=sift.detectAndCompute(to8(structural(fixed)),None); km,dm=sift.detectAndCompute(to8(structural(moving)),None)
    if df is None or dm is None: raise RuntimeError("No SIFT descriptors in one modality")
    matcher=cv2.BFMatcher(cv2.NORM_L2); fwd=matcher.knnMatch(dm,df,k=2); rev=matcher.knnMatch(df,dm,k=2); ratio=float(cfg.get("ratio",.78))
    reverse={m.queryIdx:m.trainIdx for pair in rev if len(pair)==2 for m,n in [pair] if m.distance<ratio*n.distance}
    good=[m for pair in fwd if len(pair)==2 for m,n in [pair] if m.distance<ratio*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
    if len(good)<int(cfg.get("min_matches",8)): raise RuntimeError(f"Only {len(good)} reciprocal SIFT matches")
    src=np.float32([km[m.queryIdx].pt for m in good]); dst=np.float32([kf[m.trainIdx].pt for m in good])
    mat,mask=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=float(cfg.get("ransac_threshold",5)),maxIters=30000,confidence=.999,refineIters=50)
    if mat is None or mask is None: raise RuntimeError("Robust affine estimation failed")
    return mat.astype(np.float32),len(good),int(mask.sum())

def warp(src,mat,target_shape,interpolation=cv2.INTER_LINEAR):
    h,w=target_shape
    return cv2.warpAffine(src,mat,(w,h),flags=interpolation,borderMode=cv2.BORDER_CONSTANT,borderValue=0)

def corr(a,b,mask):
    step=max(1,int(max(a.shape)/600))
    a=a[::step,::step];b=b[::step,::step];mask=mask[::step,::step]
    av,bv=a[mask].astype(np.float32),b[mask].astype(np.float32)
    if av.size<1000 or av.std()<1e-8 or bv.std()<1e-8:return -1.0
    return float(np.corrcoef(av,bv)[0,1])

def score_transform(he,sp,mat):
    aligned=warp(he,mat,sp.shape)
    valid=warp(np.ones(he.shape,np.uint8),mat,sp.shape,cv2.INTER_NEAREST)>0
    if valid.mean()<.15:return -2.0,{"ncc":-1.0,"gradient_ncc":-1.0,"overlap":float(valid.mean())}
    valid=cv2.erode(valid.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    ncc,gncc=corr(aligned,sp,valid),corr(structural(aligned),structural(sp),valid)
    return .65*ncc+.35*gncc,{"ncc":ncc,"gradient_ncc":gncc,"overlap":float(valid.mean())}

def refine_ecc(he,sp,mat,cfg):
    aligned=warp(he,mat,sp.shape)
    try:
        _,delta=cv2.findTransformECC(structural(sp),structural(aligned),np.eye(2,3,dtype=np.float32),
            cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,
            int(cfg.get("ecc_iterations",100)),float(cfg.get("ecc_epsilon",1e-6))),None,3)
        candidates=[]
        for correction in (delta,cv2.invertAffineTransform(delta)):
            composed=np.vstack([correction,[0,0,1]])@np.vstack([mat,[0,0,1]])
            candidate=composed[:2].astype(np.float32); value,metrics=score_transform(he,sp,candidate)
            candidates.append((value,candidate,metrics))
        return max(candidates,key=lambda item:item[0])
    except cv2.error as exc:
        LOG.debug("ECC refinement unavailable: %s",exc)
        value,metrics=score_transform(he,sp,mat)
        return value,mat,metrics

def safe_key(path,suffix):
    stem=path.stem
    if suffix and not stem.endswith(suffix):raise ValueError(f"{path.name} misses suffix {suffix!r}")
    return stem[:-len(suffix)] if suffix else stem

def pair_key(path,ds):
    stem=path.stem
    pattern=ds.get("he_key_regex")
    if pattern:
        match=re.search(pattern,stem,re.I)
        if not match: raise ValueError(f"{path.name} does not match he_key_regex {pattern!r}")
        return re.sub(pattern,ds.get("he_key_replacement",r"\1"),stem,flags=re.I)
    return safe_key(path,str(ds.get("he_suffix","")))

def find_pairs(ds):
    he_dir,sp_dir=Path(ds["he_dir"]),Path(ds["sp_dir"])
    recursive=bool(ds.get("recursive",False)); scan=lambda p:p.rglob("*") if recursive else p.iterdir()
    exts={x.lower() for x in ds.get("extensions",[".tif",".tiff"])}
    hes=sorted(p for p in scan(he_dir) if p.is_file() and p.suffix.lower() in exts)
    sps=sorted(p for p in scan(sp_dir) if p.is_file() and p.suffix.lower() in exts)
    by_key={p.stem:p for p in sps}; pairs=[]; missing=[]
    for hp in hes:
        key=pair_key(hp,ds)
        if ds.get("sample_regex") and not re.search(str(ds["sample_regex"]),key):
            continue
        if key in by_key:pairs.append((key,hp,by_key[key]))
        else:missing.append({"sample":key,"he":str(hp),"error":"matching SP not found"})
    if not pairs:raise RuntimeError(f"No pairs: {he_dir} -> {sp_dir}")
    return pairs,missing

def register_one(key,hp,sp,ds,cfg,root):
    started=time.time(); rgb=read_he(hp)
    t_read_he=time.time()
    nuclear=read_sp(sp,int(ds.get("sp_channel",0)),ds.get("sp_z_indices"))
    t_read_sp=time.time()
    if nuclear.ndim!=2:raise ValueError(f"Expected 2D SP projection, got {nuclear.shape}")
    threshold=int(cfg.get("source_black_threshold",6))
    valid_src=he_content_mask(rgb,threshold)
    target_shape=nuclear.shape; he_shape=rgb.shape[:2]
    # Independently scale each modality. Validation H&E and CODEX grids differ substantially.
    max_side=int(cfg.get("working_max_side",1800))
    he_scale=min(1.0,float(max_side)/max(he_shape)); sp_scale=min(1.0,float(max_side)/max(target_shape))
    # Strided proxies use the exact reciprocal integer stride as their scale.
    # Keep the affine conversion consistent with the pixels actually sampled.
    if he_scale < 0.25: he_scale=1.0/int(round(1.0/he_scale))
    if sp_scale < 0.25: sp_scale=1.0/int(round(1.0/sp_scale))
    def resize(a,scale):
        h,w=a.shape[:2]; size=(max(1,round(w*scale)),max(1,round(h*scale)))
        if scale < 0.25:
            stride=max(1,int(round(1/scale)))
            # The strided view is already at the target working resolution.
            # Avoid a second full-array resize for very large validation TIFFs.
            return np.ascontiguousarray(a[::stride,::stride])
        return cv2.resize(a,size,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    # Downsample RGB before converting to float/OD to bound memory on 11k validation images.
    work_rgb=resize(rgb,he_scale)
    work_he=he_signal(work_rgb)
    work_sp=resize(sp_signal(nuclear),sp_scale)
    t_proxy=time.time()
    try:
        mat,matches,inliers=estimate(work_sp,work_he,cfg)
    except RuntimeError as exc:
        # Same-grid HNSCC pairs can still be registered by identity/ECC when
        # the tissue has too few stable keypoints for reciprocal SIFT.
        if ds.get("assume_same_canvas_coordinates") and work_he.shape==work_sp.shape:
            LOG.warning("%s/%s: %s; testing same-grid identity/ECC baseline",ds["name"],key,exc)
            mat,matches,inliers=None,0,0
        else:
            raise
    min_inliers=int(cfg.get("min_sift_inliers",8)); min_fraction=float(cfg.get("min_sift_inlier_fraction",.20))
    sift_supported=inliers>=min_inliers and inliers/max(matches,1)>=min_fraction
    candidates=[]
    if sift_supported:
        base,base_metrics=score_transform(work_he,work_sp,mat)
        candidates.append((base,mat,base_metrics,"reciprocal_sift_ransac"))
        ecc,ecc_mat,ecc_metrics=refine_ecc(work_he,work_sp,mat,cfg)
        candidates.append((ecc,ecc_mat,ecc_metrics,"reciprocal_sift_ransac+ecc_translation"))
    elif ds.get("assume_same_canvas_coordinates") and work_he.shape==work_sp.shape:
        LOG.warning("%s/%s has weak SIFT support (%d/%d); testing same-grid identity/ECC baseline",ds["name"],key,inliers,matches)
    else:
        raise RuntimeError(f"Weak registration support: {inliers}/{matches} SIFT inliers; need >= {min_inliers} and fraction >= {min_fraction:.2f}")
    if ds.get("assume_same_canvas_coordinates") and work_he.shape==work_sp.shape:
        identity=np.eye(2,3,dtype=np.float32); ident_score,ident_metrics=score_transform(work_he,work_sp,identity)
        candidates.append((ident_score,identity,ident_metrics,"same_grid_identity"))
        ecc,ecc_mat,ecc_metrics=refine_ecc(work_he,work_sp,identity,cfg)
        candidates.append((ecc,ecc_mat,ecc_metrics,"same_grid_identity+ecc_translation"))
    score,mat,metrics,method=max(candidates,key=lambda item:item[0])
    min_score=float(cfg.get("min_registration_score",.03))
    if not np.isfinite(score) or score<min_score:
        raise RuntimeError(f"Registration score {score:.4f} below configured minimum {min_score:.3f}")
    t_estimate=time.time()
    s_he=np.diag([he_scale,he_scale,1.0]); s_sp_inv=np.diag([1/sp_scale,1/sp_scale,1.0])
    full_mat=(s_sp_inv @ np.vstack([mat,[0,0,1]]) @ s_he)[:2].astype(np.float32)
    dst_h,dst_w=target_shape
    # Preserve source pixel values and dtype in the registered image; stretch only previews.
    # Border fill is a display/background value; do not scan the full validation array again.
    white=float(np.iinfo(rgb.dtype).max) if rgb.dtype.kind == "u" else 1.0
    registered=cv2.warpAffine(rgb,full_mat,(dst_w,dst_h),flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,borderValue=(white,white,white))
    valid=cv2.warpAffine(valid_src.astype(np.uint8)*255,full_mat,(dst_w,dst_h),flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    t_warp=time.time()
    outdir=root/str(ds["name"]); outdir.mkdir(parents=True,exist_ok=True)
    out_img=outdir/f"{key}_HE_to_CODEX.tif"; out_mask=outdir/f"{key}_valid_mask.png"
    out_json=outdir/f"{key}_transform.json"; out_preview=outdir/f"{key}_registration_preview.jpg"
    if out_img.exists() and not cfg.get("overwrite",False):raise FileExistsError(f"{out_img} exists (enable overwrite)")
    tifffile.imwrite(out_img,registered,photometric="rgb",metadata={"axes":"YXS"})
    cv2.imwrite(str(out_mask),valid)
    data={"sample":key,"dataset":ds["name"],"moving_he":str(hp),"fixed_sp":str(sp),
        "he_hw":list(he_shape),"sp_hw":[dst_h,dst_w],"he_to_sp_affine_full_resolution":full_mat.tolist(),
        "he_to_sp_affine_working_resolution":mat.tolist(),"he_proxy_scale":he_scale,
        "sp_proxy_scale":sp_scale,"method":method,"registration_quality_pass":True,
        "reciprocal_sift_matches":matches,"sift_inliers":inliers,"registration_score":score,**metrics,
        "source_mask_method":MASK_METHOD_VERSION,"source_valid_fraction":float(valid_src.mean()),"warped_valid_fraction":float((valid>0).mean()),
        "sp_channel":int(ds.get("sp_channel",0)),"sp_z_indices":ds.get("sp_z_indices"),"runtime_sec":round(time.time()-started,2),
        "timing_sec":{"read_he":round(t_read_he-started,2),"read_sp":round(t_read_sp-t_read_he,2),
        "proxy":round(t_proxy-t_read_sp,2),"estimate_and_ecc":round(t_estimate-t_proxy,2),"warp_and_write":round(time.time()-t_estimate,2)}}
    out_json.write_text(json.dumps(data,indent=2),encoding="utf-8")
    # Registration diagnostics only need the working-resolution proxy. Avoid
    # percentile scaling and warping the full-resolution WSI a second time.
    aligned_rgb=warp(robust_u8(work_rgb),mat,work_sp.shape)
    dapi=np.uint8(np.clip(work_sp,0,1)*255); overlay=np.zeros((*work_sp.shape,3),np.uint8)
    overlay[...,0]=dapi; overlay[...,1]=np.uint8(.4*aligned_rgb[...,1]); overlay[...,2]=np.uint8(.4*aligned_rgb[...,2]+.5*dapi)
    contact=np.hstack([aligned_rgb,np.repeat(dapi[...,None],3,axis=2),overlay])
    cv2.imwrite(str(out_preview),cv2.cvtColor(contact,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,92])
    return {"dataset":ds["name"],"sample":key,"he":str(hp),"sp":str(sp),"registered_he":str(out_img),
        "valid_mask":str(out_mask),"transform":str(out_json),"preview":str(out_preview),"status":"ok",**data}

def run(cfg):
    root=Path(cfg["output_root"]);root.mkdir(parents=True,exist_ok=True); rows=[]
    for ds in cfg["datasets"]:
        pairs,missing=find_pairs(ds); LOG.info("%s: %d pairs, %d missing",ds["name"],len(pairs),len(missing))
        rows.extend({"dataset":ds["name"],**r,"status":"failed"} for r in missing)
        for i,(key,hp,sp) in enumerate(pairs,1):
            outdir=Path(cfg["output_root"])/str(ds["name"])
            done=outdir/f"{key}_transform.json"
            image=outdir/f"{key}_HE_to_CODEX.tif"
            mask=outdir/f"{key}_valid_mask.png"
            needs_force_overwrite=False
            if not cfg.get("overwrite",False) and done.is_file() and image.is_file() and mask.is_file():
                try:
                    saved=json.loads(done.read_text(encoding="utf-8"))
                    trusted=(saved.get("registration_quality_pass",False)
                        and saved.get("source_mask_method")==MASK_METHOD_VERSION
                        and int(saved.get("sift_inliers",0))>=int(cfg.get("min_sift_inliers",8))
                        and saved.get("registration_score",-999)>=float(cfg.get("min_registration_score",.03)))
                    # A same-grid baseline can be trustworthy even when its SIFT support is weak.
                    if (saved.get("method","").startswith("same_grid_")
                            and saved.get("registration_quality_pass",False)
                            and saved.get("source_mask_method")==MASK_METHOD_VERSION):trusted=True
                    if not trusted: needs_force_overwrite=True
                    else:
                        row={"dataset":ds["name"],"sample":key,"he":str(hp),"sp":str(sp),
                             "registered_he":str(image),"valid_mask":str(mask),"transform":str(done),
                             "preview":str(outdir/f"{key}_registration_preview.jpg"),"status":"ok",**saved}
                        rows.append(row)
                        LOG.info("[%s %d/%d] %s already complete and passes quality gate; resume skip",ds["name"],i,len(pairs),key)
                        continue
                except Exception as exc:
                    LOG.warning("Cannot resume %s/%s from prior metadata: %s",ds["name"],key,exc)
            old_overwrite=cfg.get("overwrite",False)
            if needs_force_overwrite:cfg["overwrite"]=True
            try:row=register_one(key,hp,sp,ds,cfg,root)
            except Exception as exc:
                LOG.exception("FAILED %s/%s",ds["name"],key)
                row={"dataset":ds["name"],"sample":key,"he":str(hp),"sp":str(sp),"status":"failed","error":repr(exc)}
            finally:cfg["overwrite"]=old_overwrite
            rows.append(row)
            LOG.info("[%s %d/%d] %s %s ncc=%.3f grad=%.3f overlap=%.3f matches=%s inliers=%s runtime=%s timing=%s",ds["name"],i,len(pairs),key,row["status"],row.get("ncc",float("nan")),row.get("gradient_ncc",float("nan")),row.get("overlap",0),row.get("reciprocal_sift_matches","-"),row.get("sift_inliers","-"),row.get("runtime_sec","-"),row.get("timing_sec","-"))
            (root/"registration_progress.json").write_text(json.dumps({"dataset":ds["name"],"processed":i,"total":len(pairs),"last_sample":key,"last_status":row["status"]},indent=2),encoding="utf-8")
    manifest=root/cfg.get("manifest_name","registration_manifest.csv"); fields=sorted({k for r in rows for k in r})
    with manifest.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    summary={"output_root":str(root),"expected_pairs":len(rows),"registered":sum(r.get("status")=="ok" for r in rows),
        "failed_or_unmatched":sum(r.get("status")!="ok" for r in rows),"manifest":str(manifest)}
    summary_name=cfg.get("summary_name","registration_summary.json")
    (root/summary_name).write_text(json.dumps(summary,indent=2),encoding="utf-8")
    LOG.info("SUMMARY %s",json.dumps(summary));return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True,type=Path);p.add_argument("--overwrite",action="store_true");a=p.parse_args()
    cfg=expand_env(yaml.safe_load(a.config.read_text(encoding="utf-8")))
    if a.overwrite:cfg["overwrite"]=True
    out=Path(cfg["output_root"]); log=Path(cfg.get("log_file",out/"registration.log")); log.parent.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(log,encoding="utf-8")])
    return 0 if run(cfg)["failed_or_unmatched"]==0 else 2

if __name__=="__main__":raise SystemExit(main())

