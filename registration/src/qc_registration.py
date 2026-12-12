#!/usr/bin/env python3
"""Dataset-wide multimodal registration QC: masked NCC, local offsets and nuclei."""
import argparse, csv, json, logging, sys, os
from pathlib import Path
import cv2
cv2.setNumThreads(2)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile, yaml
from scipy.spatial import cKDTree

LOG=logging.getLogger("registration_qc")

def expand_env(value):
    """Expand ${NAME} and $NAME variables in configuration values."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value

def open_arr(path):
    with tifffile.TiffFile(path) as tif:
        s=tif.series[0]; axes=s.axes.upper(); a=s.asarray()
    return a,axes

def he_gray(rgb):
    f=rgb.astype(np.float32); scale=255.0 if np.percentile(f,99.9)<=512 else 65535.0
    od=-np.log(np.clip((f+1)/(scale+1),1e-4,1.0))
    return np.maximum(0,.650*od[...,0]+.704*od[...,1]+.286*od[...,2])

def sp_projection(path,channel,z_indices):
    with tifffile.TiffFile(path) as tif:
        s=tif.series[0]; axes=s.axes.upper(); shape=s.shape
        if axes=="CYX": return tif.pages[channel].asarray()
        if axes in {"ZCYX","TCYX"}:
            zs=range(shape[0]) if z_indices is None else z_indices
            return np.maximum.reduce([tif.pages[int(z)*shape[1]+channel].asarray() for z in zs])
        if axes=="YX": return s.asarray()
    raise ValueError(f"Unsupported SP axes {axes}")

def norm(a):
    a=np.log1p(np.maximum(a.astype(np.float32),0))
    lo,hi=np.percentile(a,[1,99.7]); return np.clip((a-lo)/(hi-lo+1e-6),0,1)

def grad(a):
    a=cv2.GaussianBlur(a.astype(np.float32),(0,0),1)
    gx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)
    g=cv2.magnitude(gx,gy); lo,hi=np.percentile(g,[1,99.5]); return np.clip((g-lo)/(hi-lo+1e-6),0,1)

def ncc(a,b,mask):
    x,y=a[mask].astype(np.float64),b[mask].astype(np.float64)
    if x.size<1000 or x.std()<1e-7 or y.std()<1e-7:return float("nan")
    return float(np.corrcoef(x,y)[0,1])

def local_offsets(a,b,valid,cfg,downsample=1):
    tile=int(cfg.get("offset_tile_px",192)); radius=int(cfg.get("offset_search_px",12)); min_fraction=float(cfg.get("offset_min_valid_fraction",.65))
    ga,gb=grad(a),grad(b); offsets=[]; scores=[]
    h,w=a.shape
    for y in range(0,h-tile+1,tile):
        for x in range(0,w-tile+1,tile):
            m=valid[y:y+tile,x:x+tile]
            if m.mean()<min_fraction:continue
            templ=ga[y:y+tile,x:x+tile].copy(); templ[~m]=0
            search=gb[max(0,y-radius):min(h,y+tile+radius),max(0,x-radius):min(w,x+tile+radius)]
            if search.shape[0]<tile or search.shape[1]<tile or templ.std()<1e-5:continue
            result=cv2.matchTemplate(search.astype(np.float32),templ.astype(np.float32),cv2.TM_CCOEFF_NORMED,mask=np.uint8(m)*255)
            _,best,_,loc=cv2.minMaxLoc(result)
            dx=loc[0]-(x-max(0,x-radius)); dy=loc[1]-(y-max(0,y-radius))
            offsets.append((dx,dy)); scores.append(best)
    if not offsets:return {"local_tiles":0,"local_ncc_median":float("nan"),"offset_median_px":float("nan"),"offset_p95_px":float("nan"),"offset_x_median_px":float("nan"),"offset_y_median_px":float("nan")}
    off=np.asarray(offsets,float); mag=np.linalg.norm(off,axis=1)*downsample
    return {"local_tiles":len(off),"local_ncc_median":float(np.median(scores)),"offset_median_px":float(np.median(mag)),"offset_p95_px":float(np.percentile(mag,95)),"offset_x_median_px":float(np.median(off[:,0])*downsample),"offset_y_median_px":float(np.median(off[:,1])*downsample)}

def segment(gray,valid,kind,cfg):
    vals=gray[valid]
    if vals.size<30:return np.zeros(gray.shape,np.int32),np.empty((0,2),np.float32)
    # H&E OD uses a locally adaptive threshold to retain weak hematoxylin nuclei.
    scaled=np.uint8(np.clip((gray-np.percentile(vals,1))/(np.percentile(vals,99.8)-np.percentile(vals,1)+1e-6)*255,0,255))
    if kind=="he":
        block=int(cfg.get("he_adaptive_block",31)); block=max(15,block|1)
        adaptive=cv2.adaptiveThreshold(scaled,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,block,-int(cfg.get("he_adaptive_c",3)))>0
        otsu,_=cv2.threshold(scaled[valid],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        mask=(adaptive | (scaled>float(otsu)*float(cfg.get("he_otsu_scale",.72)))) & valid
    else:
        t,_=cv2.threshold(scaled[valid],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); mask=(scaled>t)&valid
    k=int(cfg.get("he_morph_kernel",cfg.get("morph_kernel",3))) if kind=="he" else int(cfg.get("sp_morph_kernel",cfg.get("morph_kernel",3)))
    if k>1:
        k=max(3,k|1);kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,kernel)>0
    min_area=int(cfg.get("he_min_nucleus_area_ds_px",cfg.get("min_nucleus_area_ds_px",3)) if kind=="he" else cfg.get("sp_min_nucleus_area_ds_px",cfg.get("min_nucleus_area_ds_px",3)))
    max_area=int(cfg.get("he_max_nucleus_area_ds_px",cfg.get("max_nucleus_area_ds_px",1200)) if kind=="he" else cfg.get("sp_max_nucleus_area_ds_px",cfg.get("max_nucleus_area_ds_px",1200)))
    n,l,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8); clean=np.zeros(mask.shape,np.uint8)
    for i in range(1,n):
        area=stats[i,cv2.CC_STAT_AREA]
        if min_area<=area<=max_area:clean[l==i]=1
    mask=clean.astype(bool)
    if not mask.any():return np.zeros(gray.shape,np.int32),np.empty((0,2),np.float32)
    dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    peak=max(float(cfg.get("seed_peak_fraction",.25))*float(dist.max()),float(cfg.get("seed_min_distance_ds_px",1.5)))
    seeds=(dist>=cv2.dilate(dist,np.ones((3,3),np.uint8))-1e-5)&(dist>=peak)&mask
    _,markers=cv2.connectedComponents(seeds.astype(np.uint8),8)
    if markers.max()==0:_,markers=cv2.connectedComponents(mask.astype(np.uint8),8)
    elevation=np.uint8(np.clip((1-dist/(dist.max()+1e-6))*255,0,255)); ws=cv2.watershed(cv2.cvtColor(elevation,cv2.COLOR_GRAY2BGR),markers.astype(np.int32))
    labels=np.where(mask&(ws>0),ws,0).astype(np.int32); centers=[]; out=np.zeros_like(labels)
    for lab in np.unique(labels):
        if lab==0:continue
        yy,xx=np.where(labels==lab)
        if min_area<=len(xx)<=max_area:
            out[yy,xx]=len(centers)+1;centers.append((xx.mean(),yy.mean()))
    return out,np.asarray(centers,np.float32).reshape(-1,2)

def centroid_stats(a,b,scale):
    if not len(a) or not len(b):return {"he_nuclei":len(a),"sp_nuclei":len(b),"centroid_median_px":float("nan"),"centroid_p95_px":float("nan")}
    d1=cKDTree(b).query(a,workers=1)[0]*scale;d2=cKDTree(a).query(b,workers=1)[0]*scale
    d=np.r_[d1,d2]
    return {"he_nuclei":len(a),"sp_nuclei":len(b),"centroid_median_px":float(np.median(d)),"centroid_p95_px":float(np.percentile(d,95))}

def score_row(row):
    vals=[row.get(k,float("nan")) for k in ("ncc","gradient_ncc","local_ncc_median")]
    if not np.all(np.isfinite(vals)):return -999.0
    offset=row.get("offset_median_px",0); return .4*vals[0]+.3*vals[1]+.3*vals[2]-.015*offset

def render(path,h,sp,valid,hl,sl,row,scale):
    h8=np.uint8(np.clip(h,0,1)*255);s8=np.uint8(np.clip(sp,0,1)*255)
    overlay=np.zeros((*h.shape,3),np.uint8);overlay[...,0]=s8;overlay[...,1]=np.uint8(.45*h8);overlay[...,2]=np.uint8(.45*h8+.45*s8)
    overlay[~valid]=[70,70,70]
    seg=np.zeros((*h.shape,3),np.uint8);seg[hl>0]=[255,70,30];seg[sl>0]=np.maximum(seg[sl>0],[20,210,255])
    seg[~valid]=[70,70,70]
    fig,ax=plt.subplots(2,3,figsize=(15,9),dpi=130)
    panels=[(h8,"H&E hematoxylin OD"),(s8,"SP Hoechst"),(overlay,"Overlay (invalid HE gray)"),(hl>0,"H&E nuclear segmentation"),(sl>0,"SP nuclear segmentation"),(seg,"Segmentation overlay")]
    for a,(im,title) in zip(ax.ravel(),panels):a.imshow(im,cmap="gray" if im.ndim==2 else None);a.set_title(title);a.axis("off")
    fig.suptitle(f"{row['dataset']} {row['sample']} | score={row['quality_score']:.3f} NCC={row['ncc']:.3f} local offset={row['offset_median_px']:.1f}px | nuclei {row['he_nuclei']}/{row['sp_nuclei']}")
    fig.tight_layout();path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,bbox_inches="tight");plt.close(fig)

def run(cfg):
    root=Path(cfg["registered_root"]);out=Path(cfg["output_dir"]);out.mkdir(parents=True,exist_ok=True)
    manifest_rows=[]
    manifest_path=Path(cfg["registration_manifest"]) if cfg.get("registration_manifest") else None
    if manifest_path:
        with manifest_path.open(newline="",encoding="utf-8") as f: manifest_rows=list(csv.DictReader(f))
        approved={(r.get("dataset"),r.get("sample")):r for r in manifest_rows
                  if r.get("status")=="ok" and r.get("registration_quality_pass","").lower() in {"true","1"}}
    else:
        approved=None
    dsrows=[]
    for ds in cfg["datasets"]:
        if approved is None:
            names=sorted((root/ds["name"]).glob("*_HE_to_CODEX.tif"))
        else:
            names=sorted(Path(r["registered_he"]) for (name,_),r in approved.items() if name==ds["name"])
        rejected=[]
        if approved is not None:
            rejected=[r for r in manifest_rows if r.get("dataset")==ds["name"] and
                      not (r.get("status")=="ok" and r.get("registration_quality_pass","").lower() in {"true","1"})]
            for r in rejected:
                dsrows.append({"dataset":ds["name"],"sample":r.get("sample",""),"registered_he":r.get("registered_he",""),
                    "sp":r.get("sp",""),"status":"registration_rejected","error":r.get("error","registration quality gate failed")})
        LOG.info("%s: %d quality-approved registrations; %d rejected by registration",ds["name"],len(names),len(rejected))
        LOG.info("%s: QC on %d registered H&E",ds["name"],len(names))
        for i,hp in enumerate(names,1):
            key=hp.name.removesuffix("_HE_to_CODEX.tif"); sp=Path(ds["sp_dir"])/(key+".tif")
            mask_path=hp.with_name(key+"_valid_mask.png")
            row={"dataset":ds["name"],"sample":key,"registered_he":str(hp),"sp":str(sp),"status":"failed"}
            try:
                rgb,axes=open_arr(hp)
                if axes not in {"YXS","YXC"}:raise ValueError(f"Expected RGB registered HE, got {axes} {rgb.shape}")
                d=int(cfg.get("downsample",3)); h_rgb=rgb[::d,::d,:3]
                h=norm(he_gray(h_rgb)); nuclear=sp_projection(sp,int(ds.get("sp_channel",0)),ds.get("sp_z_indices")); s=norm(nuclear[::d,::d])
                if h.shape!=s.shape:raise ValueError(f"Canvas mismatch {h.shape} vs {s.shape}")
                m=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)
                if m is None:raise FileNotFoundError(f"Missing valid mask {mask_path}")
                valid=(m[::d,::d]>127)
                if valid.shape!=h.shape:raise ValueError(f"Mask shape mismatch {valid.shape} vs {h.shape}")
                valid=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
                nccv=ncc(h,s,valid); gncc=ncc(grad(h),grad(s),valid)
                offsets=local_offsets(h,s,valid,cfg,d)
                hl,hc=segment(h,valid,"he",cfg);sl,sc=segment(s,valid,"sp",cfg)
                row.update({"ncc":nccv,"gradient_ncc":gncc,"valid_fraction":float(valid.mean()),**offsets,**centroid_stats(hc,sc,d),"status":"ok"})
                row["quality_score"]=score_row(row)
                dsrows.append(row)
                # Keep only candidates for output; images are re-read after ranking.
            except Exception as exc:
                row["error"]=repr(exc);dsrows.append(row);LOG.exception("QC failed %s/%s",ds["name"],key)
            LOG.info("[%s %d/%d] %s NCC=%.3f grad=%.3f local=%.3f shift=%.2f nuclei=%s/%s status=%s",ds["name"],i,len(names),key,row.get("ncc",float("nan")),row.get("gradient_ncc",float("nan")),row.get("local_ncc_median",float("nan")),row.get("offset_median_px",float("nan")),row.get("he_nuclei","-"),row.get("sp_nuclei","-"),row["status"])
    validrows=sorted((r for r in dsrows if r["status"]=="ok"),key=lambda r:(-r["quality_score"],r["offset_median_px"]))
    for rank,r in enumerate(validrows,1):r["rank"]=rank
    failed=[r for r in dsrows if r["status"]!="ok"]
    fields=sorted({k for r in dsrows for k in r});csvpath=out/"ranked_registration_qc.csv"
    with csvpath.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(validrows+failed)
    # Re-read and render five best and five worst cases in every configured subset.
    viz=out/"best_worst_visualizations"
    for ds in cfg["datasets"]:
        subset=[r for r in validrows if r["dataset"]==ds["name"]]
        chosen=subset[:5]+subset[-5:]
        for r in chosen:
            hp=Path(r["registered_he"]);sp=Path(r["sp"]);key=r["sample"];d=int(cfg.get("downsample",3))
            rgb,_=open_arr(hp);nuclear=sp_projection(sp,int(ds.get("sp_channel",0)),ds.get("sp_z_indices"))
            h=norm(he_gray(rgb[::d,::d,:3]));s=norm(nuclear[::d,::d]);m=cv2.imread(str(hp.with_name(key+"_valid_mask.png")),0);valid=m[::d,::d]>127
            hl,_=segment(h,valid,"he",cfg);sl,_=segment(s,valid,"sp",cfg)
            render(viz/f"{ds['name']}_{r['rank']:04d}_{key}.png",h,s,valid,hl,sl,r,d)
    if validrows:
        fig,ax=plt.subplots(figsize=(9,5));groups=sorted({r["dataset"] for r in validrows});data=[[r["offset_median_px"] for r in validrows if r["dataset"]==g] for g in groups]
        ax.violinplot(data,showmedians=True);ax.set_xticks(range(1,len(groups)+1),groups);ax.set_ylabel("Median tile residual offset (original pixels)");ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(out/"local_offset_violin.png",dpi=160);plt.close(fig)
    summary={"registered_images":len(dsrows),"qc_ok":len(validrows),"failed":len(failed),"registration_manifest":str(manifest_path) if manifest_path else None,"ranked_by":"0.40*NCC + 0.30*gradient NCC + 0.30*median local tile NCC - 0.015*median local residual offset(px)","csv":str(csvpath),"visualizations":str(viz),"violin":str(out/"local_offset_violin.png")}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8");LOG.info("SUMMARY %s",json.dumps(summary));return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True,type=Path);a=p.parse_args()
    cfg=expand_env(yaml.safe_load(a.config.read_text(encoding="utf-8")));out=Path(cfg["output_dir"]);out.mkdir(parents=True,exist_ok=True)
    log=Path(cfg.get("log_file",out/"qc.log"));log.parent.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(log,encoding="utf-8")])
    return 0 if run(cfg)["failed"]==0 else 2
if __name__=="__main__":raise SystemExit(main())
