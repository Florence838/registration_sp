#!/usr/bin/env python3
"""Dataset-wide registration QC from paired nuclear-instance centroid distances."""
import argparse,csv,json,logging,math,re,sys,time, os
from pathlib import Path
import cv2
cv2.setNumThreads(1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile,yaml
from scipy.spatial import cKDTree
LOG=logging.getLogger("cell_qc")

def expand_env(value):
    """Expand ${NAME} and $NAME variables in configuration values."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value

def open_tiff(path):
    tif=tifffile.TiffFile(path); series=tif.series[0]; store=series.aszarr()
    import zarr
    return tif,store,zarr.open(store,mode="r"),str(series.axes).upper()

def reduced_image(arr,axes,downsample,channel_axis=None,channel=0,z_axis="Z",z_indices=None):
    axes=axes.upper(); iy,ix=axes.index("Y"),axes.index("X"); index=[slice(None)]*len(axes)
    index[iy]=slice(None,None,downsample);index[ix]=slice(None,None,downsample)
    if channel_axis and channel_axis.upper() in axes:
        ci=axes.index(channel_axis.upper())
        if channel>=arr.shape[ci]:raise ValueError(f"channel {channel} out of bounds")
        index[ci]=channel
    if z_axis.upper() not in axes:
        out=np.asarray(arr[tuple(index)]); left=[a for i,a in enumerate(axes) if not isinstance(index[i],int)]
    else:
        zi=axes.index(z_axis.upper()); zs=z_indices if z_indices is not None else range(arr.shape[zi])
        imgs=[]
        for z in zs:
            if not 0<=int(z)<arr.shape[zi]:raise ValueError(f"Z index {z} out of bounds")
            ix2=index.copy();ix2[zi]=int(z); a=np.asarray(arr[tuple(ix2)])
            left=[ax for j,ax in enumerate(axes) if not isinstance(ix2[j],int)]
            if "Z" in left:left.remove("Z")
            if set(left)=={"Y","X"}:a=np.transpose(a,(left.index("Y"),left.index("X")))
            elif set(left)=={"Y","X","S"}:a=np.transpose(a,(left.index("Y"),left.index("X"),left.index("S")))
            else:raise ValueError(f"unhandled axes {left}")
            imgs.append(a)
        return np.max(np.stack(imgs,axis=0),axis=0)
    if set(left)=={"Y","X"}:return np.transpose(out,(left.index("Y"),left.index("X")))
    if set(left)=={"Y","X","S"}:return np.transpose(out,(left.index("Y"),left.index("X"),left.index("S")))
    raise ValueError(f"unhandled axes {left}")

def gray_norm(a):
    a=a.astype(np.float32)
    if a.ndim==3:
        a=a[...,:3]; p=np.percentile(a.reshape(-1,3),99.5,axis=0); p=np.maximum(p,1)
        rgb=np.clip(a/p,1e-4,1); od=-np.log(rgb)
        # Hematoxylin optical-density projection; nuclei are dark blue-purple.
        return np.maximum(0,0.650*od[...,0]+0.704*od[...,1]+0.286*od[...,2])
    lo,hi=np.percentile(a,[1,99.8]);return np.clip((a-lo)/(hi-lo),0,1) if hi>lo else np.zeros_like(a)

def segment_instances(image,kind,cfg,valid=None):
    gray=gray_norm(image)
    if valid is None:valid=np.ones(gray.shape,bool)
    vals=gray[valid]
    if vals.size<20:return np.zeros(gray.shape,np.int32),np.empty((0,2),np.float32)
    blur=cv2.GaussianBlur(gray.astype(np.float32),(0,0),float(cfg.get("blur_sigma",1.0)))
    threshold_mode=cfg.get("he_threshold","otsu") if kind=="he" else cfg.get("sp_threshold","otsu")
    if threshold_mode=="otsu":
        v8=np.uint8(np.clip((blur-np.percentile(vals,1))/(np.percentile(vals,99.8)-np.percentile(vals,1)+1e-6)*255,0,255))
        t,_=cv2.threshold(v8[valid],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        mask=(v8>t)&valid
    else:
        threshold=float(threshold_mode); mask=(blur>threshold)&valid
    if kind=="he":
        # Remove broad stains and slide background with a light morphological opening.
        k=max(3,int(cfg.get("morph_kernel",3))|1); kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,kernel)>0
    min_area=int(cfg.get("min_nucleus_area_ds_px",5)); max_area=int(cfg.get("max_nucleus_area_ds_px",1500))
    n,labels,stats,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    clean=np.zeros(mask.shape,np.uint8)
    for i in range(1,n):
        area=stats[i,cv2.CC_STAT_AREA]
        if min_area<=area<=max_area:clean[labels==i]=1
    mask=clean.astype(bool)
    if not mask.any():return np.zeros(mask.shape,np.int32),np.empty((0,2),np.float32)
    # Distance-transform seeds split touching nuclei; watershed yields one instance per seed.
    dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    peak=max(float(cfg.get("seed_peak_fraction",0.32))*float(dist.max()),float(cfg.get("seed_min_distance_ds_px",2)))
    local=cv2.dilate(dist,np.ones((3,3),np.uint8))
    seeds=(dist>=local-1e-5)&(dist>=peak)&mask
    _,markers=cv2.connectedComponents(seeds.astype(np.uint8),8)
    if markers.max()==0:
        _,markers=cv2.connectedComponents(mask.astype(np.uint8),8)
    markers=markers.astype(np.int32); markers[~mask]=0
    elevation=np.uint8(np.clip((1-np.minimum(dist/(dist.max()+1e-6),1))*255,0,255))
    ws=cv2.watershed(cv2.cvtColor(elevation,cv2.COLOR_GRAY2BGR),markers.copy())
    labels=np.where(mask & (ws>0),ws,0).astype(np.int32)
    counts=np.bincount(labels.ravel()); keep=np.where((counts>=min_area)&(counts<=max_area))[0];keep=keep[keep>0]
    out=np.zeros_like(labels); centers=[]
    for j,lbl in enumerate(keep,1):
        ys,xs=np.where(labels==lbl)
        if len(xs)<min_area:continue
        out[ys,xs]=len(centers)+1;centers.append((float(xs.mean()),float(ys.mean())))
    return out,np.asarray(centers,dtype=np.float32).reshape(-1,2)

def distance_metrics(a,b,scale):
    if len(a)==0 or len(b)==0:raise ValueError(f"empty segmentation (HE={len(a)}, SP={len(b)})")
    da=cKDTree(b).query(a,k=1,workers=1)[0]*scale; db=cKDTree(a).query(b,k=1,workers=1)[0]*scale
    return {"he_cells":int(len(a)),"sp_cells":int(len(b)),"he_to_sp_median_px":float(np.median(da)),"sp_to_he_median_px":float(np.median(db)),"symmetric_median_px":float((np.median(da)+np.median(db))/2),"symmetric_mean_px":float((np.mean(da)+np.mean(db))/2),"symmetric_p95_px":float((np.percentile(da,95)+np.percentile(db,95))/2),"he_to_sp_within_10px":float(np.mean(da<=10)),"sp_to_he_within_10px":float(np.mean(db<=10))}

def pairs(cfg):
    exts={x.lower() for x in cfg.get("extensions",[".tif",".tiff"])};recursive=cfg.get("recursive",False)
    scan=lambda d:Path(d).rglob("*") if recursive else Path(d).iterdir()
    hs=sorted(p for p in scan(cfg["he_dir"]) if p.is_file() and p.suffix.lower() in exts);ss=sorted(p for p in scan(cfg["sp_dir"]) if p.is_file() and p.suffix.lower() in exts); sm={p.stem:p for p in ss}
    rx=cfg.get("he_suffix_regex",r"_HE_to_CODEX$"); out=[]
    for h in hs:
        key=re.sub(rx,"",h.stem,flags=re.I)
        if key in sm:out.append((h,sm[key]))
    if not out:raise RuntimeError("No matched HE/SP TIFFs")
    return out

def norm_display(a):
    a=a.astype(np.float32);lo,hi=np.percentile(a,[1,99.5]);return np.clip((a-lo)/(hi-lo),0,1) if hi>lo else np.zeros_like(a)

def render_rank(path,h,sp,hlabels,slabels,hexy,spxy,row,downsample):
    he_rgb=np.stack([norm_display(h[...,i]) for i in range(3)],-1) if h.ndim==3 else norm_display(h)
    spn=norm_display(sp); overlay=np.zeros((*spn.shape,3),np.float32); overlay[...,0]=norm_display(np.mean(he_rgb,axis=2) if he_rgb.ndim==3 else he_rgb);overlay[...,1]=spn*.65;overlay[...,2]=spn
    def boundaries(lbl):
        b=cv2.subtract(cv2.dilate((lbl>0).astype(np.uint8),np.ones((3,3),np.uint8)),(lbl>0).astype(np.uint8));return b>0
    hm=he_rgb.copy() if he_rgb.ndim==3 else np.repeat(he_rgb[...,None],3,2);sm=np.repeat(spn[...,None],3,2)
    hb=boundaries(hlabels);sb=boundaries(slabels);hm[hb]=[1,0.1,0.1];sm[sb]=[0.1,1,0.1]
    for ax,pts,color in ((hm,hexy,(1,1,0)),(sm,spxy,(1,0,1))):
        if len(pts):
            xy=np.rint(pts).astype(int);xy[:,0]=np.clip(xy[:,0],0,ax.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,ax.shape[0]-1);ax[xy[:,1],xy[:,0]]=color
    fig,axs=plt.subplots(1,5,figsize=(19,5),dpi=130)
    axs[0].imshow(he_rgb);axs[0].set_title("Registered H&E")
    axs[1].imshow(spn,cmap="gray");axs[1].set_title("SP Hoechst")
    axs[2].imshow(overlay);axs[2].set_title("Overlay: HE red / Hoechst cyan")
    axs[3].imshow(hm);axs[3].set_title(f"HE nuclei: {row['he_cells']}")
    axs[4].imshow(sm);axs[4].set_title(f"SP nuclei: {row['sp_cells']}")
    for ax in axs:ax.axis("off")
    fig.suptitle(f"Rank {row['rank']} | symmetric median centroid NN = {row['symmetric_median_px']:.2f} px | {Path(row['he']).name}")
    fig.tight_layout();path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,bbox_inches="tight");plt.close(fig)

def violin(path,rows):
    vals=[r["symmetric_median_px"] for r in rows if r.get("status")=="ok"]
    fig,ax=plt.subplots(figsize=(7,5),dpi=150)
    if vals:
        ax.violinplot(vals,showmeans=True,showmedians=True);rng=np.random.default_rng(7);ax.scatter(1+rng.normal(0,.035,len(vals)),vals,s=9,alpha=.4,color="#2878b5")
        ax.set_xticks([1],["All paired images"]);ax.set_ylabel("Symmetric median nearest-centroid distance (pixels)");ax.set_title(f"Cell-centroid registration QC (n={len(vals)})");ax.grid(axis="y",alpha=.25)
    else:ax.text(.5,.5,"No successful pairs",ha="center",va="center",transform=ax.transAxes);ax.axis("off")
    fig.tight_layout();path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,bbox_inches="tight");plt.close(fig)

def run(cfg):
    ps=pairs(cfg);out=Path(cfg["output_dir"]);out.mkdir(parents=True,exist_ok=True);ds=int(cfg.get("segmentation_downsample",3));zids=cfg.get("sp_z_indices");results=[];cache={}
    LOG.info("Dataset %s: %d matched image pairs; segmentation downsample=%d; Hoechst z indices=%s",cfg.get("dataset","unknown"),len(ps),ds,zids)
    for i,(hp,sp) in enumerate(ps,1):
        start=time.time();opened=[]; row={"he":str(hp),"sp":str(sp),"status":"error","error":""}
        try:
            ht,hs,ha,hax=open_tiff(hp);opened +=[hs,ht];st,ss,sa,sax=open_tiff(sp);opened +=[ss,st]
            hdim=(ha.shape[hax.index("Y")],ha.shape[hax.index("X")]);sdim=(sa.shape[sax.index("Y")],sa.shape[sax.index("X")])
            if hdim!=sdim:raise ValueError(f"canvas mismatch HE={hdim}, SP={sdim}")
            h=reduced_image(ha,hax,ds);s=reduced_image(sa,sax,ds,cfg.get("sp_channel_axis","C"),int(cfg.get("sp_channel_index",0)),cfg.get("sp_z_axis","Z"),zids)
            if h.ndim==2: h=np.repeat(h[...,None],3,axis=2)
            if h.shape[:2]!=s.shape[:2]:raise ValueError("reduced image shapes differ")
            # Exclude black registration padding in both segmentations.
            valid=np.max(h[...,:3],axis=2)>float(cfg.get("he_valid_min",8))
            hl,hc=segment_instances(h,"he",cfg,valid);sl,sc=segment_instances(s,"sp",cfg,valid)
            metrics=distance_metrics(hc,sc,ds);row.update(metrics);row.update({"status":"ok","downsample":ds,"he_shape":str(hdim),"sp_shape":str(sdim),"elapsed_sec":round(time.time()-start,2)})
            cache[str(hp)]=(h,s,hl,sl,hc,sc)
        except Exception as e:row["error"]=repr(e);row["elapsed_sec"]=round(time.time()-start,2);LOG.exception("[%d/%d] failed %s",i,len(ps),hp.name)
        finally:
            for o in opened:
                try:o.close()
                except Exception:pass
        results.append(row)
        prior=sorted((q for q in results if q.get("status")=="ok"),key=lambda q:q["symmetric_median_px"])
        retain={q["he"] for q in (prior[:5]+prior[-5:])}
        cache={k:v for k,v in cache.items() if k in retain}
        LOG.info("[%d/%d] %s status=%s cells=%s/%s symmetric_median=%s px elapsed=%.1fs",i,len(ps),hp.name,row["status"],row.get("he_cells","-"),row.get("sp_cells","-"),f"{row['symmetric_median_px']:.2f}" if row.get("status")=="ok" else "NA",row["elapsed_sec"])
        if i%int(cfg.get("checkpoint_every",10))==0:
            (out/"qc_progress.json").write_text(json.dumps({"processed":i,"total":len(ps),"last_file":hp.name},indent=2))
    good=sorted((r for r in results if r["status"]=="ok"),key=lambda r:(r["symmetric_median_px"],r["he"]))
    for rank,r in enumerate(good,1):r["rank"]=rank
    failed=[r for r in results if r["status"]!="ok"]
    ranked=good+failed
    for r in good: LOG.info("RANK %d/%d symmetric_median=%.3f px HE=%s cells=%d/%d",r["rank"],len(good),r["symmetric_median_px"],Path(r["he"]).name,r["he_cells"],r["sp_cells"])
    for r in failed: LOG.warning("UNRANKED status=%s HE=%s error=%s",r["status"],Path(r["he"]).name,r.get("error",""))
    cols=["rank","he","sp","status","he_cells","sp_cells","he_to_sp_median_px","sp_to_he_median_px","symmetric_median_px","symmetric_mean_px","symmetric_p95_px","he_to_sp_within_10px","sp_to_he_within_10px","downsample","he_shape","sp_shape","elapsed_sec","error"]
    with (out/"ranked_cell_centroid_qc.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(ranked)
    # Produce five best and five worst ranked pairs; retain a unique set when fewer than ten pairs exist.
    chosen=[]
    for r in good[:5]+good[-5:]:
        if r not in chosen:chosen.append(r)
    vizdir=out/"ranked_visualizations"
    for r in chosen:
        h,s,hl,sl,hc,sc=cache[r["he"]]; render_rank(vizdir/f"rank_{r['rank']:04d}_{Path(r['he']).stem}.png",h,s,hl,sl,hc,sc,r,ds)
    violin(out/"centroid_distance_violin.png",ranked)
    summary={"dataset":cfg.get("dataset","unknown"),"pairs_found":len(ps),"pairs_qc_ok":len(good),"pairs_failed":len(failed),"ranked_by":"symmetric_median_px ascending; mean of HE-to-SP and SP-to-HE nearest-neighbor median distances","segmentation":"OpenCV threshold + distance-transform seed watershed; HE hematoxylin optical-density proxy and SP Hoechst projection; instances are nuclei used as cell proxies","segmentation_downsample":ds,"sp_z_indices":zids,"outputs":{"ranking_csv":str(out/"ranked_cell_centroid_qc.csv"),"violin":str(out/"centroid_distance_violin.png"),"visualizations":str(vizdir)}}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8");(out/"qc_progress.json").write_text(json.dumps({"processed":len(ps),"total":len(ps),"complete":True},indent=2));LOG.info("COMPLETE %s",json.dumps(summary));return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True,type=Path);p.add_argument("--verbose",action="store_true");a=p.parse_args();logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,format="%(asctime)s %(levelname)s %(message)s",handlers=[logging.StreamHandler(sys.stdout)])
    try:
        cfg=expand_env(yaml.safe_load(a.config.read_text(encoding="utf-8")))
        log_path=cfg.get("log_file")
        if log_path:
            Path(log_path).parent.mkdir(parents=True,exist_ok=True)
            logging.getLogger().addHandler(logging.FileHandler(log_path,encoding="utf-8"))
        run(cfg);return 0
    except Exception:LOG.exception("QC failed");return 1
if __name__=="__main__":raise SystemExit(main())
