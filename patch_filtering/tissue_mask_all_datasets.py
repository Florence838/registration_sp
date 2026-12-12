#!/usr/bin/env python3
"""Segment whole-slide tissue, keep core/edge patches, and write maps/manifests."""
import argparse
import csv
import json
import os
import re
import shutil
import time
import gc
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml
from PIL import Image, ImageDraw


def expand_env(value):
    """Expand ${NAME} and $NAME variables in configuration values."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value

def canonical(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def load_channel_panels(project_zip, aliases=None):
    panels = {}
    if not project_zip or not Path(project_zip).exists():
        return panels
        
    try:
        with zipfile.ZipFile(project_zip) as archive:
            for name in archive.namelist():
                if not name.endswith("/server.json"):
                    continue
                try:
                    info = json.loads(archive.read(name)).get("metadata", {})
                    sample = info.get("name")
                    channels = [x.get("name", "") for x in info.get("channels", [])]
                    if sample and len(channels) >= 10 and canonical(channels[0]) == "dapi":
                        panels[sample] = channels
                except Exception:
                    continue
    except Exception as e:
        print(f"Warning: Could not read qupath project zip {project_zip}: {e}")
        
    for sample, alias in (aliases or {}).items():
        if alias in panels:
            panels[sample] = panels[alias]
    return panels


def tissue_mask(rgb, cfg):
    """
    自适应动态掩码算法（保护版）：
    保留原版严格的外部轮廓与实心填充逻辑（清洗更彻底），
    仅加入阈值截断保护，防止大面积留白导致 Otsu 阈值极端化。
    """
    # 1. 颜色空间转换
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1]

    # 高斯模糊平滑噪声，有助于 Otsu 找到更准确的波谷
    blur_k = int(cfg.get("blur_kernel", 11))
    blur_k = max(3, blur_k | 1)
    gray_blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    sat_blurred = cv2.GaussianBlur(sat, (blur_k, blur_k), 0)

    # 2. Otsu 自适应阈值分割
    sat_otsu, _ = cv2.threshold(sat_blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    gray_otsu, _ = cv2.threshold(gray_blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # 【核心修复】：阈值截断保护 (Clamping)
    # 如果背景太大，Otsu 会把阈值定得很离谱。我们用配置里的安全值做兜底：
    # 灰度不能要求比 225 更暗；饱和度不能要求比 15 更高。
    safe_gray_max = int(cfg.get("gray_max", 225))
    safe_sat_min = int(cfg.get("hsv_saturation_min", 15))

    final_sat_val = max(sat_otsu, safe_sat_min)
    final_gray_val = min(gray_otsu, safe_gray_max)

    # 用受保护的阈值生成二值图，确保浅色松散组织存活
    _, thresh_sat = cv2.threshold(sat_blurred, final_sat_val, 255, cv2.THRESH_BINARY)
    _, thresh_gray = cv2.threshold(gray_blurred, final_gray_val, 255, cv2.THRESH_BINARY_INV)

    # 取并集 (OR)：只要它的色彩饱和度足够突出，或者颜色足够深，就将其纳入初步候选区
    combined_thresh = cv2.bitwise_or(thresh_gray, thresh_sat)

    # 3. 形态学运算：去噪与闭合小缝隙
    # 对于松散组织，稍微调大闭运算可以更好地连接碎片，形成封闭的外轮廓
    close_k = int(cfg.get("close_kernel", 25)) # 推荐将 yaml 中的 close_kernel 调大至 21-25 左右
    close_k = max(3, close_k | 1)
    open_k = int(cfg.get("open_kernel", 5))
    open_k = max(3, open_k | 1)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))

    closed = cv2.morphologyEx(combined_thresh, cv2.MORPH_CLOSE, kernel_close)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

    # 4. 提取外部轮廓并进行实心填充 (解决脂肪细胞、血管等造成的内部空白)
    # 仅提取最外层轮廓 (RETR_EXTERNAL)，忽略内部的空洞结构
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(opened)
    
    # 过滤掉游离的微小碎屑/假阳性噪点
    min_area = int(cfg.get("min_component_pixels", 500))
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]

    # 实心填充 (cv2.FILLED) 使得整个 TMA 或整块组织变成一个连通域，内部空洞被强制填满
    cv2.drawContours(mask, valid_contours, -1, 255, thickness=cv2.FILLED)

    # 5. 膨胀操作：向外扩张以保护组织边缘的细微结构
    dilate_k = int(cfg.get("dilate_kernel", 7))
    dilate_k = max(3, dilate_k | 1)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    mask = cv2.dilate(mask, kernel_dilate, iterations=2)
    
    mask_bool = mask > 0
    total_pixels = max(mask.size, 1)
    
    stats = {
        "components": len(valid_contours),
        "largest_component_fraction": float(max([cv2.contourArea(c) for c in valid_contours] + [0]) / total_pixels) if valid_contours else 0.0,
        "removed_component_count": len(contours) - len(valid_contours),
        "otsu_sat_threshold": float(final_sat_val),
        "otsu_gray_threshold": float(final_gray_val)
    }

    return mask_bool, stats


def render_map(sample, original, mask_small, rows, tile, downsample, map_tile, out_dir):
    h, w = original.shape[:2]
    nrows, ncols = h // tile, w // tile
    kept = {(int(r["x"]), int(r["y"])): r for r in rows if r["accepted"]}
    rejected = {(int(r["x"]), int(r["y"])): r for r in rows if not r["accepted"]}
    canvas = np.full((nrows * map_tile, ncols * map_tile, 3), 255, np.uint8)
    mask_canvas = np.zeros((nrows * map_tile, ncols * map_tile, 3), np.uint8)
    for gy in range(nrows):
        y = gy * tile
        for gx in range(ncols):
            x = gx * tile
            rgb = np.asarray(original[y:y + tile, x:x + tile, :3])
            if rgb.shape[:2] != (tile, tile):
                continue
            thumb = cv2.resize(rgb, (map_tile, map_tile), interpolation=cv2.INTER_AREA)
            sy, sx = y // downsample, x // downsample
            ey = min(mask_small.shape[0], (y + tile + downsample - 1) // downsample)
            ex = min(mask_small.shape[1], (x + tile + downsample - 1) // downsample)
            ratio = float(mask_small[sy:ey, sx:ex].mean()) if ey > sy and ex > sx else 0.0
            iy, ix = gy * map_tile, gx * map_tile
            if (x, y) in kept:
                canvas[iy:iy + map_tile, ix:ix + map_tile] = thumb
                mask_canvas[iy:iy + map_tile, ix:ix + map_tile] = [50, 170, 70]
            elif (x, y) in rejected:
                canvas[iy:iy + map_tile, ix:ix + map_tile] = (0.25 * thumb + 0.75 * np.array([230, 55, 45])).astype(np.uint8)
                mask_canvas[iy:iy + map_tile, ix:ix + map_tile] = [220, 50, 40]
            elif ratio > 0:
                canvas[iy:iy + map_tile, ix:ix + map_tile] = (0.7 * thumb + 0.3 * np.array([245, 175, 40])).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, image, caption in ((f"{sample}_patch_filter_map.jpg", canvas,
                                  "Core tissue kept (normal); rejected candidate patches (red); tissue below patch grid (white)"),
                                 (f"{sample}_tissue_mask_map.jpg", mask_canvas,
                                  "Green=tissue core, red=patch removed, white=outside/low tissue")):
        im = Image.fromarray(image)
        panel = Image.new("RGB", (im.width, im.height + 62), "white")
        panel.paste(im, (0, 0)); draw = ImageDraw.Draw(panel)
        draw.text((5, im.height + 4), sample, fill="black")
        draw.text((5, im.height + 27), caption, fill="black")
        panel.save(out_dir / name, quality=93)


def process_dataset(cfg, ds):
    root = Path(ds["registered_root"])
    reg_path = Path(ds["registration_manifest"])
    out = Path(ds.get("output_dir", cfg["output_dir"]))
    map_dir = Path(ds.get("map_dir", out / "wsi_patch_maps"))
    tile = int(cfg.get("patch_size", 224)); stride = int(cfg.get("stride", tile))
    ds_factor = int(cfg.get("mask_downsample", 8)); edge_min = float(cfg.get("edge_min_mask_fraction", 0.35))
    core_min = float(cfg.get("core_min_mask_fraction", 0.70))
    
    panels = load_channel_panels(ds.get("qupath_project_zip", cfg.get("qupath_project_zip")), ds.get("sample_aliases", {}))
    
    # 1. 解析全局 channel 配置（如果有）
    default_txt_channels = []
    channel_txt_path = ds.get("channel_names_txt", cfg.get("channel_names_txt"))
    if channel_txt_path and Path(channel_txt_path).exists():
        default_txt_channels = [line.strip() for line in Path(channel_txt_path).read_text().splitlines() if line.strip()]
        
    # 2. 解析 YAML 中 subsets 的 channel 配置映射
    subset_panels = {}
    for sub in ds.get("subsets", []):
        kw = sub.get("path_keyword")
        txt_path = sub.get("channel_names_txt")
        if kw and txt_path and Path(txt_path).exists():
            subset_panels[kw] = [line.strip() for line in Path(txt_path).read_text().splitlines() if line.strip()]
    
    with reg_path.open(newline="") as f:
        registrations = list(csv.DictReader(f))
        
    # 【修复 1】：状态过滤兼容 "registered"，且不再强制要求 registration_quality_pass 列
    successful = [r for r in registrations if str(r.get("status", "")).lower() in {"ok", "registered", "success"}]
    rejected_reg = [r for r in registrations if r not in successful]
    
    rows = []; slide_summary = []; mask_summaries = {}
    for ix, reg in enumerate(successful, 1):
        # 1. 提取原始名字和路径
        original_sample = reg["sample"]
        
        raw_he = str(reg.get("registered_he") or reg.get("output"))
        raw_sp = str(reg.get("sp") or reg.get("codex"))
        he_path = Path(raw_he)
        sp_path = Path(raw_sp)
        mask_path_str = reg.get("valid_mask")
        
        stem = original_sample.removesuffix(".ome")
        
        # 2. --- 通道匹配与唯一命名逻辑 ---
        panel = panels.get(stem)
        matched_kw = None
        
        # 优先从 subset_panels 匹配
        for kw, ch_list in subset_panels.items():
            if kw in str(sp_path) or kw in original_sample:
                if not panel:
                    panel = ch_list
                matched_kw = kw  # 记录匹配到了哪个子集 (例如 "CRC_TMA_B")
                break
                
        if not panel and default_txt_channels:
            panel = default_txt_channels
            
        if not panel:
            raise ValueError(f"无法为样本 {original_sample} (路径: {sp_path}) 匹配通道列表，请检查 YAML 配置文件。")

        # 【核心修复】：为重名的样本加上子数据集前缀，保证全局唯一！
        # 优先使用 yaml 匹配到的 kw (如 CRC_TMA_A)，如果没有则直接取 he_path 的上一级目录名
        prefix = matched_kw if matched_kw else he_path.parent.name
        
        # 如果原样本名里不包含这个前缀，就主动加上，避免输出文件互相覆盖
        if prefix and prefix not in original_sample:
            sample = f"{prefix}_{original_sample}"
            stem = f"{prefix}_{stem}"
        else:
            sample = original_sample
        # -------------------

        # --- 兼容压缩格式的 TIFF 文件 ---
        try:
            he = tifffile.memmap(he_path)
        except ValueError:
            he = tifffile.imread(he_path)
        # ---------------------------------
        h, w = he.shape[:2]
        small = np.asarray(he[::ds_factor, ::ds_factor, :3])
        small = rgb8(small)
        
        mask, stats = tissue_mask(small, cfg.get("segmentation", {}))
        mask_summaries[sample] = stats
        
        # 【修复 3】：兼容缺失 valid_mask 列的情况（如果没有这一列就不做附加掩码过滤）
        if mask_path_str and Path(mask_path_str).exists():
            vm = cv2.imread(str(mask_path_str), cv2.IMREAD_GRAYSCALE)
            if vm is not None and vm.shape == (h, w):
                vm_small = vm[::ds_factor, ::ds_factor] > 127
                mask &= vm_small
        else:
            mask_path_str = "None"
        
        tissue_sum = 0; scanned = 0; kept = 0; core = 0; edge = 0; rejected = 0
        local = []
        
        for y in range(0, h - tile + 1, stride):
            sy = y // ds_factor
            ey = min(mask.shape[0], (y + tile + ds_factor - 1) // ds_factor)
            for x in range(0, w - tile + 1, stride):
                sx = x // ds_factor
                ex = min(mask.shape[1], (x + tile + ds_factor - 1) // ds_factor)
                
                crop = mask[sy:ey, sx:ex]
                ratio = float(crop.mean()) if crop.size else 0.0
                scanned += 1; tissue_sum += ratio
                
                category = "core" if ratio >= core_min else ("edge" if ratio >= edge_min else "background")
                accepted = category in {"core", "edge"}
                reasons = [] if accepted else ["outside_or_below_tissue_mask_threshold"]
                
                rec = {"sample": sample, "x": x, "y": y, "sp_x": x, "sp_y": y,
                       "width": tile, "height": tile, "tissue_mask_fraction": round(ratio, 8),
                       "patch_region": category, "accepted": accepted,
                       "quality_reasons": reasons, "he_path": str(he_path),
                       "codex_path": str(sp_path), "valid_mask_path": mask_path_str,
                       "channel_names": panel}
                local.append(rec)
                
                if accepted:
                    rows.append(rec); kept += 1
                    if category == "core": core += 1
                    else: edge += 1
                else:
                    rejected += 1
                    
        render_map(stem, he, mask, local, tile, ds_factor, int(cfg.get("map_tile_px", 12)), map_dir)
        slide_summary.append({"sample": sample, "width": w, "height": h, "mask": stats,
                              "scanned_patches": scanned, "kept_core": core, "kept_edge": edge,
                              "rejected_background": rejected, "mean_tissue_mask_fraction": tissue_sum / max(scanned, 1)})
        print(f"[{ix}/{len(successful)}] {sample}: core={core} edge={edge} removed={rejected}", flush=True)
        
    return rows, successful, rejected_reg, slide_summary, mask_summaries

def rgb8(image):
    image = np.asarray(image[..., :3])
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.integer) and int(np.max(image)) <= 255:
        return image.astype(np.uint8)
    if np.issubdtype(image.dtype, np.integer):
        return np.clip(image.astype(np.float32) * (255.0 / np.iinfo(image.dtype).max),
                       0, 255).astype(np.uint8)
    scale = 255.0 if float(np.nanmax(image)) <= 1.5 else 1.0
    return np.clip(image * scale, 0, 255).astype(np.uint8)


def load_mask_image(path, downsample):
    try:
        image = tifffile.memmap(path)
    except ValueError:
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            levels = series.levels
            full_shape = levels[0].shape[:2] if levels else series.shape[:2]
            if len(levels) > 1:
                level = min(levels, key=lambda item: abs(
                    full_shape[0] / item.shape[0] - downsample))
                image = level.asarray()
                if image.ndim == 4:
                    image = image[0]
                if image.ndim == 3 and image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
                    image = np.moveaxis(image, 0, -1)
                return rgb8(image), full_shape, full_shape[0] / image.shape[0], full_shape[1] / image.shape[1]
            image = series.asarray()
    if image.ndim == 4:
        image = image[0]
    if image.ndim == 3 and image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
        image = np.moveaxis(image, 0, -1)
    full_shape = image.shape[:2]
    small = rgb8(image[::downsample, ::downsample, :3])
    return small, full_shape, float(downsample), float(downsample)


def render_reduced_map(sample, image_small, mask_small, rows, full_shape,
                       scale_y, scale_x, tile, map_tile, out_dir):
    h, w = full_shape
    nrows, ncols = h // tile, w // tile
    kept = {(int(r["x"]), int(r["y"])): r for r in rows if r["accepted"]}
    rejected = {(int(r["x"]), int(r["y"])): r for r in rows if not r["accepted"]}
    canvas = np.full((nrows * map_tile, ncols * map_tile, 3), 255, np.uint8)
    mask_canvas = np.zeros((nrows * map_tile, ncols * map_tile, 3), np.uint8)
    for gy in range(nrows):
        y = gy * tile
        sy, ey = int(y / scale_y), min(mask_small.shape[0], int(np.ceil((y + tile) / scale_y)))
        for gx in range(ncols):
            x = gx * tile
            sx, ex = int(x / scale_x), min(mask_small.shape[1], int(np.ceil((x + tile) / scale_x)))
            crop = image_small[sy:ey, sx:ex, :3]
            if crop.size == 0:
                continue
            thumb = cv2.resize(crop, (map_tile, map_tile), interpolation=cv2.INTER_AREA)
            mask_crop = mask_small[sy:ey, sx:ex]
            ratio = float(mask_crop.mean()) if mask_crop.size else 0.0
            iy, ix = gy * map_tile, gx * map_tile
            if (x, y) in kept:
                canvas[iy:iy + map_tile, ix:ix + map_tile] = thumb
                mask_canvas[iy:iy + map_tile, ix:ix + map_tile] = [50, 170, 70]
            elif (x, y) in rejected:
                canvas[iy:iy + map_tile, ix:ix + map_tile] = (
                    0.25 * thumb + 0.75 * np.array([230, 55, 45])).astype(np.uint8)
                mask_canvas[iy:iy + map_tile, ix:ix + map_tile] = [220, 50, 40]
            elif ratio > 0:
                canvas[iy:iy + map_tile, ix:ix + map_tile] = (
                    0.7 * thumb + 0.3 * np.array([245, 175, 40])).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, image, caption in ((f"{sample}_patch_filter_map.jpg", canvas,
                                  "Core tissue kept; rejected candidate patches red; unfiltered tissue amber"),
                                 (f"{sample}_tissue_mask_map.jpg", mask_canvas,
                                  "Green=kept, red=removed, black=outside/low tissue")):
        im = Image.fromarray(image)
        panel = Image.new("RGB", (im.width, im.height + 62), "white")
        panel.paste(im, (0, 0)); draw = ImageDraw.Draw(panel)
        draw.text((5, im.height + 4), sample, fill="black")
        draw.text((5, im.height + 27), caption, fill="black")
        panel.save(out_dir / name, quality=93)


def process_existing_manifest(cfg, ds):
    manifest_path = Path(ds.get("manifest_path", Path(ds["output_dir"]) / "manifest.json"))
    output = Path(ds["output_dir"]); map_dir = Path(ds.get("map_dir", output / "wsi_patch_maps"))
    backup = manifest_path.with_name(f"manifest_before_core_tissue_mask_{time.strftime('%Y%m%d_%H%M%S')}.json")
    shutil.copy2(manifest_path, backup)
    original = json.loads(manifest_path.read_text()); updated = json.loads(manifest_path.read_text())
    tile = int(cfg.get("patch_size", 224)); ds_factor = int(cfg.get("mask_downsample", 8))
    edge_min = float(cfg.get("edge_min_mask_fraction", 0.35)); core_min = float(cfg.get("core_min_mask_fraction", 0.70))
    path_rows = {}
    for subset, info in original.get("subsets", {}).items():
        for row in info.get("patches", []): path_rows.setdefault(row["he_path"], []).append((subset, row))
    kept = {name: [] for name in updated.get("subsets", {})}; counts = {name: {"core": 0, "edge": 0, "removed": 0} for name in kept}; decisions=[]; slides=[]
    for index, (he_path, pairs) in enumerate(sorted(path_rows.items()), 1):
        small, full_shape, scale_y, scale_x = load_mask_image(he_path, ds_factor)
        h, w = full_shape
        mask, mask_stats = tissue_mask(small, cfg.get("segmentation", {}))
        valid_path = next((row.get("valid_mask_path") for _, row in pairs if row.get("valid_mask_path")), None)
        if valid_path:
            valid = cv2.imread(str(valid_path), cv2.IMREAD_GRAYSCALE)
            if valid is None or valid.shape != (h, w): raise ValueError(f"Invalid valid mask for {he_path}")
            valid_small = cv2.resize(valid, (mask.shape[1], mask.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
            mask &= valid_small > 127
        local=[]; core=edge=removed=0
        for subset, row in pairs:
            x,y=int(row["x"]),int(row["y"]); sy,sx=int(y/scale_y),int(x/scale_x); ey=min(mask.shape[0],int(np.ceil((y+tile)/scale_y))); ex=min(mask.shape[1],int(np.ceil((x+tile)/scale_x))); crop=mask[sy:ey,sx:ex]; ratio=float(crop.mean()) if crop.size else 0.0; category="core" if ratio>=core_min else ("edge" if ratio>=edge_min else "background"); accepted=category in {"core","edge"}; result=dict(row); result.update({"tissue_mask_fraction":round(ratio,8),"patch_region":category,"accepted":accepted,"quality_reasons":[] if accepted else ["outside_or_below_tissue_mask_threshold"]}); local.append(result); decisions.append(result)
            if accepted: kept[subset].append(result); counts[subset][category]+=1
            else: counts[subset]["removed"]+=1
        label="_".join(sorted({f"{subset}_{row.get('sample','')}" for subset,row in pairs})); render_reduced_map(label, small, mask, local, full_shape, scale_y, scale_x, tile, int(cfg.get("map_tile_px",12)), map_dir); slides.append({"he_path":str(he_path),"full_shape":full_shape,"scale_y":scale_y,"scale_x":scale_x,"input_patch_rows":len(pairs),"kept_core":sum(r["patch_region"]=="core" and r["accepted"] for r in local),"kept_edge":sum(r["patch_region"]=="edge" and r["accepted"] for r in local),"removed_background":sum(not r["accepted"] for r in local),"mask":mask_stats}); print(f"[{index}/{len(path_rows)}] {label}: core={slides[-1]['kept_core']} edge={slides[-1]['kept_edge']} removed={slides[-1]['removed_background']}",flush=True); del small,mask; gc.collect()
    for subset, info in updated["subsets"].items():
        info["patches"] = kept[subset]; info["patch_count"] = len(kept[subset]); info["core_tissue_filter_input_patch_count"] = sum(counts[subset].values()); info["core_tissue_filter_kept_core"] = counts[subset]["core"]; info["core_tissue_filter_kept_edge"] = counts[subset]["edge"]; info["core_tissue_filter_removed_background"] = counts[subset]["removed"]
    updated.setdefault("metadata", {}).update({"core_tissue_mask_method":"tissue_mask_all_datasets.py Otsu+contours","core_tissue_mask_downsample":ds_factor,"core_min_mask_fraction":core_min,"edge_min_mask_fraction":edge_min,"manifest_before_core_tissue_mask":str(backup)})
    tmp=manifest_path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(updated,indent=2)); os.replace(tmp,manifest_path)
    decision_path=output/f"{ds['name']}_patch_decisions.csv"; fields=["sample","x","y","width","height","tissue_mask_fraction","patch_region","accepted","quality_reasons","he_path","codex_path"]
    with decision_path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader()
        for row in decisions: writer.writerow({**row,"quality_reasons":";".join(row["quality_reasons"])})
    summary={"dataset":ds["name"],"input_patch_rows":len(decisions),"kept_patch_rows":sum(c["core"]+c["edge"] for c in counts.values()),"removed_patch_rows":sum(c["removed"] for c in counts.values()),"subsets":counts,"slides":slides,"manifest":str(manifest_path),"backup":str(backup),"decisions":str(decision_path),"maps":str(map_dir)}; (output/f"{ds['name']}_core_tissue_summary.json").write_text(json.dumps(summary,indent=2)); return summary

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = expand_env(yaml.safe_load(args.config.read_text()))
    if cfg.get("input_mode") == "existing_manifest":
        summaries = [process_existing_manifest(cfg, ds) for ds in cfg["datasets"]]
        print(json.dumps({"datasets": summaries}, indent=2))
        return
    output = Path(cfg["output_dir"]); output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    
    if manifest_path.exists() and not (output / "manifest_before_core_tissue_mask.json").exists():
        (output / "manifest_before_core_tissue_mask.json").write_bytes(manifest_path.read_bytes())
        
    combined = {"metadata": {"dataset": "multi_dataset_core_tissue_mask", "patch_size": cfg.get("patch_size", 224),
                 "stride": cfg.get("stride", cfg.get("patch_size", 224)), "mask_downsample": cfg.get("mask_downsample", 8),
                 "core_min_mask_fraction": cfg.get("core_min_mask_fraction", 0.70),
                 "edge_min_mask_fraction": cfg.get("edge_min_mask_fraction", 0.35),
                 "segmentation": cfg.get("segmentation", {}), "method": "per-WSI H&E Otsu threshold + Contours for tissue mask"},
                "datasets": {}, "registration_rejected": []}
                
    for ds in cfg["datasets"]:
        rows, ok, rejected, slide_summary, mask_summaries = process_dataset(cfg, ds)
        dataset_name = ds["name"]
        combined["datasets"][dataset_name] = {"source_root": ds.get("source_root", ""), "registration_root": ds["registered_root"],
            "registered_pair_count": len(ok), "patch_count": len(rows), "patches": rows,
            "samples": slide_summary, "segmentation_stats": mask_summaries}
        combined["registration_rejected"].extend(rejected)
        
        source_link = output / f"{dataset_name}_source"
        registered_link = output / f"{dataset_name}_registered"
        for link, target in ((source_link, ds.get("source_root", "")), (registered_link, ds["registered_root"])):
            if target and not link.exists() and not link.is_symlink(): link.symlink_to(Path(target), target_is_directory=True)
            
        decision_path = output / f"{dataset_name}_patch_decisions.csv"
        with decision_path.open("w", newline="") as f:
            fields = ["sample", "x", "y", "sp_x", "sp_y", "width", "height", "tissue_mask_fraction", "patch_region", "accepted", "quality_reasons", "he_path", "codex_path", "valid_mask_path", "channel_names"]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for r in rows: writer.writerow({**r, "quality_reasons": ";".join(r["quality_reasons"])})
            
    tmp = output / "manifest.json.tmp"; tmp.write_text(json.dumps(combined, indent=2)); os.replace(tmp, manifest_path)
    
    summary = {"datasets": {k: {"registered_pairs": v["registered_pair_count"], "kept_patches": v["patch_count"],
                  "core": sum(s["kept_core"] for s in v["samples"]), "edge": sum(s["kept_edge"] for s in v["samples"]),
                  "removed_background": sum(s["rejected_background"] for s in v["samples"])} for k,v in combined["datasets"].items()},
               "registration_rejected": len(combined["registration_rejected"]), "manifest": str(manifest_path)}
               
    (output / "core_tissue_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()