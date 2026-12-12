#!/usr/bin/env python3
"""Regenerate registration triptychs without rerunning image registration."""
import argparse
import json
import logging, os
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml

LOG = logging.getLogger("regenerate_previews")
cv2.setNumThreads(2)
PREVIEW_MAX_SIDE = 1200
SP_DISPLAY_PERCENTILES = (1.0, 99.5)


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
        series = tif.series[0]
        image = series.asarray()
        axes = series.axes.upper()
    if axes in {"YXS", "YXC"}:
        return np.asarray(image[..., :3])
    if axes in {"CYX", "SYX"} and image.shape[0] >= 3:
        return np.moveaxis(image[:3], 0, -1)
    raise ValueError(f"Unsupported registered HE axes/shape: {axes}, {image.shape}")


def read_sp_hoechst_plane(path, channel, z_indices):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes, shape = series.axes.upper(), tuple(series.shape)
        if axes == "CYX":
            plane = tif.pages[channel].asarray()
            z_index = None
        elif axes in {"ZCYX", "TCYX"}:
            z_count, channel_count = shape[:2]
            if not 0 <= channel < channel_count:
                raise ValueError(f"SP channel {channel} outside shape {shape}")
            indices = list(range(z_count)) if z_indices is None else [int(z) for z in z_indices]
            if not indices or any(z < 0 or z >= z_count for z in indices):
                raise ValueError(f"Invalid Z indices {indices} for {shape}")
            z_index = indices[len(indices) // 2]
            plane = tif.pages[z_index * channel_count + channel].asarray()
        elif axes == "YX":
            plane = series.asarray()
            z_index = None
        else:
            raise ValueError(f"Unsupported SP axes/shape: {axes}, {shape}")
    return plane, z_index


def resize_preview(image, max_side, interpolation=cv2.INTER_AREA):
    h, w = image.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale == 1.0:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=interpolation)


def display_he(rgb, max_side):
    small = resize_preview(rgb, max_side).astype(np.float32)
    # A shared scale keeps the source RGB channel balance and avoids false hues.
    sample = small[::max(1, max(small.shape[:2]) // 800),
                   ::max(1, max(small.shape[:2]) // 800)]
    lo, hi = np.percentile(sample, [0.5, 99.5])
    return np.uint8(np.clip((small - lo) / max(float(hi - lo), 1e-6), 0, 1) * 255)


def display_hoechst(plane):
    """Display one raw Hoechst plane; only resize and linear display-window scaling."""
    signal = resize_preview(plane, PREVIEW_MAX_SIDE).astype(np.float32)
    values = signal[::max(1, max(signal.shape) // 900), ::max(1, max(signal.shape) // 900)]
    lo, hi = np.percentile(values, SP_DISPLAY_PERCENTILES)
    return np.uint8(np.clip((signal - lo) / max(float(hi - lo), 1e-6), 0, 1) * 255)


def render_triptych(rgb, sp_raw_plane, sp_z_index, mask, output):
    he = display_he(rgb, PREVIEW_MAX_SIDE)
    sp = display_hoechst(sp_raw_plane)
    mask_small = resize_preview(mask, PREVIEW_MAX_SIDE, cv2.INTER_NEAREST) > 0
    if he.shape[:2] != sp.shape or sp.shape != mask_small.shape:
        raise ValueError(f"Preview shape mismatch: HE={he.shape}, SP={sp.shape}, mask={mask_small.shape}")

    # Colorize the grayscale Hoechst signal cyan and retain H&E in its source colors.
    sp_color = np.zeros((*sp.shape, 3), np.uint8)
    sp_color[..., 1] = sp
    sp_color[..., 2] = sp
    overlay = np.uint8(np.clip(0.62 * he.astype(np.float32) +
                               0.55 * sp_color.astype(np.float32), 0, 255))
    for image in (he, sp_color, overlay):
        image[~mask_small] = (image[~mask_small] * 0.22).astype(np.uint8)

    panels = [he, np.repeat(sp[..., None], 3, axis=2), overlay]
    z_label = f"Z={sp_z_index}" if sp_z_index is not None else "2D plane"
    labels = ["Registered H&E (source RGB)",
              f"Raw Hoechst ({z_label}; linear display scaling)",
              "Overlay: H&E + cyan Hoechst | dim = invalid HE area"]
    gap, title_h = 18, 34
    height = panels[0].shape[0]
    width = sum(p.shape[1] for p in panels) + gap * 2
    canvas = np.full((height + title_h, width, 3), 245, np.uint8)
    x = 0
    for panel, label in zip(panels, labels):
        canvas[title_h:, x:x + panel.shape[1]] = panel
        cv2.putText(canvas, label, (x + 8, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (25, 25, 25), 1, cv2.LINE_AA)
        x += panel.shape[1] + gap
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
                       [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Could not write {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="Registration YAML that defines datasets and output_root")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = expand_env(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    root = Path(cfg["output_root"])
    done = 0
    errors = 0
    for ds in cfg["datasets"]:
        outdir = root / ds["name"]
        transforms = sorted((root / ds["name"]).glob("*_transform.json"))
        for transform_path in transforms:
            try:
                info = json.loads(transform_path.read_text(encoding="utf-8"))
                if not info.get("registration_quality_pass"):
                    LOG.warning("Skipping rejected registration: %s", transform_path.stem)
                    continue
                key = info["sample"]
                registered = root / ds["name"] / f"{key}_HE_to_CODEX.tif"
                mask_path = root / ds["name"] / f"{key}_valid_mask.png"
                sp_path = Path(info["fixed_sp"])
                rgb = read_he(registered)
                sp_plane, z_index = read_sp_hoechst_plane(
                    sp_path,
                    int(info.get("sp_channel", ds.get("sp_channel", 0))),
                    info.get("sp_z_indices", ds.get("sp_z_indices")))
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(mask_path)
                output = outdir / f"{key}_registration_preview.jpg"
                render_triptych(rgb, sp_plane, z_index, mask, output)
                done += 1
                LOG.info("[%s] %s -> %s", ds["name"], key, output)
            except Exception:
                errors += 1
                LOG.exception("Failed preview for %s", transform_path)
    LOG.info("Finished: %d previews written, %d errors", done, errors)
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
