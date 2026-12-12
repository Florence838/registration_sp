#!/usr/bin/env python3
"""Config-driven launcher for registered H&E/CODEX patch visualization."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import yaml

SCRIPT = Path(__file__).resolve().parent / "src" / "visualize_patch.py"
FLAGS = {
    "full_channel": "--full-channel", "markers_only": "--markers-only",
    "all_markers": "--all-markers", "recompute_stats": "--recompute-stats",
    "no_subset_stats": "--no-subset-stats",
}
OPTIONS = {
    "dataset": "--dataset", "he": "--he", "codex": "--codex", "x": "--x", "y": "--y",
    "size": "--size", "channel": "--channel", "marker": "--marker", "channel_names": "--channel-names",
    "subset_dir": "--subset-dir", "stats_cache": "--stats-cache", "manifest": "--manifest",
    "sample": "--sample", "patch_index": "--patch-index", "channel_labels": "--channel-labels",
    "output": "--output", "vmin": "--vmin", "vmax": "--vmax", "percentile_low": "--percentile-low",
    "percentile_high": "--percentile-high", "display_transform": "--display-transform",
    "af_channel": "--af-channel", "af_lambda": "--af-lambda", "af_bias": "--af-bias",
}

def config_argv(cfg):
    values = cfg.get("visualization", cfg)
    argv=[]
    for key,flag in OPTIONS.items():
        value=values.get(key)
        if value is not None:
            argv.extend([flag,str(value)])
    for key,flag in FLAGS.items():
        if values.get(key): argv.append(flag)
    mode=values.get("mode")
    if mode:
        if mode not in {"full-channel","markers-only","all-markers"}:
            raise ValueError("mode must be full-channel, markers-only, or all-markers; use channel/marker fields for single channels")
        argv.append("--"+mode)
    return argv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,help="YAML visualization configuration")
    p.add_argument("--print-config-schema",action="store_true")
    known,overrides=p.parse_known_args()
    if known.print_config_schema:
        print(json.dumps({"visualization":{"dataset":"Image_Pair | CRC_FFPE | Bone_Marrow","he":"registered H&E TIFF","codex":"CODEX/SP TIFF","x":0,"y":0,"size":224,"mode":"full-channel | markers-only | all-markers","channel":None,"marker":None,"channel_names":None,"subset_dir":None,"manifest":None,"sample":None,"patch_index":None,"output":"output directory","percentile_low":1,"percentile_high":99,"display_transform":"linear | miphei-log"}},indent=2));return 0
    if known.config is None:
        cmd=[sys.executable,str(SCRIPT),*overrides]
    else:
        cfg=yaml.safe_load(known.config.read_text(encoding="utf-8")) or {}
        base=config_argv(cfg)
        # A CLI mode selection replaces a mode set by the config.
        if any(x in overrides for x in ("--channel","--marker","--full-channel","--markers-only","--all-markers")):
            clean=[]
            skip=False
            mode_flags={"--channel","--marker","--full-channel","--markers-only","--all-markers"}
            for token in base:
                if skip:
                    skip=False
                    continue
                if token in mode_flags:
                    skip=token in {"--channel","--marker"}
                    continue
                clean.append(token)
            base=clean
        cmd=[sys.executable,str(SCRIPT),*base,*overrides]
    return subprocess.call(cmd)
if __name__=="__main__":raise SystemExit(main())
