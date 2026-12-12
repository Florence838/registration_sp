# Registration and Spatial Proteomics Preprocessing

This repository contains source code for paired histology and spatial-protein image registration, registration quality control, tissue patch filtering, and visualization. It does not include images, manifests, annotations, pretrained weights, or generated outputs.

## Environment

Use Python 3.10 or newer. Install dependencies with `pip install -r requirements.txt`. The image readers require `tifffile`, `zarr`, and their selected codecs. The registration and quality-control scripts also use OpenCV, NumPy, SciPy, Matplotlib, and PyYAML.

## Configure paths

Copy an example YAML file and replace `${DATA_ROOT}` and `${OUTPUT_ROOT}` with environment variables that point to your local data and output folders. Paths are expanded when the YAML is loaded. The example files use generic directory names and contain no sample-specific file paths.

```bash
export DATA_ROOT=/path/to/paired_images
export OUTPUT_ROOT=/path/to/analysis_outputs
export REGISTRATION_CONFIG=configs/registration.example.yaml
export REGISTRATION_QC_CONFIG=configs/registration_qc.example.yaml
bash registration/run_full_pipeline.sh
```

For centroid-based registration QC, run `quality_control/src/qc_registered_pairs.py --config <your-config.yaml>`. For tissue patch filtering, run `patch_filtering/tissue_mask_all_datasets.py --config <your-config.yaml>`. Both tools accept YAML configuration and write results only under the configured output directory.

The code assumes paired images are already accessible to the user and does not download or redistribute data. Validate channel axes, stain channels, pixel sizes, and thresholds for each acquisition before interpreting the QC scores.
