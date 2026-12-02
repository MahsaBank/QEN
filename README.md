# QEN

**Quality Evaluation Network for electron microscopy images**

QEN is a deep learning tool that automatically assigns a *quality score* to electron microscopy (EM) tiles. It is built on a fine-tuned ResNet50 backbone and predicts a continuous quality score (0–1) for each tile, which can be used to flag low-quality acquisitions during or after an EM imaging session.

Citation:
Bank Tavakoli, M., & Morgan, J. L. (2024). Evaluating the quality of serial EM sections with deep learning. Microscopy and Microanalysis, 30(3), 501-507. https://doi.org/10.1093/mam/ozae033. PMID: 38701183; PMCID: PMC11223646.

## Overview

Large EM montages are made of many tiles, and a handful of them are often unusable (out of focus, drifted, contaminated, etc.). QEN helps by:

- Reading each tile (large single-band TIFFs are supported via GDAL),
- Sampling a set of 512×512 patches from the tile,
- Scoring each patch with a trained CNN and averaging the patch scores into a single tile-level **quality score**.

The score is written to a JSON file, or to an Excel sheet when running in folder-monitoring mode.

## Repository structure

| File | Description |
|------|-------------|
| `base_models_v1.py` | Model definition: ResNet50 backbone + `GlobalAvgPool2D` → `Dense(512)` → `Dense(10)` → `Dense(1, linear)` regression head (Adam + MSE). |
| `train_v4.py` | Two-stage training script (dense layers first, then the full network). |
| `predict_quality_scores.py` | Batch scoring of all tiles matching a filename pattern; writes results to JSON. |
| `QEN_evaluate.py` | Standalone variant of the batch scorer (loads the model and writes a JSON of quality scores). |
| `QEN_folderMonitor.py` | Watches a folder, scores newly appearing tiles every 5 seconds, and appends results to `quality_scores.xlsx` and `qualResult.json`. |
| `utilities.py` | Patch extraction (`extract_patches`) and the training data generator (`DataSequence`). |
| `requirements.txt` | Python dependencies. |

## Requirements

- Python 3.7+ (tested with TensorFlow 2.x)
- TensorFlow / Keras
- NumPy, Pillow, openpyxl
- GDAL (optional, but recommended for reading large single-band EM TIFFs; easiest to install via `conda install -c conda-forge gdal`)

```bash
pip install -r requirements.txt
```

> **Note:** `GDAL` may fail to install with plain `pip` on some systems; using a conda environment is recommended.

## Usage

### 1. Score a folder of tiles

`predict_quality_scores.py` scores every tile in a folder whose name matches a pattern and writes a JSON file:

```bash
python predict_quality_scores.py \
    --tiles_path /path/to/tiles \
    --write_path /path/to/output \
    --output_name quality_scores \
    --model_file ./model_lrDense0001_lrAll001_22_0.000_epoch38.hdf5 \
    --num_patches 9 \
    --use_gdal True \
    --tile_pattern "*Tile*" \
    --tile_format .tif
```

Options:

| Argument | Default | Description |
|----------|---------|-------------|
| `--tiles_path` | — | Path to the folder containing the tiles. |
| `--write_path` | `./` | Where to write the output JSON. |
| `--output_name` | `quality_scores` | Name of the output JSON file (without extension). |
| `--model_file` | `./model_lrDense0001_lrAll001_22_0.000_epoch38.hdf5` | Path to the trained Keras model (`.hdf5`). |
| `--num_patches` | `9` | Number of 512×512 patches sampled per tile (`None` = use all patches). |
| `--use_gdal` | `True` | Read tiles as single-band rasters with GDAL (replicated to 3 channels). Set `False` to load with Keras/PIL instead. |
| `--tile_pattern` | `*Tile*` | Glob pattern for tile filenames. |
| `--tile_format` | `.tif` | Tile file extension. |

Output is a JSON list, e.g.:

```json
[
  {"image_name": "/path/to/tiles/w5_2_Sec001_Tile_0001.tif", "quality_score": 0.87}
]
```

`QEN_evaluate.py` works the same way (same arguments) but loads the model internally inside the scoring loop.

### 2. Monitor a folder in real time

`QEN_folderMonitor.py` keeps running, detects new tiles as they appear, scores them, and appends the results to `quality_scores.xlsx` and `qualResult.json` in the same folder:

```bash
python QEN_folderMonitor.py \
    --tiles_path /path/to/tiles \
    --model_file ./model_lrDense0001_lrAll001_22_0.000_epoch38.hdf5 \
    --num_patches 9 \
    --use_gdal True \
    --tile_format .png
```

Stop it with `Ctrl+C`. Previously scored tiles are remembered in `qualResult.json`, so restarting the monitor does not rescore old tiles.

### 3. Train your own model

`train_v4.py` expects a JSON file containing a list of samples with an image path and a quality label:

```json
[
  {"image_name": "/path/to/image_1.png", "label": 8},
  {"image_name": "/path/to/image_2.png", "label": 3}
]
```

```bash
python train_v4.py \
    --data_dir /path/to/train_dataset.json \
    --train_dir /path/to/output \
    --num_class 1 \
    --batch_size 20 \
    --epochs_train_dense 10 \
    --epochs_train_all 100 \
    --learning_rate_dense 0.0001 \
    --learning_rate_all 0.001 \
    --crop_size 512 512
```

Training details:

- **Backbone:** ResNet50 pre-trained on ImageNet.
- **Two-stage training:** first the backbone is frozen and only the dense head is trained (`epochs_train_dense`, lr `0.0001`); then all layers are unfrozen and fine-tuned (`epochs_train_all`, lr `0.001`).
- **Loss:** mean squared error (MSE); labels are scaled by `0.1` so scores lie in [0, 1].
- **Split:** 95% train / 5% validation (`random_state=42`).
- **Outputs:** TensorBoard logs in `train_dir/logs/` and weights checkpoints in `train_dir/weights/` named `weights_<name>_<epoch>_<loss>.hdf5`.

You can monitor training with:

```bash
tensorboard --logdir /path/to/output/logs
```

## How scoring works

1. The tile is loaded (via GDAL single-band → 3-channel stack, or as an RGB image) and inverted (`255 − img`).
2. A grid of non-overlapping 512×512 patches is generated; `num_patches` of them are sampled at random.
3. Each patch is passed through the network and the **mean of the patch predictions** is reported as the tile quality score.

## Pre-trained weights

The scripts default to the trained model file `model_lrDense0001_lrAll001_22_0.000_epoch38.hdf5`, which is not included in this repository. If you need access to the pre-trained weights, please open an issue or contact the repository maintainers.

## License

This project is released under the [MIT License](LICENSE).
