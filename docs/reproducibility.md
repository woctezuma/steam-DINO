# Reproducibility

## Pinned software

The workflow no longer clones mutable branches or copies source files between repositories. Python dependencies are pinned in `requirements.txt`:

| Dependency | Version |
| --- | --- |
| NumPy | 2.2.6 |
| Pillow | 11.3.0 |
| PyTorch | 2.7.1 |
| torchvision | 0.22.1 |

DINO source code is loaded from `facebookresearch/dino` at commit `7c446df5b9f45747937fb0d72314eb9f7b66930a`. The former `match-steam-banners` branch `facebook-dino`, at commit `8ac9be6eae39902487e5c495d65b89faaee01bd0`, was used as the behavioral reference for this implementation; it is not a runtime dependency. The unused CLIP installation was removed.

## Model configuration

`steam_dino/config.py` is the single source of truth for model architecture, checkpoint, preprocessing, feature style, block count, patch-token pooling, and output dimension.

| Name | DINO model | Style | Last blocks | Patch pooling | Features |
| --- | --- | --- | ---: | --- | ---: |
| `SimpleS16` | ViT-S/16 | Simple | 4 | No | 384 |
| `ComplexS16` | ViT-S/16 | Complex | 4 | No | 1536 |
| `SimpleS8` | ViT-S/8 | Simple | 4 | No | 384 |
| `ComplexS8` | ViT-S/8 | Complex | 4 | No | 1536 |
| `SimpleB16` | ViT-B/16 | Simple | 1 | Yes | 768 |
| `ComplexB16` | ViT-B/16 | Complex | 1 | Yes | 1536 |
| `SimpleB8` | ViT-B/8 | Simple | 1 | Yes | 768 |
| `ComplexB8` | ViT-B/8 | Complex | 1 | Yes | 1536 |

Every configuration resizes the smallest image edge to 256 with bicubic interpolation, center-crops to 224×224, converts to a tensor, and applies the original DINO normalization exactly once to the source image. Unlike the legacy notebook, there is no preliminary square resize. When the archived 224×224 images are used, this matches the original preprocessing path. Simple features use the CLS output. Complex features concatenate CLS tokens from the configured last blocks and, for Base models, mean-pooled patch tokens from the final block. All outputs are L2-normalized.

## Install and test

Run commands from the repository root:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m steam_dino configs
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

The unit tests use synthetic features and do not download models or datasets. They cover configuration dimensions, cosine search, self-exclusion, Recall@k, MRR, benchmarking, checksum verification, smoke-test validation, and export integrity.

## Images and feature extraction

Name each image with its numeric Steam app ID, for example `570.jpg`. JPG, JPEG, and PNG files are supported. Duplicate IDs and non-numeric filenames are rejected before model loading.

```bash
.venv/bin/python -m steam_dino extract \
  --image-dir data/resized_vertical_steam_banners \
  --output data/features.SimpleB16.npy \
  --model SimpleB16 \
  --device auto \
  --batch-size 16
```

Use `--device cpu` to force CPU execution. Extraction writes `features.SimpleB16.npy` and `features.SimpleB16.json`. The sidecar records the complete model configuration, pinned DINO revision, ordered app IDs, feature dimensions, and the feature file's SHA-256 digest. Loading rejects missing sidecars, model mismatches, revision mismatches, app-ID mismatches, non-finite values, and digest mismatches.

## Smoke test

Run a real model on two or three local images:

```bash
.venv/bin/python -m steam_dino smoke-test \
  data/resized_vertical_steam_banners/570.jpg \
  data/resized_vertical_steam_banners/730.jpg \
  --model SimpleS16 \
  --device cpu \
  --k 1
```

The test checks the expected feature shape, finite values, L2 normalization, nearest-neighbor output, and self-exclusion. The synthetic unit-test smoke test runs without PyTorch or model downloads; the command above performs the real image/preprocessing/model check.

## Search, unique games, and export

```bash
.venv/bin/python -m steam_dino search \
  --features data/features.SimpleB16.npy \
  --query-app-id 570 \
  --k 10

.venv/bin/python -m steam_dino unique \
  --features data/features.SimpleB16.npy \
  --limit 250

.venv/bin/python -m steam_dino export \
  --features data/features.SimpleB16.npy \
  --output-dir data_export \
  --neighbors 100
```

Search uses batched NumPy cosine similarity and runs on CPU or GPU-extracted features. Export excludes each game itself and writes app IDs, neighbor indices, scores, and a checksummed metadata file. File replacement uses temporary files and atomic renames; the workflow does not use destructive shell commands or symlinks.

## Artifact sources and checksums

The historical input release is available at <https://github.com/woctezuma/steam-DINO/releases/tag/input>. Its release record was created on 2021-09-29. The upstream release and DINO checkpoint servers do not publish SHA-256 digests through their APIs, so this repository does not invent them.

| Artifact | Bytes |
| --- | ---: |
| `app_ids.json` | 307,884 |
| `app_names.json` | 813,886 |
| `resized_vertical_steam_banners_v2.tar.gz` | 737,155,671 |
| `dino_deitsmall16_pretrain.pth` | 86,710,517 |
| `dino_deitsmall8_pretrain.pth` | 86,728,949 |
| `dino_vitbase16_pretrain.pth` | 343,242,485 |
| `dino_vitbase8_pretrain.pth` | 343,279,349 |

After obtaining files from a trusted source, record their digests and verify them later:

```bash
.venv/bin/python -m steam_dino checksum \
  data/resized_vertical_steam_banners_v2.tar.gz \
  data/features.SimpleB16.npy \
  --root . \
  --output data/checksums.sha256

.venv/bin/python -m steam_dino verify \
  --manifest data/checksums.sha256 \
  --root .
```

To require verification during a download, supply a trusted digest and, optionally, the expected size:

```bash
.venv/bin/python -m steam_dino download \
  --url https://github.com/woctezuma/steam-DINO/releases/download/input/resized_vertical_steam_banners_v2.tar.gz \
  --output data/resized_vertical_steam_banners_v2.tar.gz \
  --sha256 TRUSTED_SHA256_DIGEST \
  --size 737155671
```

The same option is available for model extraction as `--checkpoint-sha256`. An existing file with a mismatched digest is left untouched, partial downloads use a `.part` suffix, and failed downloads do not replace the destination.
