<div align="center">

# MIAWNet

### Multi-scale Interaction and Adaptive Weighting<br>for Referring Image Segmentation in Low-altitude UAV Imagery

**Shuo Zhang · Quanzhen Chen · Haoyu Pan · Ming Li · Zizhu Fan · Qi Wu**

**Global context. Local detail. Adaptive target discrimination.**

![Task](https://img.shields.io/badge/Task-Referring_Image_Segmentation-2563eb?style=flat-square)
![Domain](https://img.shields.io/badge/Domain-Low--Altitude_UAV-0f766e?style=flat-square)
![Framework](https://img.shields.io/badge/Framework-PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![Encoders](https://img.shields.io/badge/Encoders-Swin--B_%2B_BERT-7c3aed?style=flat-square)

**[Dataset Download](https://drive.google.com/file/d/19fPBB3EHeat7bckpau0UvSKN-OuWcg7P/view?usp=drive_link)**

[Dataset](#dataset) &nbsp;·&nbsp; [Benchmark Comparison](#construction-of-the-droneris-dataset-and-its-relationship-to-related-benchmarks) &nbsp;·&nbsp; [Overview](#overview) &nbsp;·&nbsp; [Method](#method) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Getting Started](#getting-started) &nbsp;·&nbsp; [Code Guide](#code-guide)

</div>

---

## Dataset

**DroneRIS** is a fine-grained benchmark for referring image segmentation in low-altitude UAV imagery. Each image is paired with a natural-language description and a binary mask of the referred instance. Small, densely distributed objects, varying viewpoints, and nighttime scenes make precise target grounding challenging.

The manuscript describes **10,851 image–expression–mask triplets** across **eight categories**, with an approximate **7:1:2 train / validation / test split**. Source videos are kept disjoint across splits. The annotation pipeline combines box-prompted SAM 2 masks, multimodal description generation, and manual verification.

| Property | Description |
| :--- | :--- |
| Image source | CO-Drone UAV videos |
| Categories | People, car, motor, bicycle, tricycle, truck, bus, boat |
| Source patch size | 1080 × 1080 |
| Viewing angles | 30°–90°, with daytime and nighttime scenes |
| Small-object coverage | More than 90% of instances occupy less than 10% of the image |
| Split policy | Approximately 7:1:2, with source-video separation |

### Download the dataset

📥 **[Download DroneRIS.zip from Google Drive](https://drive.google.com/file/d/19fPBB3EHeat7bckpau0UvSKN-OuWcg7P/view?usp=drive_link)**

---

## Construction of the DroneRIS Dataset and Its Relationship to Related Benchmarks

Existing remote sensing and aerial Referring Image Segmentation (RIS) datasets are predominantly captured from high-altitude satellites or kilometer-altitude helicopters. Because they feature relatively fixed viewpoints, large target scales, and uniform lighting conditions, they fail to reflect key challenges of real-world low-altitude Unmanned Aerial Vehicle (UAV) operations—namely varying pitch angles, complex day–night illumination, and dense distributions of tiny objects. To bridge this gap, we construct **DroneRIS**, a fine-grained RIS benchmark tailored for low-altitude urban scenes. Curated manually from the upstream UAV detection repository **CO-Drone**, DroneRIS comprises **2,082** high-resolution (`1080 × 1080`) image patches covering continuous viewpoint variations from `30°` to `90°` as well as nighttime road scenes, yielding **10,851** image–text–mask triplets across **8** categories: *people*, *car*, *motor*, *bicycle*, *tricycle*, *truck*, *bus*, and *boat*. In our annotation pipeline, oriented bounding boxes first prompt **SAM-2** to generate pixel-level instance masks; **GPT 5.6** then drafts appearance and spatial-location descriptions from both box-overlaid full views and local target crops; finally, every mask and referring expression is manually verified and refined instance by instance. The dataset is split into training, validation, and test sets at an approximate ratio of **7 : 1 : 2**, with over **99.5%** of non-empty target masks occupying less than **10%** of the total image area.

Notably, although both **DroneRIS** and **RIS-LAD** draw raw imagery from **CO-Drone**, they are independently constructed on distinct curated image subsets, with independent annotation pipelines and task formulations. In vision–language research, whether two datasets are independent depends on sample composition, annotation protocols, and task definitions rather than whether they share an upstream image source—just as **RefCOCO**, **RefCOCO+**, **RefCOCOg**, and **gRefCOCO** all originate from **MS COCO** and share underlying bounding-box annotations, yet serve as independent standard benchmarks due to their distinct linguistic constraints and referring setups. Sharing upstream raw images and foundational auxiliary tools does not imply duplicate samples or annotations.

In terms of task paradigm and annotation content, **RIS-LAD** targets conventional **single-target referring segmentation**, restricting all **13,871** samples to a strict one-text-to-one-instance mapping. By contrast, **DroneRIS** addresses **complex referring scenarios** aligned with real-world low-altitude perception, encompassing **single-target (7,595 triplets, 70.0%)**, **multi-target (1,628 triplets, 15.0%)**, and **no-target (1,628 triplets, 15.0%)** cases. Specifically, the multi-target subset includes not only same-category multi-instance references (1,104 triplets) but also **524 cross-category joint references** (e.g., localizing both a truck and a bus in adjacent lanes within a single query). Meanwhile, no-target samples leverage real road landmarks in the image to construct deceptive counterfactual queries paired with all-empty masks, testing a model's ability to suppress false positives. Furthermore, **DroneRIS** expands the unique English vocabulary by **69.1%** over RIS-LAD (`1,708` vs. `1,010` words), incorporating rich descriptions of road structures and relative spatial orientations.

| Comparison Dimension | RIS-LAD | DroneRIS (Ours) |
| :--- | :---: | :---: |
| **Upstream Image Source & Scale** | CO-Drone (2,104 images, `1080 × 1080`) | CO-Drone (2,082 images, `1080 × 1080`) |
| **Viewpoints & Nighttime Scenes** | Low-altitude UAV viewpoint | `30°–90°` multi-angle variations, incl. nighttime scenes |
| **Categories & Total Triplets** | 8 categories / 13,871 triplets | 8 categories / 10,851 triplets |
| **Task Paradigm** | Conventional single-target RIS | Complex RIS (single-target + multi-target + no-target) |
| **Single-Target Samples** | 13,871 (100.0%) | 7,595 (70.0%) |
| **Multi-Target Samples (Same- / Cross-Cat.)** | 0 (0.0%) | 1,628 (15.0%; 1,104 same-cat. + 524 cross-cat.) |
| **No-Target Samples (Empty Mask)** | 0 (0.0%) | 1,628 (15.0%) |

<p align="center">
  <img src="assets/droneris_fig1_stats.png" width="92%" alt="Figure 1: Sample task-type distribution and cross-category joint referring statistics"/>
  <br/>
  <em><b>Figure 1:</b> Comparison of sample task-type distributions between RIS-LAD and DroneRIS, along with cross-category joint referring statistics.</em>
</p>

<p align="center">
  <img src="assets/droneris_fig2_samples.png" width="95%" alt="Qualitative sample comparison between RIS-LAD and DroneRIS"/>
</p>

## Overview

MIAWNet segments the image target specified by a natural-language expression. The model addresses two common errors in low-altitude UAV scenes: **category drift**, where a different object category is selected, and **object drift**, where another instance of the correct category is selected.

Its two main components combine global and local visual-language features, then independently weight the original and enhanced feature streams before multi-scale decoding.

<table align="center">
  <tr>
    <th align="center">73.59%</th>
    <th align="center">78.09%</th>
    <th align="center">71.12%</th>
  </tr>
  <tr>
    <td align="center">DroneRIS Test oIoU</td>
    <td align="center">RefCOCO TestA oIoU</td>
    <td align="center">RefCOCO+ TestA oIoU</td>
  </tr>
</table>

<p align="center"><sub>Results reported in Table 2 of the manuscript; not newly reproduced measurements from this code release.</sub></p>

## Method

| Component | Role |
| :--- | :--- |
| **Swin-B + BERT** | Extract hierarchical visual features and token-level text representations. |
| **Cross-modal attention** | Aggregate relevant text features at each visual location. |
| **Multi-scale Feature Interaction and Extraction (MFIE)** | Combine pooled global attention with depthwise local feature processing. |
| **Adaptive Feature Weighting (AFW)** | Learn independent signed weights for the original and enhanced feature streams. |
| **Multi-scale decoder** | Aggregate visual and semantic features across stages and restore the mask resolution. |
| **BCE + Dice** | Supervise the final mask with equally weighted pixel-level and region-level objectives. |

MFIE follows equations (1)–(4), AFW follows equations (5)–(7), and the training loss follows equations (8)–(10).

## Results

### DroneRIS benchmark

**DroneRIS test results from Table 2 of the manuscript.** oIoU is reported as a percentage; higher is better.

| Method | Backbone | oIoU ↑ |
| :--- | :--- | ---: |
| EFN | ResNet-101 | 51.13 |
| BUSNet | ResNet-101 | 51.79 |
| CGAN | DarkNet-53 | 51.01 |
| VLT | DarkNet-53 | 52.99 |
| SeqTR | DarkNet-53 | 59.68 |
| MaIL | ViT-B-16 | 62.45 |
| CRIS | ResNet-101 | 59.87 |
| ETRIS | ViT-B-16 | 59.82 |
| CNNFormer | ResNet-50 + Swin-B | 60.84 |
| BarLeRIa | CLIP-B | 62.40 |
| LAVT | Swin-B | 61.24 |
| MagNet | Swin-B | 64.36 |
| RISCLIP | CLIP-B | 63.10 |
| **MIAWNet** | **Swin-B** | **73.59** |

<details>
<summary><b>RefCOCO and RefCOCO+ results</b></summary>

MIAWNet results from Table 2 of the manuscript, evaluated with oIoU (%).

| Benchmark | Val | TestA | TestB |
| :--- | ---: | ---: | ---: |
| RefCOCO | 75.96 | 78.09 | 70.26 |
| RefCOCO+ | 66.31 | 71.12 | 58.96 |

</details>

<details>
<summary><b>DroneRIS module ablations</b></summary>

Results from Table 3 of the manuscript, described in the text as validation-set ablations. All values are percentages.

| MFIE | AFW | mIoU ↑ | oIoU ↑ | P@0.5 ↑ | P@0.7 ↑ | P@0.9 ↑ |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| — | — | 74.46 | 72.73 | 74.44 | 65.58 | 30.23 |
| ✓ | — | 75.30 | 73.12 | 74.95 | 66.06 | 30.30 |
| — | ✓ | 74.92 | 73.04 | 75.63 | 66.84 | 30.48 |
| ✓ | ✓ | **75.88** | **73.59** | **76.97** | **68.32** | **31.02** |

The full model improves mIoU and oIoU over the baseline by 1.42 and 0.86 percentage points, respectively.

</details>

These tables reproduce the values reported in the supplied manuscript. Real benchmark training has not been run for this release, and trained checkpoints are not included. Evaluation always takes an explicit split manifest because the manuscript uses both validation and test labels for DroneRIS in different sections.

## Getting Started

### 1. Installation

Run the following commands from the repository root using Python 3.10:

```bash
conda env create -f environment.yml
conda activate miawnet
python -m pip install -e .
```

Alternatively, use a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. The supplied recipe targets PyTorch 2.0.0 and torchvision 0.15.1. Select a compatible CUDA build using the [official PyTorch version guide](https://pytorch.org/get-started/previous-versions/). Python 3.12 requires a newer compatible PyTorch/torchvision pair; use `python -m pip install -e ".[refcoco]"` in that environment instead of the paper-version requirements.

<details>
<summary><b>Pretrained encoders and reproducibility</b></summary>

- Swin-B uses torchvision's ImageNet-1K checkpoint; BERT defaults to `bert-base-uncased`. Both are downloaded on first training use.
- For offline use, cache the torchvision checkpoint, point `model.bert_name` to a local BERT directory with model and tokenizer files, and set `model.local_files_only: true`.
- Both encoders are optimized end to end. Mixed precision is disabled by default and can be enabled with `training.amp: true`.
- [requirements.txt](requirements.txt) provides pinned dependencies for the manuscript's Python 3.10 / PyTorch 2.0 setup and annotation conversion.

</details>

### 2. Prepare data

```text
data/droneris/
├── images/
├── masks/
└── annotations/
    ├── train.jsonl
    ├── val.jsonl
    └── test.jsonl
```

One JSONL record describes one image–expression pair and the referred instance mask:

```json
{"id":"video03_frame001_car02","image":"images/video03/frame001.jpg","mask":"masks/video03/frame001_car02.png","text":"The white car next to the bus.","video_id":"video03"}
```

Masks use background 0 and foreground 1 or 255. Image and mask dimensions must match. Paths are relative to `data.root`, or absolute. Check masks and source-video separation before training:

```bash
python tools/check_data.py --root data/droneris \
  --manifests annotations/train.jsonl annotations/val.jsonl annotations/test.jsonl \
  --require-video-ids
```

<details>
<summary><b>Convert RefCOCO or RefCOCO+ annotations</b></summary>

Obtain trusted official referring annotations and COCO train2014 images, then convert them:

```bash
python tools/convert_refcoco.py \
  --refs "downloads/refcoco/refs(unc).p" \
  --instances downloads/refcoco/instances.json \
  --images downloads/coco/train2014 \
  --output data/refcoco
```

For RefCOCO+, use its annotation files and `--output data/refcoco_plus`. The converter preserves the official split membership and writes one record per referring expression.

</details>

### 3. Train

```bash
python train.py --config configs/droneris.yaml
```

The default recipe uses 480 × 480 images, 50 epochs, batch size 8, AdamW, weight decay 0.05, and a cosine learning rate from 3e-5 to 1e-6. No random data augmentation or auxiliary losses are applied. The checkpoint with the highest validation mIoU is saved as `best.pt`.

```bash
python train.py --config configs/droneris.yaml --resume runs/droneris/last.pt
python train.py --config configs/refcoco.yaml
python train.py --config configs/refcoco_plus.yaml
```

Training writes the resolved configuration, per-epoch metrics, `last.pt`, and `best.pt`. Resume restores the model, optimizer, scaler, and random states at an epoch boundary. Model, data, and training settings must match; runtime settings may change.

### 4. Evaluate

```bash
python evaluate.py --checkpoint runs/droneris/best.pt \
  --manifest annotations/test.jsonl --output runs/droneris/test.json

python evaluate.py --checkpoint runs/refcoco/best.pt \
  --manifest annotations/testA.jsonl --output runs/refcoco/testA.json
```

The evaluator reports oIoU, mIoU, and P@0.5/0.7/0.9 as percentages. P@X uses `IoU > X`. By default, logits are resized to the native mask dimensions before thresholding at probability 0.5. Use `--resolution resized` for training-resolution metrics, and report that choice with the results.

### 5. Predict

```bash
python predict.py --checkpoint runs/droneris/best.pt \
  --image scene.jpg --text "The white car next to the bus." \
  --output runs/demo/mask.png --overlay runs/demo/overlay.png
```

The binary mask and optional overlay retain the original image dimensions. Only load checkpoints from a trusted source.

<details>
<summary><b>Run module ablations</b></summary>

```bash
python train.py --config configs/ablations/baseline.yaml
python train.py --config configs/ablations/mfie.yaml
python train.py --config configs/ablations/afw.yaml
python train.py --config configs/droneris.yaml --output runs/ablations/full
```

The same data and training defaults are used for all variants. `bash scripts/ablations.sh` runs them sequentially on Linux.

</details>

## Code Guide

<details>
<summary><b>Repository structure</b></summary>

```text
MIAWNet/
├── configs/                   # Dataset and ablation configurations
├── src/miawnet/
│   ├── models/                # Encoders, cross-modal attention, MFIE, AFW, decoder
│   ├── data.py                # Image-expression-mask loader
│   ├── losses.py              # BCE + Dice
│   ├── metrics.py             # oIoU, mIoU, P@X
│   └── engine.py              # Training, evaluation, checkpoint utilities
├── scripts/                   # Linux launch scripts
├── tools/                     # Data audit and RefCOCO conversion
├── tests/                     # Numerical and integration checks
├── train.py                   # Training entry point
├── evaluate.py                # Evaluation entry point
├── predict.py                 # Prediction entry point
├── environment.yml            # Python 3.10 environment recipe
├── requirements.txt
└── CITATION.cff
```

</details>

| Component | Implementation |
| :--- | :--- |
| Main architecture and encoders | [network.py](src/miawnet/models/network.py) |
| Cross-modal attention, MFIE, AFW, decoder | [modules.py](src/miawnet/models/modules.py) |
| Dataset | [data.py](src/miawnet/data.py) |
| Training objective | [losses.py](src/miawnet/losses.py) |
| Evaluation metrics | [metrics.py](src/miawnet/metrics.py) |
| Training and checkpoint handling | [engine.py](src/miawnet/engine.py) · [train.py](src/miawnet/train.py) |

<details>
<summary><b>Development checks</b></summary>

```bash
python -m pip install -e ".[dev,refcoco]"
ruff check src tests train.py evaluate.py predict.py tools
ruff format --check src tests train.py evaluate.py predict.py tools
pytest -q
```

Tests use synthetic data and compact injected encoders without pretrained downloads. The GitHub Actions workflow runs the checks on pushes and pull requests.

</details>

## Citation

Please cite the MIAWNet manuscript when using this work. Author and title metadata are provided in [CITATION.cff](CITATION.cff); the supplied manuscript does not include a DOI or publication venue.

```bibtex
@unpublished{zhang_miawnet,
  title  = {MIAWNet: Multi-scale Interaction and Adaptive Weighting for
            Referring Image Segmentation in Low-altitude UAV Imagery},
  author = {Zhang, Shuo and Chen, Quanzhen and Pan, Haoyu and
            Li, Ming and Fan, Zizhu and Wu, Qi},
  note   = {Manuscript}
}
```

## Acknowledgements

The encoders use [torchvision](https://github.com/pytorch/vision) and [Hugging Face Transformers](https://github.com/huggingface/transformers), following the [Swin Transformer](https://github.com/microsoft/Swin-Transformer) and [BERT](https://github.com/google-research/bert) architectures. RefCOCO instance masks are prepared with [COCO API](https://github.com/cocodataset/cocoapi). Research references are listed in the supplied manuscript.

---

<p align="center"><a href="#miawnet">Back to top ↑</a></p>
