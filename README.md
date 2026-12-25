# RoSpec-SubAD

Reference implementation for **RoSpec-SubAD: Training-Free Robust Spectral-Subspace Modeling for Contaminated and Illumination-Shifted Few-Shot Industrial Anomaly Detection**.

Authors: Mingxu Yin\*, Runlin Li, Rui Liu, Qiang Wen (School of Intelligence Technology, Geely University of China).  
Correspondence: `yinmingxu@guc.edu.cn`

This repository provides source code and official dataset download links only. Pretrained Vision Transformer weights (DINOv2 / OpenCLIP) are downloaded automatically via `timm` at runtime; no weights, datasets, or cached outputs are stored in this repository.

## Structure

```text
RoSpec-SubAD/
├── requirements.txt
├── requirements_trt.txt
└── rospec_subad/
    ├── datasets.py
    ├── features.py
    ├── methods.py
    ├── metrics.py
    ├── run_benchmark.py
    ├── run_ablation_suite.py
    └── deploy_tensorrt.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: TensorRT 11.5 deployment
pip install -r requirements_trt.txt
```

## Datasets

Download the public benchmarks from their official pages and place them under `<DATA_ROOT>`:

- **MVTec-AD**: https://www.mvtec.com/company/research/datasets/mvtec-ad -> `<DATA_ROOT>/mvtec_ad/`
- **VisA**: https://github.com/amazon-science/spot-diff -> `<DATA_ROOT>/visa/` (`split_csv/1cls.csv` + category folders)
- **BTAD**: https://avires.dimi.uniud.it/papers/btad/btad.zip -> `<DATA_ROOT>/btad/` (`01/`, `02/`, `03/`)

## Usage

Quick synthetic smoke test (no dataset required):

```bash
python rospec_subad/run_benchmark.py --dry-run --output-dir ./outputs/dry_run
```

Main contamination benchmarks (5 seeds):

```bash
python rospec_subad/run_benchmark.py --data-root /path/to/datasets --datasets mvtec,btad --seeds 42,43,44,45,46 --batched-zeroshot --output-dir ./outputs/exp01_mvtec_btad
python rospec_subad/run_benchmark.py --data-root /path/to/datasets --datasets visa --seeds 42,43,44,45,46 --batched-zeroshot --output-dir ./outputs/exp02_visa
```

Illumination and capture shift stress tests (6 shifts, 5 seeds):

```bash
python rospec_subad/run_benchmark.py --data-root /path/to/datasets --datasets mvtec --contam-specs "8:0,3" --shifts dark,bright,low_contrast,gamma,blur,noise --seeds 42,43,44,45,46 --output-dir ./outputs/exp03_shifts
```

Backbone scaling, eigenvalue rank audit, and sensitivity sweeps:

```bash
python rospec_subad/run_ablation_suite.py --data-root /path/to/datasets --seeds 42,43,44,45,46 --output-dir ./outputs/exp04_ablations
```

NVIDIA TensorRT 11.5 FP16 latency and accuracy fidelity benchmark:

```bash
python rospec_subad/deploy_tensorrt.py --data-root /path/to/datasets --seeds 42,43,44,45,46 --output-dir ./outputs/exp05_tensorrt
```
