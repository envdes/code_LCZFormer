# LCZFormer: Learning Factorized Urban Surface–Climate Representations for Cross-City Urban Climate Emulation

**KDD 2027 | AI for Science Track**

**Authors:** Yu Zhang, Jiyang Xia, Yuan Sun, Bo Liu, Xihan Yao, Fei Jiang, Junjie Yu, Mingfei Sun, **Zhonghua Zheng**\*

\* Corresponding author

**Paper:** [ACM Digital Library](https://doi.org/10.1145/3862868.3871644)

**Data and Checkpoints:** [Baidu Netdisk](https://pan.baidu.com/s/16qM-5ggV7rHH4lT7eOpvKg) (Access code: `f9N5`, forthcoming)

![](./image/motivation.png)

## 1. Overview

This repository contains the official implementation of **LCZFormer**, a physics-informed deep learning framework for fine-grained urban climate emulation across heterogeneous urban environments.

LCZFormer predicts hourly 2-m air temperature, specific humidity, and dew-point temperature for ten urban Local Climate Zones (LCZs 1–10) by factorizing shared atmospheric forcing and LCZ-specific surface characteristics.

The framework is designed to:

- Learn factorized representations of atmospheric forcing and urban surface characteristics for cross-city urban climate emulation.
- Capture LCZ-specific responses and inter-LCZ dependencies through LCZ query embeddings, temporal cross-attention, and masked inter-LCZ self-attention.
- Support urban climate emulation under future climate conditions (2070–2074) through a forcing-residual prediction formulation.

![](./image/pipeline.png)

## 2. Repository Structure

```text
LCZFormer/
├── baseline/       # Baseline model implementations
├── config/         # Example model configurations
├── image/          # Framework and motivation figures
├── main/           # Training, inference, evaluation, and data processing
├── scripts/        # Smoke tests using synthetic data
├── src/            # Core LCZFormer implementation
├── utils/          # Utility functions
├── LICENSE
├── README.md
└── requirements.txt
```

| File | Description |
| --- | --- |
| `src/UCformer.py` | LCZFormer architecture, LCZ query variants, and conditioning adapter |
| `src/UCformer_blocks.py` | Attention modules and prediction heads |
| `src/dataloader_lcz.py` | Multi-city data loading, masking, feature selection, and normalization |
| `src/lcz_pipeline.py` | Residual target formulation, loss functions, and training utilities |
| `src/eval_utils.py` | Temporal alignment, prediction aggregation, and evaluation metrics |
| `main/train.py` | Unified training entry point |
| `main/inference.py` | Model inference and prediction export |
| `main/evaluate.py` | City- and LCZ-level evaluation |
| `main/build_lczformer_1h_parquet_from_h0.py` | Dataset construction from CLMU simulation outputs |
| `main/prebuild_lcz_sequence_cache.py` | Optional sequence caching for efficient training |

## 3. Data and Pretrained Checkpoints

The processed datasets and pretrained model checkpoints will be made available through the following external repository due to their large file sizes.

| Resource | Download |
| --- | --- |
| Processed LCZ-level datasets and pretrained checkpoints | [Baidu Netdisk](https://pan.baidu.com/s/16qM-5ggV7rHH4lT7eOpvKg) |
| Access code | `f9N5` |

The data and checkpoints are not included directly in this GitHub repository.

### 3.1. Datasets

The dataset covers six geographically and climatically diverse cities: London, New York, Rome, São Paulo, Shanghai, and Singapore.

The processed dataset is organized into four chronological subsets:

| Split | Period | Purpose |
| --- | --- | --- |
| Training | 2020–2044 | Model training |
| Validation | 2045–2049 | Model selection |
| Testing | 2050–2054 | Temporal generalization |
| Future | 2070–2074 | Future climate emulation |

After downloading and extracting the dataset, ensure that the data directory contains `metadata.json`, the corresponding city-level metadata, and the following per-city parquet files:

```text
<datapath>/<city>/parquet/
├── train.parquet
├── val.parquet
├── test.parquet
└── future_2070to2074_test.parquet
```

The future climate split is optional for standard training and evaluation.

Alternatively, the processed datasets can be constructed from CLMU simulation outputs, urban surface characteristics, and atmospheric forcing using:

```text
main/build_lczformer_1h_parquet_from_h0.py
```

The required raw inputs must be obtained separately.

### 3.2. Pretrained Checkpoints

Pretrained LCZFormer checkpoints will be provided through the download link above.

Once available, download the checkpoint and specify its local path using the `--checkpoint` argument during inference.

Users can also train their own models from scratch and save the resulting checkpoints using `--save-path`.

## 4. Environment Setup

We recommend using Python 3.10 and an isolated Conda environment.

```bash
conda create -n lczformer python=3.10.13 -y
conda activate lczformer
```

Install the appropriate PyTorch version for your hardware and CUDA environment by following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

All subsequent commands should be executed from the repository root.

## 5. Running Experiments

The repository provides a unified interface for LCZFormer and six baseline models.

| Model | Command-line identifier |
| --- | --- |
| LCZFormer | `lczformer` |
| UCformer | `ucformer` |
| Transformer | `transformer` |
| MLP_CSB | `mlp` |
| LSTNet_modified | `lstnet` |
| Informer_modified | `informer` |
| LightGBM | `lightgbm` |

Model-specific arguments can be inspected using:

```bash
python main/train.py --model lczformer --help
```

### 5.1. Training

**LCZFormer**

```bash
python main/train.py \
    --model lczformer \
    --config config/lczformer_example.json \
    --datapath /your/data/path/ \
    --save-path checkpoints/lczformer.pt
```

**UCformer**

```bash
python main/train.py \
    --model ucformer \
    --datapath /your/data/path/ \
    --save-path checkpoints/ucformer.pt
```

**MLP_CSB**

```bash
python main/train.py \
    --model mlp \
    --datapath /your/data/path/ \
    --save-path checkpoints/mlp.pt
```

**Transformer**

```bash
python main/train.py \
    --model transformer \
    --datapath /your/data/path/ \
    --save-path checkpoints/transformer.pt
```

**LSTNet**

```bash
python main/train.py \
    --model lstnet \
    --datapath /your/data/path/ \
    --save-path checkpoints/lstnet.pt
```

**Informer**

```bash
python main/train.py \
    --model informer \
    --datapath /your/data/path/ \
    --save-path checkpoints/informer.pt
```

**LightGBM**

```bash
python main/train.py \
    --model lightgbm \
    --datapath /your/data/path/ \
    --model-dir checkpoints/lightgbm
```

**Note:** `config/lczformer_example.json` provides an illustrative configuration. Explicit command-line arguments override the corresponding configuration values.

### 5.2. Inference

**LCZFormer**

```bash
python main/inference.py \
    --model lczformer \
    --datapath /your/data/path/ \
    --checkpoint checkpoints/lczformer.pt \
    --save-predictions outputs/lczformer_pred.parquet \
    --save-metrics outputs/lczformer_metrics.json
```

**UCformer**

```bash
python main/inference.py \
    --model ucformer \
    --datapath /your/data/path/ \
    --checkpoint checkpoints/ucformer.pt \
    --save-predictions outputs/ucformer_pred.parquet
```

**Neural Network Baselines**

```bash
python main/inference.py \
    --model mlp \
    --datapath /your/data/path/ \
    --checkpoint checkpoints/mlp.pt \
    --save-predictions outputs/mlp_pred.parquet
```

Replace `mlp` and the corresponding checkpoint with `ucformer`, `transformer`, `lstnet`, or `informer` to run inference with other neural network baselines.

**LightGBM**

```bash
python main/inference.py \
    --model lightgbm \
    --datapath /your/data/path/ \
    --model-dir checkpoints/lightgbm \
    --save-predictions outputs/lightgbm_pred.parquet
```

### 5.3. Evaluation

The evaluation pipeline computes city- and LCZ-level performance metrics, including:

- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Error Skill Score (MESS)

```bash
python main/evaluate.py \
    --predictions outputs/lczformer_pred.parquet \
    --dataset-root /your/data/path/ \
    --output-csv outputs/lczformer_eval.csv \
    --output-json outputs/lczformer_eval.json \
    --has-timestamps
```

Use `--has-timestamps` for LCZFormer, Informer, and LightGBM prediction files containing explicit timestamps.

The evaluation results are exported in CSV and JSON formats for subsequent analysis.

### 5.4. Future Climate Emulation

LCZFormer supports urban climate emulation under future atmospheric forcing for 2070–2074.

Ensure that `future_2070to2074_test.parquet` is available in the `parquet/` directory of each city.

```bash
python main/inference.py \
    --model lczformer \
    --datapath /your/data/path/ \
    --checkpoint checkpoints/lczformer.pt \
    --test-split future_2070to2074_test \
    --save-predictions outputs/lczformer_future_pred.parquet
```

This experiment applies the trained emulator to future climate conditions without additional training.

## 6. Reproducibility

The repository provides the core model implementation, baseline models, dataset construction scripts, training and inference pipelines, and evaluation utilities.

To reproduce the experiments, users should follow the temporal data splits, model configurations, preprocessing procedures, and evaluation protocols described in the paper.

The example configuration is intended to demonstrate model usage and may differ from the exact hyperparameter settings used in the reported experiments.

Processed datasets and pretrained checkpoints will be released through the external download link provided in Section 3.

## 7. Acknowledgements

This work was supported by the Natural Environment Research Council (NERC) [grant number UKRI1294].

This research was also supported by the NVIDIA Academic Grant Program, with computational resources provided by two NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPUs.

We thank the authors of UCformer for making their work available and providing a valuable baseline for urban climate emulation.

## 8. License

This repository is released under the [MIT License](LICENSE), except for `baseline/Informer/`, which is derived from the [Informer reference implementation](https://github.com/zhouhaoyi/Informer2020) and remains subject to the Apache License 2.0.

See `baseline/Informer/LICENSE` and `baseline/Informer/NOTICE` for details.

Third-party datasets and dependencies remain subject to their respective licenses and terms of use.

## 9. Citation

If you find LCZFormer useful in your research, please cite our paper:

```bibtex
@inproceedings{zhang2027lczformer,
    title     = {LCZFormer: Learning Factorized Urban Surface--Climate
                 Representations for Cross-City Urban Climate Emulation},
    author    = {Yu Zhang and Jiyang Xia and Yuan Sun and Bo Liu
                 and Xihan Yao and Fei Jiang and Junjie Yu
                 and Mingfei Sun and Zhonghua Zheng},
    booktitle = {Proceedings of the 33rd ACM SIGKDD Conference
                 on Knowledge Discovery and Data Mining},
    year      = {2027},
    doi       = {10.1145/3862868.3871644}
}
```

## 10. Contact

For questions, suggestions, or issues regarding the implementation, please open an issue in this repository or contact the corresponding author.