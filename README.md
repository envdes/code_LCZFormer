# **(KDD'2027) LCZFormer: Learning Factorized Urban Surface–Climate Representations for Cross-City Urban Climate Emulation**

### Authors: Yu Zhang, Jiyang Xia, Yuan Sun, Bo Liu, Xihan Yao, Fei Jiang, Junjie Yu, Mingfei Sun, **Zhonghua Zheng**\*

\* Corresponding author

**Paper DOI:** https://doi.org/10.1145/3862868.3871644

![](./image/motivation.png)

## Introduction

LCZFormer predicts hourly 2-m air temperature, specific humidity, and dew-point temperature for each Local Climate Zone (LCZ 1–10) of a city, from shared atmospheric forcing and LCZ surface descriptors. The objectives of this project are:

- Learn **factorized** representations of urban surface and atmospheric forcing that transfer **across cities**.
- Model the interaction between LCZs with LCZ query embeddings, temporal cross-attention over a shared atmospheric encoder, and masked inter-LCZ self-attention.
- Emulate urban climate under **future** conditions (2070–2074) with a forcing-residual output formulation.

![](./image/pipeline.png)

## Description

```python
├── baseline    # baseline models: LightGBM, MLP_CSB, Transformer, LSTNet, Informer
├── config      # example model configuration
├── image       # figures
├── main        # unified training, inference, evaluation, and data processing scripts
├── scripts     # smoke test on synthetic data
├── src         # LCZFormer code (model, data loader, training pipeline, metrics)
├── utils       # tools
├── LICENSE
├── README.md
└── requirements.txt
```

| Location | Purpose |
| --- | --- |
| `src/UCformer.py` | `LCZTransformerModel`, including the LCZ-query variants and condition adapter |
| `src/UCformer_blocks.py` | Attention blocks and prediction heads |
| `src/dataloader_lcz.py` | Multi-city LCZ data loading, masks, feature sets, normalization |
| `src/lcz_pipeline.py` | Residual targets, losses, and training/evaluation utilities |
| `src/eval_utils.py` | Timestamp alignment, prediction aggregation, metrics |
| `main/train.py` | Unified training entry point for all models |
| `main/inference.py` | Unified inference and prediction export |
| `main/evaluate.py` | City-by-LCZ RMSE, MAE and MESS from prediction files |
| `main/build_lczformer_1h_parquet_from_h0.py` | Builds the LCZ parquet dataset from CLMU outputs |
| `main/prebuild_lcz_sequence_cache.py` | Optional sequence caching |

### Checkpoints:

Pretrained checkpoints are not included in this repository. Train a model with the commands below and save it with `--save-path`.

### Datasets:

The processed six-city CLMU/LCZ dataset is not included in this repository. `--datapath` must point to a processed dataset with `metadata.json`, per-city metadata, and per-city parquet splits:

```
<datapath>/<city>/parquet/train.parquet                        # 2020–2044
<datapath>/<city>/parquet/val.parquet                          # 2045–2049
<datapath>/<city>/parquet/test.parquet                         # 2050–2054
<datapath>/<city>/parquet/future_2070to2074_test.parquet       # 2070–2074 (optional)
```

`main/build_lczformer_1h_parquet_from_h0.py` builds these files from CLMU simulation outputs, surface data, and atmospheric forcing, which must be supplied separately.

## Environment Setup

We recommend installing in a virtual environment from PyPI or Conda (Python 3.10 or newer). Install a PyTorch build for your hardware first, then run:

```python
# conda
conda create -n yourenv python==3.10.13
conda activate yourenv
pip install -r requirements.txt
```

## Running experiments

All commands are run from the repository root. Available models: `lczformer`, `transformer`, `mlp`, `lstnet`, `informer`, `lightgbm`. Model-specific options are listed with `--help` (e.g. `python main/train.py --model informer --help`).

### **Training:**

> **LCZFormer**

```python
python main/train.py --model lczformer --config config/lczformer_example.json \
  --datapath /your/data/path/ --save-path checkpoints/lczformer.pt
```

> **MLP_CSB / Transformer / LSTNet_modified / Informer_modified**

```python
python main/train.py --model mlp         --datapath /your/data/path/ --save-path checkpoints/mlp.pt
python main/train.py --model transformer --datapath /your/data/path/ --save-path checkpoints/transformer.pt
python main/train.py --model lstnet      --datapath /your/data/path/ --save-path checkpoints/lstnet.pt
python main/train.py --model informer    --datapath /your/data/path/ --save-path checkpoints/informer.pt
```

> **LightGBM**

```python
python main/train.py --model lightgbm --datapath /your/data/path/ --model-dir checkpoints/lightgbm
```

Note: `config/lczformer_example.json` is an illustrative configuration; command-line arguments override the values in the config file.

### **Inference:**

> **LCZFormer**

```python
python main/inference.py --model lczformer --datapath /your/data/path/ \
  --checkpoint checkpoints/lczformer.pt \
  --save-predictions outputs/lczformer_pred.parquet --save-metrics outputs/lczformer_metrics.json
```

> **Baselines** (replace `mlp` with `transformer`, `lstnet` or `informer`)

```python
python main/inference.py --model mlp --datapath /your/data/path/ \
  --checkpoint checkpoints/mlp.pt --save-predictions outputs/mlp_pred.parquet
```

> **LightGBM**

```python
python main/inference.py --model lightgbm --datapath /your/data/path/ \
  --model-dir checkpoints/lightgbm --save-predictions outputs/lightgbm_pred.parquet
```

### **Evaluation (RMSE / MAE / MESS by city and LCZ):**

```python
python main/evaluate.py --predictions outputs/lczformer_pred.parquet --dataset-root /your/data/path/ \
  --output-csv outputs/lczformer_eval.csv --output-json outputs/lczformer_eval.json --has-timestamps
```

Pass `--has-timestamps` for LCZFormer, Informer and LightGBM predictions.

### Generalize to urban future climate (2070-2074 datasets)

Note: place `future_2070to2074_test.parquet` in each city's `parquet/` folder under `/your/data/path/`.

> **LCZFormer**

```python
python main/inference.py --model lczformer --datapath /your/data/path/ \
  --checkpoint checkpoints/lczformer.pt --test-split future_2070to2074_test \
  --save-predictions outputs/lczformer_future_pred.parquet
```

### Smoke test (no real data needed)

Every model (training, inference, evaluation) can be run end to end on synthetic data with the same schema:

```python
python scripts/smoke_test/make_synth_data.py /tmp/synth
bash scripts/smoke_test/run_all.sh "$PWD" /tmp/synth /tmp/smoke_out
```

## License

This repository is released under the [MIT License](LICENSE), except for `baseline/Informer/`, which is derived from the [Informer reference implementation](https://github.com/zhouhaoyi/Informer2020) and remains under the Apache License 2.0 (see `baseline/Informer/LICENSE` and `baseline/Informer/NOTICE`).

## Citation

```latex
@inproceedings{zhang2027lczformer,
    title={LCZFormer: Learning Factorized Urban Surface--Climate Representations for Cross-City Urban Climate Emulation},
    author={Yu Zhang and Jiyang Xia and Yuan Sun and Bo Liu and Xihan Yao and Fei Jiang and Junjie Yu and Mingfei Sun and Zhonghua Zheng},
    booktitle={Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
    year={2027},
    doi={10.1145/3862868.3871644}
}
```
