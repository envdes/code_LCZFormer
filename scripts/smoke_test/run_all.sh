#!/bin/bash
# Usage: bash scripts/smoke_test/run_all.sh <repo> <data> <out>   (set PYTHON to pick the interpreter)
# Smoke-test every model: train -> inference -> evaluate on the synthetic dataset.
REPO="$1"; DATA="$2"; OUT="$3"
PY="${PYTHON:-python}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2
mkdir -p "$OUT"
cd "$REPO" || exit 1
COMMON="--datapath $DATA --epochs 2 --seq-len 8 --batch-size 32 --num-workers 0 --device cpu --max-sequences-per-city 120"
status=0
step() { name="$1"; shift; if "$@" > "$OUT/$name.log" 2>&1; then echo "PASS $name"; else echo "FAIL $name (see $OUT/$name.log)"; tail -5 "$OUT/$name.log"; status=1; fi; }

step lczformer_train $PY main/train.py --model lczformer --config config/lczformer_example.json $COMMON \
  --d-model 32 --heads 4 --num-time-layers 1 --num-lcz-layers 1 --ffn-hidden 64 --save-path "$OUT/lczformer.pt"
step lczformer_v2_train $PY main/train.py --model lczformer $COMMON --d-model 32 --heads 4 --num-time-layers 1 \
  --ffn-hidden 64 --physics-decoder v2 --target-mode persistence_residual --city-temporal-moe --city-lcz-bias \
  --save-path "$OUT/lczformer_v2.pt"
step lczformer_clim_train $PY main/train.py --model lczformer $COMMON --d-model 32 --heads 4 --num-time-layers 1 \
  --ffn-hidden 64 --model-variant concat_v1 --target-mode forcing_residual_clim --forcing-feature-set condition \
  --surface-feature-set core --surface-ablation urban_mean --save-path "$OUT/lczformer_clim.pt"
step transformer_train $PY main/train.py --model transformer $COMMON --model-dim 32 --num-encoder-layers 1 --save-path "$OUT/transformer.pt"
step mlp_train $PY main/train.py --model mlp $COMMON --save-path "$OUT/mlp.pt"
step lstnet_train $PY main/train.py --model lstnet $COMMON --hid-cnn 16 --hid-rnn 16 --save-path "$OUT/lstnet.pt"
step informer_train $PY main/train.py --model informer $COMMON --d-model 32 --n-heads 4 --d-ff 64 --variant lcz_query --save-path "$OUT/informer.pt"
step lightgbm_train $PY main/train.py --model lightgbm --datapath "$DATA" --model-dir "$OUT/lightgbm"

INF="--datapath $DATA --num-workers 0 --device cpu"
step lczformer_infer $PY main/inference.py --model lczformer $INF --checkpoint "$OUT/lczformer.pt" \
  --save-predictions "$OUT/lczformer_pred.parquet" --save-metrics "$OUT/lczformer_metrics.json"
step lczformer_future_infer $PY main/inference.py --model lczformer $INF --checkpoint "$OUT/lczformer.pt" \
  --test-split future_2070to2074_test --save-predictions "$OUT/lczformer_future_pred.parquet"
step lczformer_v2_infer $PY main/inference.py --model lczformer $INF --checkpoint "$OUT/lczformer_v2.pt" \
  --save-predictions "$OUT/lczformer_v2_pred.parquet"
step lczformer_clim_infer $PY main/inference.py --model lczformer $INF --checkpoint "$OUT/lczformer_clim.pt" \
  --save-predictions "$OUT/lczformer_clim_pred.parquet"
for m in transformer mlp lstnet; do
  step ${m}_infer $PY main/inference.py --model $m $INF --checkpoint "$OUT/$m.pt" --save-predictions "$OUT/${m}_pred.parquet"
done
step informer_infer $PY main/inference.py --model informer $INF --checkpoint "$OUT/informer.pt" --save-predictions "$OUT/informer_pred.parquet"
step lightgbm_infer $PY main/inference.py --model lightgbm --datapath "$DATA" --model-dir "$OUT/lightgbm" --save-predictions "$OUT/lightgbm_pred.parquet"

step lczformer_eval $PY main/evaluate.py --predictions "$OUT/lczformer_pred.parquet" --dataset-root "$DATA" \
  --output-csv "$OUT/lczformer_eval.csv" --output-json "$OUT/lczformer_eval.json" --has-timestamps
step transformer_eval $PY main/evaluate.py --predictions "$OUT/transformer_pred.parquet" --dataset-root "$DATA" \
  --output-csv "$OUT/transformer_eval.csv" --output-json "$OUT/transformer_eval.json"
step lightgbm_eval $PY main/evaluate.py --predictions "$OUT/lightgbm_pred.parquet" --dataset-root "$DATA" \
  --output-csv "$OUT/lightgbm_eval.csv" --output-json "$OUT/lightgbm_eval.json" --has-timestamps
step prebuild_cache $PY main/prebuild_lcz_sequence_cache.py --datapath "$DATA" --cache-dir "$OUT/cache" --seq-len 8
exit $status
