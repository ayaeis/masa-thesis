# Protocol sensitivity experiment

This is separate from the compression study. It does not establish the original
MASA authors' checkpoint-selection protocol or prove the cause of a reproduction gap.

## Design

Defaults: WLASL100 and MSASL100; seeds 123, 456, 789; train-only (A) and
train+validation (B): 12 sequential training runs on one GPU.

Each run starts from the same supplied pretrained checkpoint. The existing dense
model, dataset adapters, confidence masks, collation, and epoch implementation
are reused. SGD: LR .01, momentum .9, weight decay 0; batch 64; 60 epochs;
MultiStepLR at epochs 20/40 with gamma .1; 32-frame index sampling; head LR
multiplier 1; classifier dropout None (does not disable internal dropout).
There is no early stopping or test-driven learning-rate adjustment.

A evaluates validation and test every epoch. B trains on both original training
and validation pools and evaluates only test every epoch. No test examples are
added to training. The original MSASL archive filtering is preserved. Additional
test evaluations save/restore Python, NumPy, and PyTorch/CUDA RNG state, so test
iteration does not consume the next training epoch's random stream. This does
not promise bitwise reproducibility across GPU stacks. Identical epoch counts
mean B has more optimizer steps because its training pool is larger.

For each dataset and seed the following five scores are exported:

1. A validation-best: test score of the earliest highest-validation-accuracy epoch.
2. A final: test score at epoch 60.
3. A test-best: highest test accuracy over all 60 epochs (exploratory oracle selection).
4. B final: test score at epoch 60.
5. B test-best: highest test accuracy over all 60 epochs (exploratory oracle selection).

All ties use the earliest epoch. Test-best scores are not valid replacements for
independently selected headline results. Even matching a published score cannot
establish the authors' protocol. Do not tune this experiment after inspecting test
results to chase a paper score.

## University launch

Use the same GPU Python environment as the original baseline study.

```bash
cd /shared/g00107537/jupyter/masa-thesis
git pull --ff-only
PY=/shared/g00107537/jupyter/environments/masa/bin/python
OUT=/shared/g00107537/jupyter/results/protocol_gap_12_v1
mkdir -p /shared/g00107537/jupyter/logs

# Plan only; no training and no output-directory creation.
"$PY" experiments/run_protocol_gap.py --output "$OUT"

nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH="$PWD" "$PY" -u experiments/run_protocol_gap.py \
  --output "$OUT" --execute \
  >> /shared/g00107537/jupyter/logs/protocol_gap_12_v1.log 2>&1 < /dev/null &
echo "Runner PID: $!"
```

Dataset roots default to the existing study runner's roots. Override with
`--wlasl-root`, `--msasl-root`, or `--pretrained` if your actual files differ.
Run `--help` for all options. A separate `--epochs 1 --seeds 123` launch with a
NEW output directory is useful for a university smoke test; do not mix it with
the 60-epoch results. Defaults use 4 DataLoader workers.

Monitor launcher progress:

```bash
tail -F /shared/g00107537/jupyter/logs/protocol_gap_12_v1.log
```

Monitor the first training:

```bash
tail -F /shared/g00107537/jupyter/results/protocol_gap_12_v1/wlasl100/seed-123/train/run.log
```

## Outputs and resuming

- `experiment.json`: run list, exact recipe, source/metadata/checkpoint hashes.
- `<dataset>/seed-<seed>/<condition>/run.log`: epoch results and errors.
- `weight_audit.json`: all loaded/unused/missing keys and shape mismatches.
  Training stops if encoder keys other than the classifier cannot be loaded.
- `effective_splits.json` and `split_counts.json`: exact effective membership/counts.
- `environment.json`: PyTorch/NumPy/Python/GPU/CUDA/cuDNN information.
- `metrics.json`: every epoch's train, validation (A only), and test scores.
- `last.pth.tar`: atomic complete model/optimizer/scheduler/history/RNG restart state.
- `summary.json`: selected epoch identities and test scores.
- Root `results.csv`: 30 rows after all runs, accuracy in both fractions and percent.
- Root `aggregate.json`: 10 groups, each with three seeds and sample standard deviation.
- Root `paired_differences.json`: four comparisons per dataset/seed, in percentage points.

Only the latest checkpoint is retained per run, not 60 epoch checkpoints or
separate validation-best/test-best weights. Selected scores are the evaluations
recorded at those exact epochs. Budget disk space for 12 model+optimizer restart
checkpoints; the required amount depends on the full model state size.

If interrupted, rerun the SAME launch command, output directory, and settings.
Completed runs skip; interrupted runs resume from their last committed epoch.
Uncommitted epochs repeat. Source, checkpoint, and split-metadata changes reject
resume. GPU/software environment changes reject an individual interrupted run.
Keep prepared poses and images unchanged too; their full contents are not hashed.
Do not edit/update code during the experiment. A failure stops the launcher;
inspect the current run log and resolve it before restarting. Do not run two
launchers on the same output directory. `nohup` cannot survive allocation expiry,
so relaunch inside a new GPU allocation when needed.

Existing compression outputs are not modified. Nonempty unrelated output
directories are rejected. Test records are never used by the optimizer, but
repeated test-selected reporting remains explicitly exploratory.
