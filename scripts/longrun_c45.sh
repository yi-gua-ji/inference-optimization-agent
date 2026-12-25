#!/bin/bash
# Long-run chain: C4-05-B injections -> C4-05-C degradation campaigns ->
# H2 granularity experiment -> CPU function profiling. Fully autonomous,
# resumable logs, CPU measurements pinned to core 8.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1

# ---------- C4-05-B: correctness negative controls ----------
for mode in broken semantic; do
  python -m microbench.inject_candidate --source /tmp/micro-src \
    --target /tmp/micro-src-b-$mode --mode $mode >> c4-05b.log 2>&1
  taskset -c 8 python -m microbench.benchmark_scheduler \
    --worktree /tmp/micro-src-b-$mode \
    --golden experiments/microbenchmark/golden --gc-policy off_timed \
    --scenarios S4 --samples 30 --warmup 10 --batch-id b-$mode \
    --output acceptance-runs/c4-05b/$mode >> c4-05b.log 2>&1
  echo "B mode=$mode exit=$? $(date -Is)" >> c4-05b.log
done
# B5: pristine-copy with a DIFFERENT source hash (documents the identity
# gap - golden and fingerprint pass, the worktree sha is the only tell)
python -m microbench.inject_candidate --source /tmp/micro-src \
  --target /tmp/micro-src-b5 --mode pristine-copy >> c4-05b.log 2>&1
taskset -c 8 python -m microbench.benchmark_scheduler \
  --worktree /tmp/micro-src-b5 \
  --golden experiments/microbenchmark/golden --gc-policy off_timed \
  --scenarios S4 --samples 30 --warmup 10 --batch-id b5 \
  --output acceptance-runs/c4-05b/b5 >> c4-05b.log 2>&1
echo "B b5 exit=$? $(date -Is)" >> c4-05b.log
echo "B DONE" >> c4-05b.log

# ---------- C4-05-C: controlled degradation (1% / 5% / 15% on S4) ----------
for us in 7 37 111; do
  python -m microbench.inject_candidate --source /tmp/micro-src \
    --target /tmp/micro-src-c$us --mode degrade --degrade-us $us \
    >> c4-05c.log 2>&1
  for pair in 1 2 3; do
    if [ $((pair % 2)) -eq 1 ]; then order="a ap"; else order="ap a"; fi
    for variant in $order; do
      taskset -c 8 python -m microbench.benchmark_scheduler \
        --worktree /tmp/micro-src-c$us \
        --golden experiments/microbenchmark/golden --gc-policy off_timed \
        --scenarios S1,S2,S3,S4,S5,S6 --samples 500 --warmup 50 \
        --batch-id pair0$pair-$variant \
        --output experiments/microbenchmark/campaigns/c4-05c-$us/batches/batch-pair0$pair-$variant \
        >> c4-05c.log 2>&1
      echo "C us=$us pair0$pair $variant exit=$? $(date -Is)" >> c4-05c.log
    done
  done
  python -m microbench.pair_deltas \
    --campaign experiments/microbenchmark/campaigns/c4-05c-$us --pairs 3 \
    >> c4-05c.log 2>&1
  echo "C us=$us deltas done $(date -Is)" >> c4-05c.log
done
echo "C DONE" >> c4-05c.log

# ---------- H2: request granularity at fixed token budget ----------
python -m microbench.freeze_golden --worktree /tmp/micro-src \
  --out experiments/microbenchmark/golden-h2 >> h2.log 2>&1
for s in H2-01 H2-02 H2-03 H2-04 H2-05; do
  for rep in a b; do
    taskset -c 8 python -m microbench.benchmark_scheduler \
      --worktree /tmp/micro-src \
      --golden experiments/microbenchmark/golden-h2 --gc-policy off_timed \
      --scenarios $s --samples 500 --warmup 50 --batch-id h2-$rep \
      --output experiments/microbenchmark/h2/$s-$rep >> h2.log 2>&1
    echo "H2 $s $rep exit=$? $(date -Is)" >> h2.log 2>&1
  done
done
echo "H2 DONE" >> h2.log

# ---------- CPU function profiling ----------
python -m microbench.profile_fixture --worktree /tmp/micro-src \
  --scenarios S4,H2-01,H2-05 --iterations 200 --out profile \
  >> profile.log 2>&1
echo "LONGRUN DONE $(date -Is)" >> profile.log
