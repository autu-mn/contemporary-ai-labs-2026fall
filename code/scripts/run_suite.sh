#!/usr/bin/env bash
# 完整复现流水线（在仓库根目录执行）：bash code/scripts/run_suite.sh [stage...]
# 不带参数时依次执行全部阶段。GPU 列表可用环境变量覆盖，例如 GPUS=0,1,2,3。
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
GPUS=${GPUS:-0,1,2,3,4,5,7}
EVAL_GPUS=${EVAL_GPUS:-5,7}
Q="$PY code/scripts/run_queue.py"
stages=${*:-"prepare check baselines tuning ln vocab final ablation decode test analyze"}

for st in $stages; do
  echo "=== stage: $st ==="
  case $st in
    prepare)   for v in 4000 8000 16000; do $PY code/scripts/prepare_data.py --vocab-size $v; done ;;
    check)     $PY code/scripts/check_bertscore.py; $PY -m pytest code/tests -q; $PY code/scripts/count_params.py ;;
    baselines) $Q code/jobs/stage1_baselines.txt --gpus $GPUS --per-gpu 1 ;;            # 计时类实验：每卡 1 个任务
    tuning)    $Q code/jobs/stage2_tuning.txt --gpus $GPUS --per-gpu 3
               $Q code/jobs/stage4_tuning_round2.txt --gpus $GPUS --per-gpu 3 ;;
    ln)        $Q code/jobs/stage3_ln_warmup.txt --gpus $GPUS --per-gpu 1 ;;
    vocab)     $Q code/jobs/stage3b_vocab.txt --gpus $GPUS --per-gpu 1 ;;
    final)     $Q code/jobs/stage5_final.txt --gpus $GPUS --per-gpu 1 ;;
    ablation)  $Q code/jobs/stage6_ablation.txt --gpus $GPUS --per-gpu 2 ;;
    decode)    $PY code/scripts/decode_jobs.py grid > code/jobs/stage7_valid_grid.txt
               $Q code/jobs/stage7_valid_grid.txt --gpus $EVAL_GPUS --per-gpu 1 ;;
    test)      $PY code/scripts/decode_jobs.py test > code/jobs/stage8_test.txt          # 测试集只在这里使用一次
               $Q code/jobs/stage8_test.txt --gpus $EVAL_GPUS --per-gpu 1 ;;
    analyze)   $PY code/scripts/analyze.py ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
