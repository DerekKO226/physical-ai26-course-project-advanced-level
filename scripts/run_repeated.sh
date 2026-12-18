#!/usr/bin/env bash
# Separate supervised pilot on repeated colors. No changes to test-time actions.
set -eo pipefail
base=$(realpath "${1:?Aligned360 checkpoint}")
export VISION_STATS_ROOT=$(realpath "${2:?360 dataset root}")
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
repo=local/repeated24
(
  exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
  flock -w 900 9
  apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$apps" ]]; then
    [[ "$apps" = "${GPU0_RESIDENT_PID:-}" && $(ps -o user= -p "$apps"|xargs) = root ]] || exit 75
  fi
  test ! -e PAUSE
  (
    source scripts/sim_env.sh
    export PYTHONPATH="$PYTHONPATH:$COURSE_ROOT/packages/simulator/src"
    timeout --signal=INT --kill-after=6m 50m python scripts/datagen/generate.py --shared_box_training --repo_id "$repo" \
      --seed 137 --round 3 --num_envs 4 --device cuda:0 --enable_cameras --headless
  )
  source scripts/gen_env.sh
  python - "$HF_LEROBOT_HOME/$repo" <<'PY'
from pathlib import Path
from color_matching.planner import SharedBoxPlanner, read_recorded_episodes
import sys
rows = read_recorded_episodes(Path(sys.argv[1]))
assert len(rows) == 24 and not SharedBoxPlanner(137, rows).remaining
print("Verified 24 shared-box demos")
PY
  timeout 45m python scripts/tune_repeated.py --dataset.repo_id="$repo" --dataset.root="$HF_LEROBOT_HOME/$repo" \
    --policy.path="$base" --policy.device=cuda --policy.push_to_hub=false \
    --batch_size=16 --steps=3000 --policy.optimizer_lr=0.00003 --policy.scheduler_decay_steps=3000 \
    --policy.scheduler_warmup_steps=150 --save_freq=3000 --num_workers=2 \
    --output_dir=outputs/train/repeated --job_name=smolvla_repeated --wandb.enable=false
)
CACHE_ACTIONS=1 STRIDE=0 EVAL_STAGE=repeated bash scripts/run_matching.sh outputs/train/repeated/checkpoints/003000/pretrained_model outputs/repeated_eval
