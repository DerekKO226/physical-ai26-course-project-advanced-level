#!/usr/bin/env bash
# Run from the full-factorial worktree after the visual control.
set -eo pipefail
base=$(realpath "${1:?Aligned pretrained_model}")
export VISION_STATS_ROOT=$(realpath "${2:?120-demo dataset root}")
test -s "$VISION_STATS_ROOT/meta/stats.json"
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
(
  source scripts/gen_env.sh
  repo=local/toy-blocks-balanced360
  exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
  flock -w 900 9
  apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$apps" ]]; then
    [[ "$apps" = "${GPU0_RESIDENT_PID:-}" && $(ps -o user= -p "$apps"|xargs) = root ]] || exit 75
  fi
  test ! -f PAUSE
  timeout 3h python scripts/tune_turns.py --dataset.repo_id="$repo" --dataset.root="$HF_LEROBOT_HOME/$repo" \
    --policy.path="$base" --policy.device=cuda --policy.push_to_hub=false \
    --batch_size=16 --steps=12000 --policy.optimizer_lr=0.00001 --policy.scheduler_decay_steps=12000 \
    --policy.scheduler_warmup_steps=600 --save_freq=12000 --num_workers=2 \
    --output_dir=outputs/train/turns --job_name=smolvla_turns --wandb.enable=false
  python - "$base" outputs/train/turns/checkpoints/012000/pretrained_model <<'PY'
from safetensors import safe_open
from pathlib import Path
import sys, torch
a,b=[safe_open(str(Path(p)/"model.safetensors"),framework="pt",device="cpu") for p in sys.argv[1:]]
assert set(a.keys()) == set(b.keys())
changed=[k for k in a.keys() if not torch.equal(a.get_tensor(k),b.get_tensor(k))]
for part in (".connector.", ".vision_model.encoder.layers.11.", ".lm_expert."):
    assert any(part in k for k in changed), part
assert not any(".vlm.model.text_model." in k for k in changed)
print("Verified joint training", len(changed))
PY
)
EVAL_STAGE=screening CACHE_ACTIONS=1 STRIDE=0 bash scripts/run_matching.sh outputs/train/turns/checkpoints/012000/pretrained_model outputs/turns_eval
