#!/usr/bin/env bash
set -eo pipefail
base=$(realpath "${1:?aligned 30k pretrained_model path}")
(
  source scripts/gen_env.sh
  export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
  repo=${VISION_REPO:-taica-physical-ai-2026fw/toy-blocks-color-matching-01}
  exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
  flock -w 900 9
  apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$apps" ]]; then
    [[ "$apps" = "${GPU0_RESIDENT_PID:-}" && $(ps -o user= -p "$apps"|xargs) = root ]] || exit 75
  fi
  test ! -f PAUSE
  timeout 6h python scripts/tune_vision.py --dataset.repo_id="$repo" --dataset.root="$HF_LEROBOT_HOME/$repo" \
    --policy.path="$base" --policy.device=cuda --policy.push_to_hub=false \
    --batch_size=16 --steps=3000 --policy.optimizer_lr=0.00001 --policy.scheduler_decay_steps=3000 \
    --policy.scheduler_warmup_steps=150 --save_freq=3000 --num_workers=2 \
    --output_dir=outputs/train/vision --job_name=smolvla_vision --wandb.enable=false
)
ckpt=$PWD/outputs/train/vision/checkpoints/003000/pretrained_model
(
  source scripts/gen_env.sh
  python - "$base" "$ckpt" <<'PY'
from safetensors import safe_open
from pathlib import Path
import sys,torch
a,b=[safe_open(str(Path(p)/"model.safetensors"),framework="pt",device="cpu") for p in sys.argv[1:]]
assert set(a.keys())==set(b.keys())
changed=[k for k in a.keys() if not torch.equal(a.get_tensor(k),b.get_tensor(k))]
assert any(".connector." in k for k in changed) and any(".vision_model.encoder.layers.11." in k for k in changed)
assert all(any(part in k for part in (".connector.",".vision_model.encoder.layers.11.",".vision_model.post_layernorm.")) for k in changed)
print("Verified updated weights",changed)
PY
)
EVAL_STAGE=screening CACHE_ACTIONS=1 STRIDE=0 bash scripts/run_matching.sh "$ckpt" outputs/vision_eval
