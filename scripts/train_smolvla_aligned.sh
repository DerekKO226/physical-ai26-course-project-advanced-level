#!/usr/bin/env bash
# Three-shape control following docs/model_evaluation.md. No matching frontend.
set -eo pipefail
source scripts/gen_env.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
repo=taica-physical-ai-2026fw/toy-blocks-color-matching-01
workers=2
if [[ ${BALANCED360:-0} == 1 ]]; then
  repo=local/toy-blocks-balanced360
  workers=4
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
fi
root=$HF_LEROBOT_HOME/$repo
base=${BASE_MODEL:-$HOME/models/smolvla_base_toyblocks}
python - "$root" "$base" <<'PY'
from collections import Counter
from pathlib import Path
import json, sys
from color_matching.planner import read_recorded_episodes, CASES
root,base=map(Path,sys.argv[1:])
rows=read_recorded_episodes(root)
repeats=6 if root.name=="toy-blocks-balanced360" else 2
assert Counter(r.block_colors for r in rows)==Counter(CASES*repeats)
if repeats==6:
    assert len({(r.block_colors,r.box_colors) for r in rows})==360
assert all(sorted(r.block_colors)==sorted(r.box_colors) for r in rows)
cfg=json.loads((base/'config.json').read_text())
assert cfg['input_features']['observation.state']['shape']==[9]
assert cfg['n_action_steps']==cfg['chunk_size']==50
print(len(rows), 'demonstrations, 60 ordered cases,', repeats, 'per case')
PY
exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
flock -w 900 9
apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
  [[ "$apps" = "${GPU0_RESIDENT_PID:-}" && $(ps -o user= -p "$apps"|xargs) = root ]] || exit 75
fi
test ! -f PAUSE
timeout 10h lerobot-train --dataset.repo_id="$repo" --dataset.root="$root" \
  --policy.path="$base" --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=32 --steps=30000 --policy.optimizer_lr=0.0001 --policy.scheduler_decay_steps=30000 \
  --save_freq=10000 --num_workers="$workers" --output_dir=outputs/train/smolvla_aligned \
  --job_name=smolvla_aligned --wandb.enable=false
