#!/usr/bin/env bash
# Run from the advanced checkout with COURSE_ROOT set. Requires the adapted 9D/8D SmolVLA base.
set -eo pipefail
source scripts/gen_env.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
repo=taica-physical-ai-2026fw/toy-blocks-color-matching-01
ds=$HF_LEROBOT_HOME/$repo
mkdir -p outputs
python -m color_matching.matching_schedule >outputs/scenes42.json
python - "$ds" <<'PY'
import json, random, sys, itertools
from collections import Counter,defaultdict
from pathlib import Path
from color_matching.planner import read_recorded_episodes, CASES
root=Path(sys.argv[1])
rows=read_recorded_episodes(root)
assert len(rows)==120 and Counter(r.block_colors for r in rows)==Counter(CASES*2)
assert all(sorted(r.box_colors)==sorted(r.block_colors) for r in rows)
rng=random.Random(42)
groups=defaultdict(list)
for i,r in enumerate(rows):
    groups[r.block_colors].append(i)
val=sorted(rng.choice(groups[c]) for c in rng.sample(CASES,12))
train=[i for i in range(120) if i not in val]
assert set(rows[i].block_colors for i in train)==set(CASES)
Path('outputs/split.json').write_text(json.dumps(dict(train=train,validation=val)))
print('Validation episodes',val)
PY
episodes=$(python -c 'import json; print(json.load(open("outputs/split.json"))["train"])')
base=${BASE_MODEL:-$HOME/models/smolvla_base_toyblocks}
run=r1
if [[ ${FRONT_FEATURES:-0} == 1 ]]; then
  run=r2
  repo=local/front_r2
  if [[ ! -d "$HF_LEROBOT_HOME/$repo" ]]; then
    python scripts/prepare_front.py "$ds" "$HF_LEROBOT_HOME/$repo"
  fi
  ds=$HF_LEROBOT_HOME/$repo
  python - "$base" <<'PY'
from pathlib import Path
import json,sys,shutil
from color_matching.front import NAMES
src=Path(sys.argv[1]).resolve()
dst=Path("outputs/base_front")
dst.mkdir(exist_ok=True)
for f in src.iterdir():
    if f.suffix==".safetensors":
        if not (dst/f.name).exists():
            (dst/f.name).symlink_to(f)
    elif f.suffix==".json":
        data=json.loads(f.read_text())
        def adapt(d):
            if isinstance(d,list):
                for item in d: adapt(item)
            if isinstance(d,dict):
                if "observation.state" in d and isinstance(d["observation.state"],dict):
                    d["observation.state"]["shape"]=[9+len(NAMES)]
                for value in d.values(): adapt(value)
        adapt(data)
        (dst/f.name).write_text(json.dumps(data))
PY
  base=$PWD/outputs/base_front
fi
exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
flock -w 600 9
apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
  [[ "$apps" = "${GPU0_RESIDENT_PID:-}" && $(ps -o user= -p "$apps"|xargs) = root ]] || exit 75
fi
test ! -f PAUSE
timeout 6h lerobot-train --dataset.repo_id="$repo" --dataset.root="$ds" --dataset.episodes="$episodes" \
  --policy.path="$base" --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=32 --steps=15000 --policy.scheduler_decay_steps=15000 --save_freq=5000 \
  --num_workers=2 --output_dir=outputs/train/smolvla_$run --job_name=smolvla_matching_$run --wandb.enable=false
