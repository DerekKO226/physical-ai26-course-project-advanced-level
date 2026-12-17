#!/usr/bin/env bash
# Start with an empty dedicated dataset. Resume only the same round.
set -eo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
repo=local/toy-blocks-balanced360
(
  source scripts/sim_env.sh
  export PYTHONPATH="$PYTHONPATH:$COURSE_ROOT/packages/simulator/src"
  exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
  flock -w 900 9
  apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$apps" ]]; then
    [[ "$apps" = "${GPU0_RESIDENT_PID:-}" && $(ps -o user= -p "$apps"|xargs) = root ]] || exit 75
  fi
  test ! -f PAUSE
  available=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  envs=2
  if (( available >= 9437184 )); then envs=4; fi
  echo "$(date -Is) collecting with ${COLLECT_ENVS:-$envs} environments"
  python scripts/datagen/generate.py --seed 71 --num_envs="${COLLECT_ENVS:-$envs}" --enable_cameras --headless --device cuda:0 --round 3 --repo_id "$repo"
)
source scripts/gen_env.sh
python - "$HF_LEROBOT_HOME/$repo" <<'PY'
import itertools, json, sys
from pathlib import Path
from color_matching.planner import CASES, read_recorded_episodes
root = Path(sys.argv[1])
rows = read_recorded_episodes(root)
pairs = {(e.block_colors, e.box_colors) for e in rows}
assert len(rows) == len(pairs) == json.loads((root/"meta/info.json").read_text())["total_episodes"] == 360
assert pairs == {(case, order) for case in CASES for order in itertools.permutations(case)}
print("Verified all 360 block and box layouts")
PY
