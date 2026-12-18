#!/usr/bin/env bash
# One isolated GPU 0 session; preflight on ID before spending compute on the three other splits.
set -eo pipefail
source scripts/sim_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
export PYTHONPATH="$PYTHONPATH:$COURSE_ROOT/packages/simulator/src"
ckpt=$(realpath "${1:?checkpoint/pretrained_model directory}")
out=${2:?new output folder}
mkdir -p "$out"
extra=()
if [[ ${MASK_REJECTED_FINGERS:-0} == 1 ]]; then
  [[ -n ${REJECT_THRESHOLD:-} ]] || exit 2
  extra+=(--mask_rejected_fingers)
fi
if [[ -n ${REJECT_THRESHOLD:-} ]]; then
  [[ ${FRONT_FEATURES:-0} == 1 && -z ${MATCHER:-} ]] || exit 2
  extra+=(--reject_threshold "$REJECT_THRESHOLD")
fi
if [[ ${SPACE_RELEASES:-0} == 1 ]]; then
  [[ ${FRONT_FEATURES:-0} == 1 ]] || exit 2
  extra+=(--space_releases)
fi
if [[ ${FRONT_FEATURES:-0} == 1 ]]; then extra+=(--front_features); fi
if [[ -n ${MATCHER:-} ]]; then
  [[ ${FRONT_FEATURES:-0} == 1 && -f "$MATCHER" ]] || exit 2
  extra+=(--matcher "$MATCHER")
fi
test -f "$ckpt/model.safetensors"
exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
flock -w 900 9
case "${EVAL_STAGE:-all}" in
  screening) settings=(id) ;;
  repeated) settings=(one two) ;;
  generalization) settings=(ood two one) ;;
  diagnostics) settings=(unmatched_1 unmatched_3) ;;
  all) settings=(id ood two one unmatched_1 unmatched_3) ;;
  colors) settings=(id ood) ;;
  remaining) settings=(two one unmatched_1) ;;
  absence) settings=(unmatched_1) ;;
  no_boxes) settings=(unmatched_3) ;;
  matched) settings=(id ood two one) ;;
  *) echo "Invalid EVAL_STAGE" >&2; exit 2 ;;
esac
for setting in "${settings[@]}"; do
  test ! -f PAUSE
  apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$apps" ]]; then
    [[ "$apps" = "${GPU0_RESIDENT_PID:-}" && $(ps -o user= -p "$apps"|xargs) = root ]] || exit 75
  fi
  test ! -e "$out/$setting.jsonl"
  if [[ ${STRIDE:-10} == 0 && ${FRONT_FEATURES:-0} == 0 ]]; then
    case "$setting" in
      id) task=in_distribution ;;
      ood) task=ood_color ;;
      two) task=same_color_2 ;;
      one) task=same_color_1 ;;
      unmatched_1|unmatched_3) task="$setting" ;;
    esac
    test ! -e "$out/$setting.log"
    echo "$(date -Is) course rollout $task"
    runner="$COURSE_ROOT/scripts/rollout.py"
    if [[ ${CACHE_ACTIONS:-0} == 1 ]]; then runner=scripts/rollout_cached.py; fi
    timeout 12h python "$runner" \
      --task "eval/color_matching_${task}_eval.py" --policy_type lerobot-smolvla \
      --policy_checkpoint_path "$ckpt" --device cuda --enable_cameras --headless \
      --seed 42 --eval_rounds 50 --num_envs 10 >"$out/$setting.log" 2>&1
    if [[ ${CACHE_ACTIONS:-0} == 1 ]]; then grep -q 'Verified 49 queued steps' "$out/$setting.log"; fi
    python - "$out/$setting.log" "$setting" <<'PY'
import re, sys
from pathlib import Path
matches = re.findall(r"Final success rate: .*?\[(\d+)/50\]", Path(sys.argv[1]).read_text(errors="replace"))
if len(matches) != 1:
    raise RuntimeError("Expected exactly one complete 50-episode course result")
print(sys.argv[2], matches[0], "/50")
if sys.argv[2] == "id" and int(matches[0]) < 40:
    sys.exit(42)
PY
    continue
  fi
  echo "$(date -Is) start $setting"
  timeout 12h python scripts/evaluate_matching.py "${extra[@]}" --setting "$setting" --output "$out/$setting.jsonl" \
    --policy_type=lerobot-smolvla --policy_checkpoint_path="$ckpt" --device=cuda:0 --headless \
    --enable_cameras --num_envs="${MATCHING_ENVS:-1}" --eval_rounds=50 --seed=42 --stride="${STRIDE:-10}" >"$out/$setting.log" 2>&1
  python scripts/summarize_matching.py "$out" >"$out/report.json"
  python - "$out/report.json" "$setting" <<'PY'
import json,sys
metrics = json.load(open(sys.argv[1]))["results"][sys.argv[2]]
print(metrics)
if sys.argv[2] == "id" and not metrics["passed"]:
    sys.exit(42)
PY
done
