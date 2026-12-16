#!/usr/bin/env bash
# Run the evaluation tests for one checkpoint and one block shape set with the course's rollout.py.
#
#     source scripts/sim_env.sh
#     scripts/run_eval.sh --policy_type lerobot-act --checkpoint <dir> [--shapes mixed|all_bridge] \
#         [--settings "in_distribution ood_color"] [--num_envs 10] [--dry_run] [-- <more rollout.py args>]
#
# The weights of either dataset (toy-blocks-color-matching-01 or its all-bridge ablation) run the same way; only
# --checkpoint and --shapes change. Each test runs
#     python $COURSE_ROOT/scripts/rollout.py --task eval/color_matching_[all_bridge_]<setting>_eval.py ...
# with the values the spec check requires (seed 42, 50 episodes, the default 60 s). A failed test does not stop the
# others. Console output goes to outputs/eval_runs/<checkpoint name>_<shapes>_<setting>.log, and a summary with the
# outcome log of each test to outputs/eval_runs/<checkpoint name>_<shapes>_summary.txt; pass those outcome logs to
# scripts/eval_report.py.

set -uo pipefail

SETTINGS=(in_distribution ood_color same_color_2 same_color_1 unmatched_1 unmatched_3)  # = evaluation.SETTINGS

usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit "${1:-0}"; }
die() { echo "run_eval.sh: $*" >&2; exit 2; }

policy_type="" checkpoint="" shapes="mixed" settings="${SETTINGS[*]}" num_envs=10 dry_run=0 extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --policy_type) policy_type="${2:?}"; shift 2 ;;
        --checkpoint) checkpoint="${2:?}"; shift 2 ;;
        --shapes) shapes="${2:?}"; shift 2 ;;
        --settings) settings="${2:?}"; shift 2 ;;
        --num_envs) num_envs="${2:?}"; shift 2 ;;
        --dry_run) dry_run=1; shift ;;
        -h|--help) usage 0 ;;
        --) shift; extra=("$@"); break ;;
        *) die "unknown option '$1' (rollout.py options go after --)" ;;
    esac
done

[ -n "$policy_type" ] || die "--policy_type is required, e.g. lerobot-act or lerobot-smolvla"
[ -n "$checkpoint" ] || die "--checkpoint is required"
case "$shapes" in
    mixed) prefix="" ;;
    all_bridge) prefix="all_bridge_" ;;
    *) die "--shapes must be mixed or all_bridge, got '$shapes'" ;;
esac
[ -n "${COURSE_ROOT:-}" ] || die "COURSE_ROOT is not set: run 'source scripts/sim_env.sh' first"
rollout="$COURSE_ROOT/scripts/rollout.py"
[ -f "$rollout" ] || die "no $rollout"
if [ -d "$checkpoint" ]; then
    checkpoint="$(cd "$checkpoint" && pwd -P)"  # absolute, no symlinks: the report groups the logs by this path
elif [ "$dry_run" = 0 ]; then
    die "no checkpoint directory $checkpoint"
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
read -r -a chosen <<< "$settings"
for setting in "${chosen[@]}"; do
    [[ " ${SETTINGS[*]} " == *" $setting "* ]] || die "unknown setting '$setting' (one of: ${SETTINGS[*]})"
done

name="$(basename "${checkpoint%/}")"
[ "$name" = pretrained_model ] && name="$(basename "$(dirname "${checkpoint%/}")")"
runs="outputs/eval_runs"
summary="$runs/${name}_${shapes}_summary.txt"
[ "$dry_run" = 1 ] || { mkdir -p "$runs"; : > "$summary"; }

for setting in "${chosen[@]}"; do
    cmd=(python "$rollout" --task "eval/color_matching_${prefix}${setting}_eval.py"
         --policy_type "$policy_type" --policy_checkpoint_path "$checkpoint"
         --device cuda --enable_cameras --headless --seed 42 --eval_rounds 50 --num_envs "$num_envs" "${extra[@]}")
    if [ "$dry_run" = 1 ]; then
        printf '%q ' "${cmd[@]}"; echo
        continue
    fi
    log="$runs/${name}_${shapes}_${setting}.log"
    echo "[run_eval] $setting ($shapes): $log"
    start=$SECONDS
    "${cmd[@]}" > "$log" 2>&1
    status=$?
    outcome="$(sed -n 's/^\[eval\] per-episode outcome log: //p' "$log" | tail -1)"
    rate="$(sed -n 's/^\[Evaluation\] Final success rate: //p' "$log" | tail -1)"
    line="$name $shapes $setting exit=$status $((SECONDS - start))s ${outcome:-(no outcome log)} ${rate:-(no success rate)}"
    echo "$line" | tee -a "$summary"
done

if [ "$dry_run" = 0 ]; then
    echo "[run_eval] summary: $summary"
    echo "[run_eval] report: python scripts/eval_report.py $(awk '$6 ~ /^outputs\// {printf "%s ", $6}' "$summary")"
fi
