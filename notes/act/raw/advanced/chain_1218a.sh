#!/bin/bash
# 12-18 plan (exp log 12.29 / 12.30), part 1 on the Windows simulator:
#  1. v3 with --hold_start_steps 20 (no policy input from the previous episode's frames), seed 7, 12 episodes each of same2 / unmatched1
#  2. (a) act_cm_match_v2 on a second set of scenes: seed 123, 50 episodes each of seen / novel / same2 / same1
#  3. act_cm_match_v2 on unmatched1 / unmatched3, seed 42, 50 episodes each (the group asked for them; v2 has no "leave it" answer)
# Ends with "chain_1218a finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
/c/pai/adv/pull.sh
a=$(git -C $W rev-parse HEAD); b=$(git rev-parse act)
[ "$a" = "$b" ] || { say "the Windows clone is at $a, not at act $b, stop"; exit 1; }
say "Windows clone at act ${b:0:7}"
sim() {  # name args
  grep -qa "Final success rate" /c/pai/adv/$1.log 2>/dev/null && { say "skip $1 (finished)"; return; }
  say "start $1"
  /c/pai/adv/sim.sh $1 "$2"
  say "end $1"
  grep -a "matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head -5
  sleep 10
}
EV='scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0'
P3=outputs/train/act_cm_match_v3_te/pretrained_model
M3="--policy_checkpoint_path=$P3 --matcher_target=$P3 --matcher_soft"
for t in same2 unmatched1; do
  sim cm_match3h_${t}_s7 "$EV --seed 7 --eval_rounds=12 --task=eval/toy_blocks_color_matching_${t}_eval.py $M3 --hold_start_steps 20 --video_dir=outputs/video/cm_match3h_${t}_s7 --video_every 4"
done
P2=outputs/train/act_cm_match_v2_te/pretrained_model
M2="--policy_checkpoint_path=$P2 --matcher_target=$P2 --matcher_soft"
for t in seen novel same2 same1; do
  sim cm_match2_${t}_s123 "$EV --seed 123 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py $M2 --video_dir=outputs/video/cm_match2_${t}_s123 --video_every 10"
done
for t in unmatched1 unmatched3; do
  sim cm_match2_${t}_s42 "$EV --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py $M2 --video_dir=outputs/video/cm_match2_${t}_s42 --video_every 10"
done
say "chain_1218a finished"
