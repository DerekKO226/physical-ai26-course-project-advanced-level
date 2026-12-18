#!/bin/bash
# 12-18 19:00, user decision: no more v3 work; v2 on unmatched1 / unmatched3 (seed 42, 50 each) as real numbers for the group.
# Ends with "chain_1218g finished".
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
while pgrep -f "sim.sh cm_match2_same1_s123" >/dev/null; do sleep 20; done
say "cm_match2_same1_s123 ended: $(grep -a 'Final success' /c/pai/adv/cm_match2_same1_s123.log)"
sleep 15
sim() {  # name args
  grep -qa "Final success rate" /c/pai/adv/$1.log 2>/dev/null && { say "skip $1 (finished)"; return; }
  say "start $1"
  /c/pai/adv/sim.sh $1 "$2"
  say "end $1"
  grep -a "matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head -5
  sleep 10
}
EV='scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0'
P2=outputs/train/act_cm_match_v2_te/pretrained_model
M2="--policy_checkpoint_path=$P2 --matcher_target=$P2 --matcher_soft"
for t in unmatched1 unmatched3; do
  sim cm_match2_${t}_s42 "$EV --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py $M2 --video_dir=outputs/video/cm_match2_${t}_s42 --video_every 10"
done
say "chain_1218g finished"
