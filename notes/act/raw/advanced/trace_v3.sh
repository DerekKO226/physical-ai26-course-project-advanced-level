#!/bin/bash
# v3 stall diagnosis 2 (exp log 12.29): per-step trace of v3 on same2, seed 7, 2 rounds (round 1 moves, round 2 stalls):
# joint positions, actions, matcher targets and images of both rounds, to find what differs. Then resumes chain_1218a.
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
while pgrep -f "sim.sh cm_match2_seen_s123" >/dev/null; do sleep 20; done
say "cm_match2_seen_s123 ended: $(grep -a 'Final success' /c/pai/adv/cm_match2_seen_s123.log)"
/c/pai/adv/pull.sh
P3=outputs/train/act_cm_match_v3_te/pretrained_model
say "start trace3_v3_same2_s7"
/c/pai/adv/sim.sh trace3_v3_same2_s7 "scripts\\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 7 --eval_rounds=8 --task=eval/toy_blocks_color_matching_same2_eval.py --policy_checkpoint_path=$P3 --matcher_target=$P3 --matcher_soft --trace_dir=outputs/trace/trace3_v3_same2_s7 --trace_image_every 5"
say "end trace3_v3_same2_s7: $(grep -a 'Final success' /c/pai/adv/trace3_v3_same2_s7.log)"
sleep 10
/tmp/claude-1000/s/743218092313/scratchpad/chain_1218a.sh >> /c/pai/adv/chain_1218a.log 2>&1
