#!/bin/bash
# v3 stall diagnosis: v2 on the unmatched_1 dev scenes, v3 on the same2 dev scenes (seed 7, 12 episodes each)
EV='scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 7 --eval_rounds=12'
P2=outputs/train/act_cm_match_v2_te/pretrained_model; P3=outputs/train/act_cm_match_v3_te/pretrained_model
/c/pai/adv/sim.sh diag3_v2_unmatched1_s7 "$EV --task=eval/toy_blocks_color_matching_unmatched1_eval.py --policy_checkpoint_path=$P2 --matcher_target=$P2 --matcher_soft --video_dir=outputs/video/diag3_v2_unmatched1_s7 --video_every 1"
echo "$(date '+%F %T') end v2"
/c/pai/adv/sim.sh diag3_v3_same2_s7 "$EV --task=eval/toy_blocks_color_matching_same2_eval.py --policy_checkpoint_path=$P3 --matcher_target=$P3 --matcher_soft --video_dir=outputs/video/diag3_v3_same2_s7 --video_every 1"
echo "$(date '+%F %T') end v3"
