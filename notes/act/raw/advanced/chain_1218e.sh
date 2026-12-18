#!/bin/bash
# 12-18 plan, revised at 15:10 with the user: (b) and (c) cancelled, v3 first.
#  1. wait for cm_match2_novel_s123 (started by chain_1218a, whose bash was stopped)
#  2. act_cm_match_v3b: act_cm_match_v2 + 40k steps on matching_v3_tgt, the options of v3 and --static_keep 10; its matcher offline
#  3. development check, seed 7, 12 episodes each of same2 / unmatched1 / unmatched3 (videos of every episode)
#  4. the rest of chain_1218a: (a) same2 / same1 seed 123, act_cm_match_v2 on unmatched1 / unmatched3 seed 42
#  5. only if same2 and unmatched1 of step 3 reach 8/12: v3b tests, seed 42, 50 episodes each of the 6 cases
# Ends with "chain_1218e finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
while pgrep -f "sim.sh cm_match2_novel_s123" >/dev/null; do sleep 20; done
say "cm_match2_novel_s123 ended: $(grep -a 'Final success' /c/pai/adv/cm_match2_novel_s123.log)"
/c/pai/adv/pull.sh
sleep 15
train() {  # job own-options dataset steps policy-option
  local out=outputs/train/$1 last STEPS=$4 CK; CK=$(printf %06d $4)
  for try in 1 2 3 4; do
    [ -d $out/checkpoints/$CK ] && return 0
    last=$out/checkpoints/last/pretrained_model/train_config.json
    say "train $1 try $try $([ -e $last ] && echo "from $(readlink $out/checkpoints/last)")"
    if [ -e $last ]; then
      .venv/bin/python scripts/advanced/train_act_match.py $2 --config_path=$last --resume=true >> outputs/train_$1.log 2>&1
    else
      rm -rf $out
      .venv/bin/python scripts/advanced/train_act_match.py $2 --dataset.repo_id=local/$3 --dataset.root=datasets/local/$3 \
        $5 --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false --num_workers=4 \
        --steps=$STEPS --save_freq=$((STEPS > 80000 ? 20000 : STEPS / 4)) --output_dir=$out --job_name=$1 >> outputs/train_$1.log 2>&1
    fi
    say "train $1 exit=$?"
    sleep 20
  done
  [ -d $out/checkpoints/$CK ]
}
to_windows() {  # job steps
  local STEPS=$2 d=$W/outputs/train/$1_te
  rm -rf $d; mkdir -p $d; rsync -a outputs/train/$1/checkpoints/$(printf %06d $STEPS)/pretrained_model $d/
  python3 - $d/pretrained_model/config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
PY
}
sim() {  # name args
  grep -qa "Final success rate" /c/pai/adv/$1.log 2>/dev/null && { say "skip $1 (finished)"; return; }
  say "start $1"
  /c/pai/adv/sim.sh $1 "$2"
  say "end $1"
  grep -a "matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head -5
  sleep 10
}
EV='scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0'
train act_cm_match_v3b "--matcher block_none --match_weight 1 --recolor 0.8 --init_frames 20,30,40,50,60 --init_variants 1 --decouple 0.8 --counterfactual 0.5 --static_keep 10" matching_v3_tgt 40000 \
  --policy.path=outputs/train/act_cm_match_v2/checkpoints/040000/pretrained_model || { say "v3b training failed"; exit 1; }
to_windows act_cm_match_v3b 40000
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/advanced/matcher_dev.py eval --ckpt outputs/train/act_cm_match_v3b/checkpoints/040000/pretrained_model | grep -v "^    "
Q=outputs/train/act_cm_match_v3b_te/pretrained_model
M="--policy_checkpoint_path=$Q --matcher_target=$Q --matcher_soft"
for t in same2 unmatched1 unmatched3; do
  sim cm_match3b_${t}_s7 "$EV --seed 7 --eval_rounds=12 --task=eval/toy_blocks_color_matching_${t}_eval.py $M --video_dir=outputs/video/cm_match3b_${t}_s7 --video_every 1"
done
say "v3b development check done"
pass=1
for t in same2 unmatched1; do
  n=$(grep -a "Final success" /c/pai/adv/cm_match3b_${t}_s7.log | grep -o '\[[0-9]*/' | tr -d '[/')
  [ "${n:-0}" -ge 8 ] || { say "development check $t ${n:-none}/12 is below 8"; pass=0; }
done
/tmp/claude-1000/s/743218092313/scratchpad/chain_1218a.sh
[ $pass = 1 ] && for t in unmatched1 unmatched3 seen novel same2 same1; do
  sim cm_match3b_${t}_s42 "$EV --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py $M --video_dir=outputs/video/cm_match3b_${t}_s42 --video_every 10"
done
say "chain_1218e finished"
