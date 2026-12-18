#!/bin/bash
# After "chain_1218c finished": (c) of the 12-18 plan, v2 with another training seed (2000 instead of 1000), from scratch
#  1. act_cm_match_v1s: as act_cm_match_v1, 200k steps, --seed=2000
#  2. act_cm_match_v2s: act_cm_match_v1s + 40k steps with the options of v2, --seed=2000
#  3. its 4 proposal tests, seed 42, 50 episodes each (the scenes of v2). Ends with "chain_1218d finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
say "start; waiting for chain_1218c"
until grep -q "chain_1218c finished" /c/pai/adv/chain_1218c.log 2>/dev/null; do
  pgrep -f "chain_1218c.sh" >/dev/null || { sleep 5; grep -q "chain_1218c finished" /c/pai/adv/chain_1218c.log || { say "chain_1218c ended early, stop"; exit 1; }; }
  sleep 10
done
sleep 15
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
O="--matcher block --match_weight 1 --recolor 0.8 --init_frames 20,30,40,50,60 --init_variants 1"
train act_cm_match_v1s "$O" matching_v1_tgt 200000 "--policy.type=act --seed=2000" || { say "v1s training failed"; exit 1; }
train act_cm_match_v2s "$O --decouple 0.8 --counterfactual 0.5" matching_v1_tgt 40000 \
  "--policy.path=outputs/train/act_cm_match_v1s/checkpoints/200000/pretrained_model --seed=2000" || { say "v2s training failed"; exit 1; }
to_windows act_cm_match_v2s 40000
P=outputs/train/act_cm_match_v2s_te/pretrained_model
for t in seen novel same2 same1; do
  sim cm_match2s_${t}_s42 "$EV --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py --policy_checkpoint_path=$P --matcher_target=$P --matcher_soft --video_dir=outputs/video/cm_match2s_${t}_s42 --video_every 10"
done
say "chain_1218d finished"
