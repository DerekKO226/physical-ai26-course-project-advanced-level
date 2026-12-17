#!/bin/bash
# After "chain_cm_v1x finished": act_cm_match_v3, which leaves a block on the table when no box has its color (exp log 12.29)
#  1. development images (seed 7) of unmatched_1 / unmatched_3, for matcher_dev.py
#  2. 96 demonstrations that leave such blocks out (task ...-Skip-..., seed 12, 4 env), check, merge with matching_v1
#  3. act_cm_match_v3: act_cm_match_v2 + 40k steps on both, same options as v2 and --matcher block_none
#  4. development check, seed 7, 12 episodes each of unmatched_1 / unmatched_3 (stops below 8/12)
#  5. tests, seed 42, 50 episodes each: unmatched_1, unmatched_3, then the 4 of the proposal
#  6. act_cm_match_v2 on unmatched_1 / unmatched_3, the reference
# Code: worktree pai-v3 (branch act-v3); data, outputs and .venv: the main checkout. Ends with "chain_cm_v3 finished".
W=/c/pai/physical-ai26-course-project
P=/home/eric/VSCode/Physical-AI/Final_Project
V=$P/pai-v3
cd $P/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
OLD=$(pgrep -f "^/bin/bash /c/pai/adv/chain_cm_v1x.sh")
say "start; waiting for chain_cm_v1x (pid $OLD)"
until grep -q "chain_cm_v1x finished" /c/pai/adv/chain_cm_v1x.log; do
  kill -0 $OLD 2>/dev/null || { sleep 5; grep -q "chain_cm_v1x finished" /c/pai/adv/chain_cm_v1x.log || { say "chain_cm_v1x ended early, stop"; exit 1; }; }
  sleep 10
done
sleep 15
powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act-v3' < /dev/null
a=$(git -C $W rev-parse HEAD); b=$(git rev-parse act-v3)
[ "$a" = "$b" ] || { say "the Windows clone is at $a, not at act-v3 $b, stop"; exit 1; }
say "Windows clone at act-v3 ${b:0:7}"

train() {  # job own-options dataset steps policy-option
  local out=outputs/train/$1 last STEPS=$4 CK; CK=$(printf %06d $4)
  for try in 1 2 3 4; do
    [ -d $out/checkpoints/$CK ] && return 0
    last=$out/checkpoints/last/pretrained_model/train_config.json
    say "train $1 try $try $([ -e $last ] && echo "from $(readlink $out/checkpoints/last)")"
    if [ -e $last ]; then
      .venv/bin/python $V/scripts/advanced/train_act_match.py $2 --config_path=$last --resume=true >> outputs/train_$1.log 2>&1
    else
      rm -rf $out
      .venv/bin/python $V/scripts/advanced/train_act_match.py $2 --dataset.repo_id=local/$3 --dataset.root=datasets/local/$3 \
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
test42() {  # tag case policy-args
  sim $1_$2_s42 "$EV --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_$2_eval.py $3 --video_dir=outputs/video/$1_$2_s42 --video_every 10"
}

for t in unmatched1 unmatched3; do
  [ -e outputs/cm_dev/$t.npz ] || { /c/pai/adv/sim.sh dev_$t "scripts\\advanced\\preview_color_sorting.py --task eval/toy_blocks_color_matching_${t}_eval.py --num_envs 4 --rounds 15 --seed 7 --enable_cameras --npz outputs/cm_dev/$t.npz"
    cp $W/outputs/cm_dev/$t.npz outputs/cm_dev/ && say "development images $t"; }
done

DS=matching_skip_v1
if [ ! -d datasets/local/$DS ]; then
  say "start recording"
  /c/pai/adv/sim.sh gen_cm_skip "scripts\\datagen\\generate.py --task HCIS-ToyBlocksColorMatching-Skip-SingleArm-v0 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --num_demos 96 --lerobot_dataset_repo_id local/$DS --seed 12 --step_hz 1000"
  say "end recording"
  rsync -a --exclude images $W/datasets/local/$DS datasets/local/
fi
.venv/bin/python $V/notes/act/raw/advanced/check_skip.py datasets/local/$DS > outputs/check_$DS.log 2>&1
cat outputs/check_$DS.log | tail -20
tail -1 outputs/check_$DS.log | grep -q "^OK" || { say "dataset check failed, stop"; exit 1; }
if [ ! -d datasets/local/matching_v3_tgt ]; then
  HF_LEROBOT_HOME=$PWD/datasets .venv/bin/lerobot-edit-dataset --repo_id local/matching_v3 --operation.type merge \
    --operation.repo_ids "['local/matching_v1', 'local/$DS']" > outputs/merge_matching_v3.log 2>&1
  .venv/bin/python $V/scripts/advanced/add_sorting_target_state.py datasets/local/matching_v3 datasets/local/matching_v3_tgt \
    --allow_no_bin --stats_from datasets/local/matching_v1_tgt > outputs/tgt_matching_v3.log 2>&1 || { tail -5 outputs/tgt_matching_v3.log; say "merge failed, stop"; exit 1; }
  tail -1 outputs/tgt_matching_v3.log
fi

train act_cm_match_v3 "--matcher block_none --match_weight 1 --recolor 0.8 --init_frames 20,30,40,50,60 --init_variants 1 --decouple 0.8 --counterfactual 0.5" matching_v3_tgt 40000 \
  --policy.path=outputs/train/act_cm_match_v2/checkpoints/040000/pretrained_model || { say "v3 training failed"; exit 1; }
to_windows act_cm_match_v3 40000
CUDA_VISIBLE_DEVICES="" .venv/bin/python $V/scripts/advanced/matcher_dev.py eval --ckpt outputs/train/act_cm_match_v3/checkpoints/040000/pretrained_model
Q=outputs/train/act_cm_match_v3_te/pretrained_model
M="--policy_checkpoint_path=$Q --matcher_target=$Q --matcher_soft"
for t in unmatched1 unmatched3; do
  sim cm_match3_${t}_s7 "$EV --seed 7 --eval_rounds=12 --task=eval/toy_blocks_color_matching_${t}_eval.py $M"
  n=$(grep -a "Final success" /c/pai/adv/cm_match3_${t}_s7.log | grep -o '\[[0-9]*/' | tr -d '[/')
  [ "${n:-0}" -ge 8 ] || { say "development check $t ${n:-none}/12 is below 8, stop"; exit 1; }
done
for t in unmatched1 unmatched3 seen novel same2 same1; do test42 cm_match3 $t "$M"; done
Q=outputs/train/act_cm_match_v2_te/pretrained_model
for t in unmatched1 unmatched3; do test42 cm_match2 $t "--policy_checkpoint_path=$Q --matcher_target=$Q --matcher_soft"; done
say "chain_cm_v3 finished"
