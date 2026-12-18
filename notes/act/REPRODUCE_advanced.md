# Reproducing the color-matching results (Advanced Level, ACT)

Task `HCIS-ToyBlocksColorMatching-SingleArm-v0` on branch `ACT_Eric`. Commands are given for the two course environments: **gen** (`make install-gen`, `source .venv/bin/activate`: training, data checks) and **sim** (`make install-sim`, `source scripts/sim_env.sh`: everything that starts Isaac Sim). All commands run from the repository root.

We ran the sim part on Windows 11 (through `C:\pai\sim.cmd`, the Windows version of `sim_env.sh`) and the rest in WSL2. The exact scripts that produced the results are in `notes/act/raw/advanced/`: `chain_cm_record.sh`, `chain_cm_train.sh` (v1), `chain_cm_v2.sh` (v2, plain control), `chain_cm_v1x.sh`. The commands below are the same without our paths and retries; they were not run again on a Linux simulator.

| Software | Version |
|---|---|
| Isaac Sim / LeRobot / PyTorch (gen) / Python | 5.1.0 / 0.4.4 / 2.7.0+cu128 / 3.11 |
| GPU | RTX 5070 Ti, 16 GB |

| Result | Code commit | Published as |
|---|---|---|
| dataset `matching_v1` | `30bc5a8` | https://huggingface.co/datasets/Eric-Hong/toyblocks-color-matching-v1 (`a9c7f39`) |
| `act_cm_match_v1` | training and rollout `4bfcd35` | not uploaded |
| `act_cm_match_v2` | training `0306945`, rollout `4bfcd35` | https://huggingface.co/Eric-Hong/act-toyblocks-color-matching (`8cfc643`) |
| `act_cm_plain_v1`, `act_cm_match_v1x` (controls) | training `0306945`, rollout `4bfcd35` | not uploaded |

Short cut: to check only the final model, do step 0 and then step 5 with the downloaded checkpoint.

## 0. Download (instead of steps 1-4)

```bash
hf download Eric-Hong/toyblocks-color-matching-v1 --repo-type dataset --local-dir datasets/local/matching_v1
hf download Eric-Hong/act-toyblocks-color-matching --local-dir outputs/train/act_cm_match_v2_te/pretrained_model
```

## 1. Record 180 demonstrations (sim, 2 h 14 min)

```bash
python scripts/datagen/generate.py --task HCIS-ToyBlocksColorMatching-SingleArm-v0 --num_envs 4 --device cuda \
  --enable_cameras --record --use_lerobot_recorder --num_demos 180 --lerobot_dataset_repo_id local/matching_v1 \
  --seed 11 --step_hz 1000
```

Expected: 180 of 180 successful, 387,900 frames (2155 per episode). The USD assets are in the repository; `scripts/assets/make_color_matching_assets.py` builds them again.

## 2. Check and verify the data (gen)

```bash
python notes/act/raw/advanced/check_sorting.py datasets/local/matching_v1 --matching --max_hold 40   # last line: OK
python scripts/store.py ingest --dataset datasets/local/matching_v1
python scripts/store.py verify --store stores/matching_v1 --spec my_specs/color_matching/color_assignment.ttl \
  my_specs/color_matching/object_pose.ttl my_specs/color_matching/image_augmentation.ttl
```

Expected: `RESULT: coverage spec met` three times (60/60 assignments; 9/9 cells per block; 6/6 light cells).

## 3. Add the target columns (gen)

`act_cm_match_*` needs 9 more values in `observation.state`. This writes a copy; the videos are hard links.

```bash
python scripts/advanced/add_sorting_target_state.py datasets/local/matching_v1 datasets/local/matching_v1_tgt
```

In training the matcher's output replaces these 9 recorded values; they give the state its size and the normalization statistics.

## 4. Train (gen, about 8.7 steps/s)

```bash
COMMON="--policy.device=cuda --policy.push_to_hub=false --wandb.enable=false --num_workers=4"
TGT="--dataset.repo_id=local/matching_v1_tgt --dataset.root=datasets/local/matching_v1_tgt"
MATCH="--matcher block --match_weight 1 --recolor 0.8 --init_frames 20,30,40,50,60 --init_variants 1"
V1=outputs/train/act_cm_match_v1/checkpoints/200000/pretrained_model

# v1: matcher + ACT from scratch, 200k steps, 6.5 h
python scripts/advanced/train_act_match.py $MATCH $TGT --policy.type=act $COMMON \
  --steps=200000 --save_freq=20000 --output_dir=outputs/train/act_cm_match_v1 --job_name=act_cm_match_v1

# v2: v1 + 40k steps with counterfactual targets, 80 min
python scripts/advanced/train_act_match.py $MATCH --decouple 0.8 --counterfactual 0.5 $TGT --policy.path=$V1 $COMMON \
  --steps=40000 --save_freq=10000 --output_dir=outputs/train/act_cm_match_v2 --job_name=act_cm_match_v2

# control v1x: v1 + 40k steps, nothing else changed
python scripts/advanced/train_act_match.py $MATCH $TGT --policy.path=$V1 $COMMON \
  --steps=40000 --save_freq=10000 --output_dir=outputs/train/act_cm_match_v1x --job_name=act_cm_match_v1x

# control plain ACT: same data, same recoloring, 200k steps
python scripts/advanced/train_act_match.py --matcher none --recolor 0.8 \
  --dataset.repo_id=local/matching_v1 --dataset.root=datasets/local/matching_v1 --policy.type=act $COMMON \
  --steps=200000 --save_freq=20000 --output_dir=outputs/train/act_cm_plain_v1 --job_name=act_cm_plain_v1
```

All other settings are LeRobot's ACT defaults (batch 8, learning rate 1e-5, chunk 100, KL weight 10); the matcher has its own learning rate of 1e-4. The options before `--dataset...` are not stored in the checkpoint: give them again when a run is resumed.

**Temporal ensembling.** Copy the last checkpoint and change two values in its `config.json` (already done in the published model):

```bash
mkdir -p outputs/train/act_cm_match_v2_te
cp -r outputs/train/act_cm_match_v2/checkpoints/040000/pretrained_model outputs/train/act_cm_match_v2_te/
sed -i 's/"temporal_ensemble_coeff": null/"temporal_ensemble_coeff": 0.01/; s/"n_action_steps": 100/"n_action_steps": 1/' \
  outputs/train/act_cm_match_v2_te/pretrained_model/config.json
```

## 5. Evaluate (sim, 34-41 min per test for v2)

```bash
P=outputs/train/act_cm_match_v2_te/pretrained_model
for t in seen novel same2 same1; do
  python scripts/rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 \
    --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py \
    --policy_checkpoint_path=$P --matcher_target=$P --matcher_soft
done
```

For the plain ACT leave out `--matcher_target` and `--matcher_soft`. Keep `--num_envs 4`: it is part of the protocol. Each run writes one log to `outputs/rollout/`.

Expected for v2: 50/50, 48/50, 50/50, 50/50. Physics and rendering on another GPU can change single episodes.

Two more sets of runs use the same command: `--seed 123` for the four tests on new scenes (expected 50/50 each), and `t` in `unmatched1 unmatched3` with `--seed 42` for the group's two extra tests (expected 0/50 each: v2 always chooses a box).

## 6. Tables and statistics (gen, no GPU)

Our logs are in `notes/act/raw/advanced/rollouts/`, so every number can be computed without a simulator:

```bash
cd notes/act/raw/advanced
python proposal_metrics.py rollouts/*_s42.jsonl                                      # success, CI, matching, placement, first failure
python paired_stats.py rollouts/cm_match_same2_s42.jsonl rollouts/cm_match2_same2_s42.jsonl   # exact McNemar test
python one_per_box.py rollouts/cm_match_same2_s42.jsonl                              # "one block per box" analysis
```

`report_figures.py` draws the figures; the loss curves and rollout images need our local training logs and videos.

## Splits

| Use | Scenes |
|---|---|
| training | 180 demonstrations, seed 11; 5 training colors, always 3 different block colors; no validation split |
| development | seed 7 |
| test | seed 42, 50 episodes per test. Blind for v1; v2 was designed after v1 failed on same2 with seed 42 |
| second test | seed 123, 50 episodes per test, v2 only; not used in development |
