# Improvement Plan: Why Blocks Go Into the Wrong Box

Plan of the next experiments after [model_evaluation.md](model_evaluation.md). It covers two steps: a diagnosis
(step 0) and a test of the action horizon at inference (step 1). Neither retrains a model or records new data. They
run on an Nvidia Brev VM; see [Running on Nvidia Brev](#running-on-nvidia-brev).

## Why

ACT succeeds in 46% of the `in_distribution` episodes and SmolVLA in 36%, although that test has the same kind of
scene as the training data. Both policies move the blocks well (ACT places 99% of them in a box). Nearly every failed
episode has a block in the wrong box: color matching is 61% for ACT and 65% for SmolVLA, against 33% by chance. The
first problem to solve is therefore the wrong box choice inside the training distribution.

Rules for these experiments:

- **One factor at a time**, so that each change in the results has a single cause. The data design stays as it is: no
  distractor boxes, repeated colors or blocks without a box in the training data.
- **Both models**, ACT and SmolVLA, the checkpoints of [model_evaluation.md](model_evaluation.md#models).
- **Main metrics**: success rate and color matching of `in_distribution`. The other five tests are not run.

Training settings and the round 2 data are decided after these results.

## Step 0: Diagnosis (no training)

The outcome log records that a block is in the wrong box, but not in which box. That is not enough to tell where the
errors come from.

1. **Log the box of every block.** In
   `packages/simulator/src/color_matching/tasks/toy_blocks_color_matching/eval_env_cfg.py`, `log_outcomes._record`
   adds a field `box`: for each block, the index of the box it is in (from `near[i]` of `in_boxes(env)`), or `null`.
   It is a new field only, so old logs and the spec check of `eval/evaluation.ttl` still work.
2. **Error analysis.** A new function in `packages/data_verification/src/color_verification/evaluation/__init__.py`
   and a new section of `scripts/eval_report.py`, printed when a log has the `box` field:
   - Correct blocks per pick step. The state machine always picks bridge, cylinder, triangle in that order. Is the
     first block wrong (all three boxes empty) or a later one?
   - Correct blocks per box position (left, center, right) and per block shape, next to the counts of each color x
     position and shape x position in the training data. Round 1 does not balance them (purple is on the right box in
     only 16 episodes). This shows whether a policy uses the position or the shape instead of the color.
   - The kind of wrong assignment: two blocks swapped, or all three shifted.
3. **Paired comparison.** Two logs of one test have the same scenes (seed 42). `scripts/eval_report.py --compare A B`
   prints McNemar's test over the paired episodes. With 50 episodes a Wilson interval spans about +-13 points, and a
   paired test is more sensitive. Step 1 uses it.
4. **Offline decision accuracy.** A new `scripts/offline_box_choice.py`, run in the general shell, needs no simulator.
   For every grasp in the training data (the frame where `action[7]` goes from 1 to -1), it feeds the observation to
   the policy and checks whether `panda_joint1` of the predicted action chunk turns toward the right box. The base
   angle differs by about 26 degrees between the left, center and right boxes; the right box comes from
   `object_color.box_*`.
   - Often wrong on the training data: the policy underfits.
   - Right on the training data but wrong in the simulator: it generalizes poorly or uses a shortcut.
5. **Baseline.** Run `in_distribution` again for both checkpoints with the new log (about 25 minutes each). These logs
   are the baseline of step 1.

## Step 1: Action horizon at inference (no retraining)

ACT executes all 100 actions of a chunk (1.67 s) and SmolVLA all 50. The box may be chosen before the policy sees the
block in the gripper. The course's `rollout.py` replaces the horizon with `--policy_action_horizon N`; every other
argument is that of the original evaluation (`--seed 42 --eval_rounds 50 --num_envs 10`):

| Model | Baseline | Trials |
|---|---|---|
| ACT | 100 | 50, 25 |
| SmolVLA | 50 | 25, 10 |

Only `in_distribution`: 4 runs, about 1.7 hours. Each run is compared with its step 0 baseline by `--compare`, and its
error analysis is checked for changes.

```bash
python $COURSE_ROOT/scripts/rollout.py --task eval/color_matching_in_distribution_eval.py \
    --policy_type lerobot-act \
    --policy_checkpoint_path $COURSE_ROOT/checkpoints/act-toy-blocks-color-matching-01 \
    --policy_action_horizon 50 \
    --device cuda --enable_cameras --headless --seed 42 --eval_rounds 50 --num_envs 10
```

## Running on Nvidia Brev

The plan runs on a Brev "Isaac Lab + Isaac Sim" VM.

### 1. Set up the host

In the VM's SSH shell, clone both repositories side by side:

| Repository | Commit |
|---|---|
| Course project: `git@github.com:DerekKO226/physical-ai26-course-project.git` | `af0789e`, the `rollout.py` of the original evaluation |
| This project: `git@github.com:DerekKO226/physical-ai26-course-project-advanced-level.git` | The commit with the step 0 code |

Then, in the course project, run `bash scripts/setup_brev_host.sh` (it adds Vulkan, EGL, libcuda, ffmpeg, uv and other
missing items), `make install-sim` and `make install-dev`. The SSH shell and the noVNC container have different file
systems; use the SSH shell throughout.

### 2. Download from Hugging Face

The revisions are those of the original evaluation, so the baseline can be compared. If a repository is private, run
`hf auth login` first.

| Item | Used for | Hub repository | Revision | Local path |
|---|---|---|---|---|
| Training dataset | Step 0: offline decision accuracy, color x position counts | `taica-physical-ai-2026fw/toy-blocks-color-matching-01` (dataset) | latest | `datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01` |
| ACT weights | Rollouts of steps 0 and 1, offline check | `taica-physical-ai-2026fw/act-toy-blocks-color-matching-01` | `e25af977d58d0a6b43962fad27ae5d09a54194f0` | `$COURSE_ROOT/checkpoints/act-toy-blocks-color-matching-01` |
| SmolVLA weights | The same | `taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01` | `e50c23139a7e31b20e772cd4f615ef1c2614e0eb` | `$COURSE_ROOT/checkpoints/smolvla-toy-blocks-color-matching-01` |
| SmolVLM2 backbone | SmolVLA builds its VLM and tokenizer from it when loaded | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `4cde9d208e19519c36917aa170fffc7e381aa0ad` | Hugging Face cache (no `--local-dir`) |

```bash
hf download taica-physical-ai-2026fw/toy-blocks-color-matching-01 --repo-type dataset \
    --local-dir datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01
hf download taica-physical-ai-2026fw/act-toy-blocks-color-matching-01 --repo-type model \
    --revision e25af977d58d0a6b43962fad27ae5d09a54194f0 \
    --local-dir $COURSE_ROOT/checkpoints/act-toy-blocks-color-matching-01
hf download taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01 --repo-type model \
    --revision e50c23139a7e31b20e772cd4f615ef1c2614e0eb \
    --local-dir $COURSE_ROOT/checkpoints/smolvla-toy-blocks-color-matching-01
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad
```

- Each checkpoint folder must have `config.json`, `model.safetensors`, `policy_preprocessor*.json` and
  `.safetensors`, `policy_postprocessor*` and `train_config.json`.
- ACT's ResNet18 ImageNet weights are downloaded by torchvision from download.pytorch.org (not Hugging Face) the first
  time the model is built, then replaced by the checkpoint's. The VM needs internet access.
- Not needed: the `toy-blocks-color-matching-01-all-bridge` dataset, and `models/smolvla_base_colormatching`, the
  `pretrained_path` in SmolVLA's `train_config.json`. It is used only for training; inference reads the checkpoint.

### 3. Run

1. Write the step 0 code locally, pass `make test`, commit and push. Pull the same commit on the VM.
2. Smoke test: one rollout with `--eval_rounds 2`, to check the environment.
3. Run the offline check (step 0, item 4), the two baselines (item 5) and the 4 runs of step 1 one after another with
   `nohup`, logs in `outputs/eval_runs/`, so that a lost connection does not stop them.
4. Copy `outputs/eval/*.jsonl` and `outputs/eval_runs/` back (`outputs/` is not in git), make the report locally and
   write the results. If the GPU is not an RTX 4090, note it: it changes the time, not the scenes or the results.

## Files to change

| File | Change |
|---|---|
| `packages/simulator/src/color_matching/tasks/toy_blocks_color_matching/eval_env_cfg.py` | `box` field in the outcome log |
| `packages/data_verification/src/color_verification/evaluation/__init__.py`, `scripts/eval_report.py` | Error analysis, `--compare` |
| `scripts/offline_box_choice.py` (new) | Offline decision accuracy |
| `tests/test_evaluation.py` | Tests of the above |
| `docs/improvement_experiments.md` (new), `README.md` | Results |

## Checks

- `make test` in the general shell: unit tests for the `box` field, the error analysis and McNemar's test; old logs
  still pass the spec check.
- The step 0 baselines must match the original results: ACT infers deterministically, so 23/50 again; SmolVLA close
  to 18/50.
- Check `offline_box_choice.py` by hand on one episode: the box it reads from `panda_joint1` is the one
  `object_color.box_*` says.
- The conclusion of step 1 rests on the paired test, not on the difference of the success rates alone.

## Results

To go into a new `docs/improvement_experiments.md`: the error analysis and offline decision accuracy of step 0, the
cause they point to (underfitting, poor generalization or a shortcut), the success rate, color matching and paired
test p-value of every horizon in step 1, and the recommended next step (a training factor or the round 2 data). The
README links it.
