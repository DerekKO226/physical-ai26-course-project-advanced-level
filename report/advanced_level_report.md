# Advanced Level Technical Report: Same-Color Block Sorting Without Color Names in the Instruction

## Abstract
A Franka arm must put three blocks into the boxes of the same color, while the instruction names no color. We ask whether a policy learns "same color" as a relation that transfers to new colors and to blocks that share a color. Plain ACT and SmolVLA move the blocks well but choose the wrong box: with 120 demonstrations they succeed in 46% and 36% of the in-distribution episodes and in at most 4% once blocks share a color or a block has no box. We study this failure from two directions. **(1) Model architecture.** We make the box choice an explicit part of the policy. ACT with a learned matcher and counterfactual training targets solves 198 of 200 episodes of the four proposal tests in its own environment (its plain control: 73), and SmolVLA with a hand-written RGB matcher and spaced releases solves 196 of 200 in the shared environment. **(2) Dataset features.** With the models fixed, we change the amount of data and the block shapes. Three times the demonstrations and training steps lift SmolVLA to 82% in distribution but leave ACT at 48%. Block shapes have no measurable effect on color matching, but every grasp is tied to the shape seen in training. No dataset we tried solves shared colors. Better data improved the kind of scene it shows; only the explicit box choice carried the relation to shared colors.

---

## 1. Task Description
### Motivation
Sorting instructions usually state a rule ("put each item into the box of the same color") and not the colors. The robot has to read the relation between object and container from the image. In the Entry Level task all blocks go into one box, and shape and color are tied, so a policy can succeed by repeating one trajectory pattern. Here the colors of blocks and boxes change in every episode, so the destination must be decided from color.

### Task
> `HCIS-ToyBlocksColorMatching-SingleArm-v0`
Three blocks (bridge, cylinder, triangle) and three boxes of different colors stand on a table. The text is always "pick up each block and place it into the box of the same color." An episode succeeds when, within 60 s, the center of every block is inside the box of its color, at least 1 cm from the inner walls, above the floor and below the rim. One block in a wrong box fails the episode.

### Scene
The task runs in Isaac Sim 5.1 with the course's single-arm Franka template, as in the Entry Level. The table, blocks and boxes are our own USD files; none come from the Entry Level. The boxes measure 20 × 14 × 8 cm and stand side by side 35 cm in front of the base. Each block starts within ±5 cm of its reference point. The policy interface is that of the Entry Level: front and wrist RGB (480 × 640), 9 joint values, and an 8-D action at 60 Hz. Training uses red, blue, green, yellow and purple. Orange, cyan, pink, brown and white appear only in tests (Figure 1).

![Figure 1](figures/fig_tests.png)
*Figure 1. One scene of each test in the shared environment (front camera, first frame). The first scene shows the all-bridge blocks of the ablation in Section 4.4.*

### Hypotheses from the proposal
1. (H1) Both models learn the matching for training colors, and the best one reaches 50%.
2. (H2) Both drop on new colors, SmolVLA less than ACT because of its pretraining.
3. (H3) If a policy relies on "one block per box", matching drops when blocks share a color.

**Two directions.** A wrong box can come from the model or from its demonstrations, so we study both (Table 1). Direction 1 changes the policy and asks which structure can represent "same color". Direction 2 keeps the policies fixed and changes one feature of the dataset at a time.

*Table 1. The two directions of the experiments.*

| Direction | Question | What changes | Compared policies | Environment |
|---|---|---|---|---|
| 1. Model architecture | Which structure lets a policy follow the color relation? | How the box is chosen and passed to the policy | ACT: w and w/o BlockMatcher (向子聰) <br> SmolVLA: w and w/o RGB matcher (陳柏夆)| ACT: Own environment <br> SmolVLA: Shared environment |
| 2. Dataset features | Which features of the demonstrations decide what a policy learns? | Number of episodes and box orders; block shapes | ACT and SmolVLA (葛岱岩) | Shared environment |

> The shared environment has one set of demonstrations (*v1*) and tests, so its numbers can be read side by side. The BlockMatcher study has its own implementation of the same task, with other camera views, box positions, demonstrations and test scenes. **Its scores are compared only with its own controls**, never with those of the shared environment. [Appendix A](#appendix-a) lists what differs from the proposal.

## 2. Data Collection
> Naming of different methods:
> - Method A: ACT: w and w/o BlockMatcher (向子聰)
> - Method B: SmolVLA: w and w/o RGB matcher (陳柏夆)
> - Method C: ACT and SmolVLA w different dataset (葛岱岩)

*Table 2. Demonstrations behind the reported policies. All were recorded by scripted state machines.*

| Dataset | Used in | Episodes | Details |
|---|---|---:|---|
| *v1* | *Method B* <br> *Method C* | 120 |  |
| *v2* | *Method B* <br> *Method C* | 360 | *v2* includes the *v1* data, and data distribution is balanced |
| *all-bridge v1* | *Method C* | 120 |  |
| *var* | *Method A* | 180 | Own environment for BlockMatcher |
| *Repeated24* | *Method B* | 24 | Different blocks with same color case |

> **Note.** Method B also uses *balanced 360*, a data-only control for plain SmolVLA: 360 episodes with each combination of block colors and box order exactly once.

Table 2 lists the datasets. Only successful episodes are kept. The state machine (Figure 2) always handles bridge, cylinder and triangle in this order, so that one image never has several valid next actions. Figure 3 shows the same episode in the published dataset.

**Changes and improvements compared to the Entry Level.**

1. **A color schedule instead of random draws.** Three of five colors give 10 color sets, and each set can be assigned to the three shapes in 6 ways: 60 cases. *v1* records every case twice, so each color is on each shape 24 times. The planner reads the existing dataset and queues only the missing cases and the least-filled position cells, so an interrupted recording continues where it stopped.
2. **Balance of box positions.** *v1* draws the box order at random, so it covers 106 of the 360 combinations of block colors and box order. The 240 episodes added for *v2* record the missing orders first, and *v2* covers 346. *var* shifts the box colors at each repetition, so every block of a case goes to each box position once. *balanced 360* contains each combination exactly once.
3. **Recorded labels.** Every episode stores the colors of all blocks and boxes, the start positions and the light. The coverage check, the evaluation log and the loss of the BlockMatcher use them.
4. **Paired ablation data.** *all-bridge v1* puts a bridge in every slot and replays *v1* episode by episode: colors and light are equal in all 120 episodes, and start positions agree within 1.5 mm. Only the shapes differ.
5. **Cleaner first frames.** The renderer blends successive images, so the first frames after a reset show the previous episode's colors. The shared environment renders 60 extra times after a reset instead of 5. The BlockMatcher reads the colors from step 20 on.

![Figure 2](figures/fig_demo.png)
*Figure 2. Episode 0 of *v1* (front and wrist camera). The state machine places the purple bridge, the yellow cylinder and the red triangle in the boxes of their colors. Every *v1* episode lasts 26.9 s.*

![Figure 3](figures/advanced_wrist_front.png)
*Figure 3. The same episode in the LeRobot dataset visualizer (Hugging Face Space `lerobot/visualize_dataset`): wrist and front camera at t ≈ 8.9 s, just after the purple bridge is released in the purple box.*

**A limit of the training sets.** The three boxes always have the three block colors. Except in *Repeated24*, no demonstration shows two blocks with one destination or a box that no block belongs to, and none shows a block without a box. Section 4 shows how much this matters.

## 3. Policy Training

**Common settings.** The three studies build on the same two LeRobot models. Table 3 lists what they share; Sections 3.1 and 3.2 give what differs.

*Table 3. Common settings of all three studies.*

| | ACT | SmolVLA |
|---|---|---|
| Inputs | 2 images, 9 joint values | 2 images, 9 joint values<br>text: `pick up each block and place it into the box of the same color.` |
| Output | 100-step chunk (7 joint targets, gripper) | 50-step chunk (7 joint targets, gripper) |
| Starting weights | ImageNet ResNet-18, the rest from scratch | `smolvla_base`, vision encoder frozen |
| Batch size | 8 | 32 |
| Optimizer | AdamW, lr 1e-5, weight decay 1e-4 | AdamW, lr 1e-4, 1,000 warm-up steps, cosine decay |

The text is the same in training and in every test and names no color, so the match must be found in the images. A matcher adds its result to the joint values, not to the text. Only the fine-tuning controls of Section 4.5 deviate (batch 16, lower learning rate, some with trained vision layers). Only the BlockMatcher study augments the images, for its plain control as well (Table 4).

### 3.1 Direction 1: Architectures with an Explicit Box Choice

**Why change the architecture.** On a simpler predecessor task (6 colors), a plain ACT solved 12/50 episodes, and the same network with the true target boxes in its input solved 50/50. The gap was the decision "which box", not the motion. Both designs therefore compute the box of each block first and give it to an otherwise unchanged policy (Figure 4, Table 4).

![Figure 4](figures/fig_architectures.png)
*Figure 4. The three architectures. Orange: the parts added for the box choice. Blue: the policy.*

*Table 4. The two designs compared.*

| | ACT + BlockMatcher | SmolVLA + RGB matcher |
|---|---|---|
| Color comparison | Learned: one shared embedding for blocks and boxes | Rule: nearest normalized RGB |
| Choice | Every block on its own, so two blocks may share a box | The same |
| What the policy receives | The choices of all three blocks, at every step | The target of the block in turn, with its image offset and a fixed pick schedule (8 values) |
| Training | Matcher and ACT together from scratch, 200k steps; action loss + cross-entropy on the recorded colors | SmolVLA fine-tuned on 108 episodes, 15k steps; the rule is not trained |
| Color generalization | One random hue, saturation and brightness change per image in 80% of the samples | Built into the rule |
| Added later | Counterfactual targets (training only) | Spaced releases and rejection (inference only) |

**Counterfactual targets.** With the BlockMatcher alone, the demonstrations always have three different targets, so ACT never had to learn that each block depends only on its own. We continue the training for 40k steps and change two things: (a) the targets of the blocks not in the hand are often replaced by random boxes; (b) during the carry, the target of the held block is replaced by a random box in half of the samples, with action labels from another demonstration that really goes there. No demonstration was added.

**Spaced releases and rejection.** When a box is chosen again, the second and third release move by −48 mm and +52 mm along the box. With rejection, the gripper stays open for a block whose nearest box color is farther than a threshold (0.242, set on training demonstrations).

![Figure 5](figures/fig_loss_b.png)
*Figure 5. Training loss of the ACT study (mean of 1,000 steps). v1: BlockMatcher. v2: v1 + 40k steps with counterfactual targets. v1x: v1 + 40k steps without them.*

Figure 5 repeats an Entry Level lesson: **the loss does not rank the policies.** v1, v2 and the plain ACT end at 0.025 to 0.026. v1x has the lowest loss of all (0.023) and solves no same-color episode, while v2 solves all 100 of seed 42.

### 3.2 Direction 2: Plain Policies and the Dataset Ablation

This direction keeps the plain policies fixed and changes one feature of the dataset at a time. ACT is the baseline without language; SmolVLA adds vision-language pretraining. Both keep the settings of Table 3 and Table 5, are trained once per dataset with seed 1000, and run the same tests. The comparisons:

- **Amount of data:** *v1* (120 episodes, 106 of 360 color and box orders) against *v2* (360 episodes, 346 orders). The number of epochs is equal (about 8.3 for ACT, 5.0 for SmolVLA), so the number of steps triples as well.
- **Block shapes:** *v1* (bridge, cylinder, triangle) against its all-bridge copy, *all-bridge v1*. Colors, light, start positions and training steps are the same. If a policy uses the shapes to choose a box, or is distracted by them, its matching should change.
- **Shapes at test time:** each of these policies also runs on the other shape set, which shows what it has tied to the shapes.

*Table 5. Settings that differ between the datasets.*

| | ACT | SmolVLA |
|---|---|---|
| Training data | *v1, all-bridge v1, v2* | *v1, all-bridge v1, v2* |
| Steps on *v1* | 200,000 | 30,000 |
| Steps on *all-bridge v1* | 200,000 | 30,000 |
| Steps on *v2* | 600,000 | 90,000 |
| Epochs | 8.3 | 5.0 |

![Figure 6](figures/fig_loss_a.png)
*Figure 6. Training loss of the plain policies (mean of 1,000 steps). The two panels use different loss functions, so their values cannot be compared.*

In Figure 6, the loss on *v2* is higher at the same step, after fewer passes over the data, and ends lower only after the extra steps. The last logged loss falls from 0.0179 to 0.0114 for ACT and from 0.0018 to 0.0010 for SmolVLA. The *all-bridge v1* runs end close to *v1* (0.0167 and 0.0015).

## 4. Experiments

### 4.1 Data Quality Analysis

We check three STAR-Gen axes [Gao et al., 2026] with the course's ontology-based verifier. The Object Properties axis assumes fixed object colors, so it does not fit this task. We added a **Visual Task Object** axis for the color combinations, with its own ontology terms, SHACL shapes and queries. Table 6 and Figure 7 show that *v1* meets every requirement, and so does *all-bridge v1*.

*Table 6. Coverage requirements and results. All were fixed before recording.*

| Axis | Requirement | Rationale |
|---|---|---|
| Visual Task Object (new) | ≥ 2 episodes for each of the 60 color-to-shape cases; every block has a box of its color | Shape must not predict color or destination |
| Object Poses | Per block ±5 cm, 3 × 3 cells, ≥ 5 per cell | The range the tests sample |
| Image Augmentations | Intensity 4500–5500 in 3 cells, 5300–5900 K in 2 cells, ≥ 2 per cell | The range the tests sample |

![Figure 7](figures/fig_coverage.png)
*Figure 7. Coverage of *v1* from `store.py verify`: start positions of the three blocks (at least 5 episodes per cell) and light (at least 2). Every cell is met.*

> Only *Repeated24* didn't follow data design.

### 4.2 Evaluation Design

*Table 7. The six tests of the shared environment: 50 episodes each, seed 42, 60 s.*

| Test | Blocks | Distractor boxes | Question |
|---|---|---:|---|
| `in_distribution` | 3 different training colors | 0 | Basic ability |
| `ood_color` | 3 different new colors | 0 | Is it a relation or a list of known colors? |
| `same_color_2` | Two blocks share a training color | 1 | Does each block follow its own color? |
| `same_color_1` | All three share a training color | 2 | Extreme case: one box for all |
| `unmatched_1` | 3 training colors, one without a box | 1 | Can it leave a block on the table? |
| `unmatched_3` | 3 training colors, none with a box | 3 | The same for all blocks |

**Rationale.** Only the colors change between the tests of Table 7, so a difference is an effect of the color condition. A scene depends only on test, seed and episode number, so every policy faces the same scenes and can be compared in pairs. Color combinations are spread evenly within a test. A block without a box must end in no box and not be lifted; such an episode is judged only when the 60 s run out. The BlockMatcher study runs the same six tests on its own scenes under the same rules.

**Metrics.** Besides success (with Wilson 95% interval) we report **color matching**, the share of the placed blocks that are in the box of their color (about 33% by chance), and **placement**, the share of the blocks that reach any box. The two separate a wrong decision from a failed grasp. The course's rollout log has no colors, so the evaluation files write an additional log with the outcome of every block. A SHACL check confirms that each log follows the test plan. All logs of Direction 2 pass.

### 4.3 Direction 1: Model Architecture

*Table 8. Success rate (successes/50) per test (seed 42 unless stated; "–": not run). Parts (a) and (b) use different environments: compare rows only within a part. Wilson 95% intervals: 50/50 is [93, 100]%, 49/50 [90, 100]%, 0/50 [0, 7]%.*

| Architecture | in_distr. | ood_color | same_color_2 | same_color_1 | unmatched_1 | unmatched_3 |
|---|---:|---:|---:|---:|---:|---:|
| **(a) ACT trained on *var*, own environment** |  |  |  |  |  |  |
| Plain ACT | 78% (39/50) | 68% (34/50) | 0% (0/50) | 0% (0/50) | – | – |
| + BlockMatcher (v1) | 100% (50/50) | 98% (49/50) | 2% (1/50) | 0% (0/50) | – | – |
| + 40k steps, normal targets (v1x, control) | – | – | 0% (0/50) | 0% (0/50) | – | – |
| **+ 40k steps, counterfactual targets (v2)** | **100% (50/50)** | **96% (48/50)** | **100% (50/50)** | **100% (50/50)** | 0% (0/50) | 0% (0/50) |
| v2 on new scenes (seed 123) | 100% (50/50) | 100% (50/50) | 100% (50/50) | 100% (50/50) | – | – |
| **(b) SmolVLA, shared environment** |  |  |  |  |  |  |
| Plain SmolVLA (*v1*) | 36% (18/50) | 16% (8/50) | 4% (2/50) | 0% (0/50) | 2% (1/50) | 0% (0/50) |
| Plain SmolVLA (*balanced 360*, data-only control) | 48% (24/50) | 20% (10/50) | 0% (0/50) | 0% (0/50) | 2% (1/50) | 0% (0/50) |
| + RGB matcher | 100% (50/50) | 100% (50/50) | 100% (50/50) | 60% (30/50) | 0% (0/50) | – |
| **+ RGB matcher, spaced releases** | **98% (49/50)** | **98% (49/50)** | **98% (49/50)** | **98% (49/50)** | 0% (0/50) | 0% (0/50) |
| + learned color matcher instead of the rule, spaced releases | 98% (49/50) | 84% (42/50) | 94% (47/50) | 98% (49/50) | 0% (0/50) | 0% (0/50) |
| + RGB matcher, spaced releases, rejection | 98% (49/50) | 98% (49/50) | 98% (49/50) | 94% (47/50) | 48% (24/50) | 78% (39/50) |

Table 8 adds one part of the architecture after the other. We read it in three parts: color matching, completing the actions, and task details.

1. **Color matching: an explicit choice fixes the wrong boxes, if it is made for each block.** Both matchers reach 50/50 in distribution. The plain ACT still places every block, so its failures are wrong boxes. How the choice is made matters. The first BlockMatcher scored the six one-to-one assignments of blocks to boxes. On the predecessor task it was perfect with three different colors, but it found the last block, the triangle, by elimination: with two blocks recolored to match, all three choices were right in only 35% of the cases, and every error was a triangle. The final BlockMatcher (branch `ACT_Eric`) and the RGB matcher of SmolVLA (branch `smolVLA_advance`) therefore choose a box for every block on its own. On new colors, a rule or varied hues transfer best:
   - The RGB rule (branch `smolVLA_advance`) keeps 49/50, and the BlockMatcher (branch `ACT_Eric`), trained with random hues, 48/50 (both failures are misread white blocks).
   - A small network trained only on pairs of training colors (branch `smolVLA_advance`) falls to 42/50 and sends brown blocks to the orange box.
2. **Completing the actions: the policy must also learn every action the task needs.** A correct choice is not enough. v1's matcher read all 100 same-color scenes correctly, yet v1 solved one (Figure 8a): in 42 of 49 `same_color_2` episodes with three placed blocks, the blocks ended in three different boxes, the only pattern the demonstrations show. Counterfactual targets close this gap (49 to 0 and 50 to 0 against v1, p < 0.001). The same extra steps with normal targets solve none, so longer training is not the reason. The RGB matcher policy solved `same_color_2` without such training. It receives only the target of the block in turn and not those of all three, which may be why; we did not test this. Blocks without a box show the same limit: no demonstration leaves a block on the table. Without rejection, both designs score 0/50 on the unmatched tests, and v2's confidence stays high for these blocks (median 0.95 and 0.997). Rejection, a rule that keeps the gripper open, solves 24 and 39 of 50. It leaves every block without a box on the table in `unmatched_1`, but only 69 of the other 100 blocks reach their box, because the policy often fails to grasp after a skipped block.
3. **Task details: a shared box also needs room.** With the RGB matcher alone, all 20 failures of `same_color_1` were the third block missing the placement rule in a box that already held two. Spaced releases raised the score from 30 to 49. The number of parallel environments also changed, so this is not a clean single-factor effect.

![Figure 8a](figures/fig_rollout_same1_b.jpg)
![Figure 8b](figures/fig_rollout_novel_b.jpg)
*Figure 8. Rollouts of ACT + BlockMatcher. (a) One `same_color_1` scene, in which every block belongs in the green box: v1 (top) spreads the blocks and times out, v2 (bottom) places all three. (b) v2 on new colors (orange, cyan, brown).*

### 4.4 Direction 2: Plain Policies and the Dataset Ablation

**Success within and beyond the coverage.** Positions and light of the tests stay inside the recorded ranges, so only the colors can leave the coverage. All color assignments of `in_distribution` are covered by the training data, and none of the other tests are (Table 9). Figure 9 adds the policies trained on *all-bridge v1* and the 95% intervals.

*Table 9. Success per test (seed 42, 50 episodes each). Only `in_distribution` uses color assignments covered by the training data. ACT + BlockMatcher v2 (counterfactual targets) runs in its own environment, the others in the shared one.*

| Model | `in_distribution` | `ood_color` | `same_color_2` | `same_color_1` | `unmatched_1` | `unmatched_3` |
|---|---:|---:|---:|---:|---:|---:|
| ACT w *v1* | 46% (23/50) | 34% (17/50) | 2% (1/50) | 0% (0/50) | 0% (0/50) | 0% (0/50) |
| ACT w *v2* | 48% (24/50) | 50% (25/50) | 0% (0/50) | 0% (0/50) | 0% (0/50) | 0% (0/50) |
| SmolVLA w *v1* | 36% (18/50) | 16% (8/50) | 4% (2/50) | 0% (0/50) | 2% (1/50) | 0% (0/50) |
| SmolVLA w *v2* | 82% (41/50) | 30% (15/50) | 0% (0/50) | 0% (0/50) | 0% (0/50) | 0% (0/50) |
| SmolVLA + RGB matcher, spaced releases | 98% (49/50) | 98% (49/50) | 98% (49/50) | 98% (49/50) | 0% (0/50) | 0% (0/50) |
| ACT + BlockMatcher v2 (own environment) | 100% (50/50) | 96% (48/50) | 100% (50/50) | 100% (50/50) | 0% (0/50) | 0% (0/50) |

![Figure 9](figures/fig_ablation.png)
*Figure 9. Success of the plain policies by training dataset (50 episodes per test, Wilson 95% intervals). The policies trained on *all-bridge v1* run on all-bridge blocks, the others on the task's blocks.*

*Table 10. The shape ablation: success of each plain policy on both shape sets (seed 42, 50 paired scenes per test). A column names the shapes of the test blocks: those of *v1* (bridge, cylinder, triangle) or of *all-bridge v1* (three bridges).*

| Model | *v1* `in_distribution` | *all-bridge v1* `in_distribution` | *v1* `ood_color` | *all-bridge v1* `ood_color` |
|---|---:|---:|---:|---:|
| ACT w *v1* | 46% (23/50) | 6% (3/50) | 34% (17/50) | 6% (3/50) |
| ACT w *all-bridge v1* | 0% (0/50) | 36% (18/50) | 0% (0/50) | 22% (11/50) |
| SmolVLA w *v1* | 36% (18/50) | 0% (0/50) | 16% (8/50) | 0% (0/50) |
| SmolVLA w *all-bridge v1* | 2% (1/50) | 56% (28/50) | 4% (2/50) | 24% (12/50) |

Table 9 shows the effect of the amount of data, and Table 10 the shape ablation. On its own shapes, nearly every failed episode of a plain policy has a block in the wrong box.

**Amount of data.**
1. **It helps SmolVLA on the demonstrated kind of scene, but not ACT.** SmolVLA gains 26 scenes and loses 3 (p < 0.001), and its color matching rises from 65% to 88%, with each training color at 86% or more. ACT gains 12 and loses 11 (p = 1), and its color matching stays at 61%; of its 26 failed episodes with *v2*, 12 swap two blocks and 10 shift all three. Both gain on new colors, but not significantly (p = 0.19 and 0.14).
2. **The number of training steps matters too.** In branch `smolVLA_advance`, SmolVLA was trained on *balanced 360*, a dataset very similar to *v2* (360 episodes, every color case and box order), with the same 30k steps as on *v1*. It improved only from 19 to 24 of 50 against that run on *v1* (p = 0.41, Section 4.5). With *v2* and three times the steps (90k), SmolVLA solves 18 scenes that the *balanced 360* policy fails and loses only 1 (p < 0.001). Besides the richer dataset, the large gain of SmolVLA on *v2* may therefore come from the three times longer training.

**Block shapes.**
1. **No measurable effect on the box choice.** On their own shapes the two policies move in opposite directions, and neither change is significant: ACT 46% → 36% (p = 0.23) and SmolVLA 36% → 56% (p = 0.06) in `in_distribution`, 34% → 22% (p = 0.24) and 16% → 24% (p = 0.42) in `ood_color` (exact McNemar). Color matching moves the same way (61% → 58%, 65% → 74%). Shapes were neither a cue that the policies leaned on nor a clear distraction. The hard tests also fail in the same way without shape differences.
2. **Each grasp is tied to a slot and the shape seen there.** On the other shapes every policy fails, mainly because it never grasps the block (Table 11). The slot that holds a bridge in both datasets is never missed. Even ACT w *v1*, which always grasps a bridge there, misses a bridge in 29 and 33 of 50 cases in the other two slots.
3. **Unfamiliar shapes also disturb SmolVLA's box choice.** In `in_distribution`, its color matching on the blocks it does place falls from 65% to 42% and from 74% to 54% (95% bootstrap intervals of the difference: [−35, −10] and [−33, −6]). For ACT no drop can be shown (61% → 54%, 58% → 54%; both intervals include 0).

*Table 11. Blocks never grasped in `in_distribution`, out of 50 per slot (bridge slot / middle / right). Only the middle and right slots change their shape.*

| Policy | On the shapes it was trained on | On the other shapes |
|---|---:|---:|
| ACT w *v1* | 0 / 0 / 0 | 0 / 29 / 33 |
| ACT w *all-bridge v1* | 0 / 0 / 2 | 0 / 27 / 39 |
| SmolVLA w *v1* | 0 / 0 / 7 | 0 / 11 / 14 |
| SmolVLA w *all-bridge v1* | 1 / 1 / 1 | 0 / 29 / 34 |

**The feature that all datasets share: one block per box.** On the shapes it was trained on, no plain policy solves more than 2 of 50 episodes in any of the last four tests. In `same_color_1` all blocks belong in one box, yet with *v2* they end in three different boxes in 43 (ACT) and 32 (SmolVLA) of 50 episodes. In `unmatched_1` at most 8% of the blocks without a box stay on the table. Every demonstration fills each box once, and the policies learned this pattern better than "same color".

**New colors.** They cost SmolVLA more than ACT with every dataset: 20 points against 12 (*v1*), 32 against 14 (*all-bridge v1*), and 52 against none (*v2*). With *v2*, SmolVLA misses 18 of 150 blocks and matches white at chance level (36%).

**Is the data sufficient?** For grasping and placing, yes: ACT puts 99% of the blocks into a box. For matching, no: *v1* met every requirement of Table 6, yet more than half of the covered episodes failed, and no dataset taught shared colors. The spec could not show this gap, because it asked about the cases we had planned and not about the missing ones: shared destinations and distractor boxes.

### 4.5 What the Two Directions Show Together

1. **Data improves what it shows; structure decides what transfers.** More data and training lifted plain SmolVLA to 82% on three different colors, but never past 2 of 50 on shared colors. Its other controls (branch `smolVLA_advance`) failed as well: *balanced 360* at 30k steps (24/50 against 19/50 on *v1*, p = 0.41), fine-tuning the last vision layers (12 and 10 of 50) or vision and action layers together (21), and 24 shared-color demonstrations (*Repeated24*), which solved one episode per same-color test but dropped the in-distribution score from 24 to 2, apparently by forgetting. An explicit choice per block solved both, without any shared-color demonstration.
2. **The failure comes from the demonstrations.** In both environments, plain ACT and SmolVLA grasp and place but spread the blocks over the boxes, as every demonstration does.
3. **Blocks without a box remain open.** Without rejection, no dataset or design solves more than 1 of 50. Two attempts to teach v2 with 96 more demonstrations failed, as the arm mostly stayed at its start pose.

**Limits.** The RGB matcher scores measure the whole system: a rule chooses the box, and several inputs were added at once. Both designs were tuned on the seed 42 scenes, so only v2's seed 123 scores are a clean test. Changes (a) and (b) of the counterfactual targets (Section 3.1) were not tested separately.

**Effectiveness of the verification tools.** The color axis guaranteed a balanced dataset, the planner used its counts to choose what to record next, and `compare` separated covered from uncovered colors. But *v1* met every requirement, so verification alone gave no reason to change the data; the gap showed only in rollouts that separate matching from placement. **Coverage was necessary but not sufficient**, as in the Entry Level.

## 5. Discussion

*Table 12. The hypotheses of the proposal (Section 1).*

| Hypothesis | Outcome |
|---|---|
| H1: the best model reaches 50% on training colors | Not with 120 episodes (46% and 36%). Reached by plain SmolVLA with 360 episodes and longer training (82%), and by both explicit architectures (50/50 and 49/50). |
| H2: SmolVLA drops less than ACT on new colors | Not supported. SmolVLA drops more with every dataset. |
| H3: with "one block per box", matching drops when blocks share a color | Supported for every plain policy: matching falls to 30–55%, and blocks spread over different boxes. |

Table 12 gives the outcome of each hypothesis.

**Lessons learned.**
1. **A policy learns the regularity of the data, not the rule in the instruction.** "One block per box" explained every demonstration as well as "same color", and the policies followed the simpler pattern.
2. **Separate the decision from the motion**, in the metrics and in the architecture. The metrics showed that the box choice was at fault, and a separate matcher fixed it for different colors.
3. **A policy can ignore a correct input that the demonstrations never made necessary.** Counterfactual targets broke the correlation without a new demonstration, and the same-color scores rose from 1 and 0 to 50 of 50.
4. **Coverage specs should also list what the data never shows.** A requirement for shared destinations and distractor boxes would have exposed the gap before training.

**Challenges.** Rendered images mix two episodes for a short time after a reset, which matters in a task about color. Learned matchers confuse colors that differ mainly in brightness, such as brown and orange. The studies grew separately, so environments, episode counts and inference settings differ, and the two architectures cannot be ranked against each other.

**Limitations.**
- Every policy has one training seed and 50 episodes per test and seed. An interval spans about 25 points near 40% success, so smaller effects of the ablation stay hidden.
- The amount of data and the number of steps changed together, so we cannot say how much each adds.
- The shape is tied to the slot in every dataset. The ablation therefore tests whether the three blocks look different from each other, not whether one slot shows several shapes.
- The main training sets have neither shared colors nor distractor boxes, so the tests with both cannot tell the two effects apart.
- Both explicit architectures rely on a fixed camera and fixed box positions. Everything was tested only in simulation.

**Future work.** Test the BlockMatcher in the shared environment and the RGB matcher on fresh seeds. Train on one mixed set of three-color, shared-color and no-box demonstrations. Separate data size from training length, and put several shapes in each slot. Replace the fixed windows with learned object localization.

## 6. Work Distribution

**Strategy.** The work followed the two directions. Two members worked on the model architecture, one with ACT and one with SmolVLA, and one member on the dataset features. Each ran the experiments from data to evaluation, and the results were combined in this report. A fourth member made the poster (Table 13).

*Table 13. Member roles and contributions. The percentages are for the Advanced Level and sum to 100%.*

| Member | Responsibilities in the Advanced Level | Contribution |
|---|---|---|
| 葛岱岩 (GitHub `DerekKO226`) | Direction 2, dataset features: shared environment, color planner and state machine, *v1*, *v2* and *all-bridge v1* datasets, color axis of the verifier, six evaluation tests and their metrics, ACT and SmolVLA baselines, ablation of data amount and block shapes; report | 35% |
| 向子聰 (GitHub `remww`) | Direction 1, architecture with ACT: own environment and *var* (180 demonstrations), BlockMatcher, counterfactual targets, controls and failure analysis | 30% |
| 陳柏夆 (GitHub `daniel1688tw`) | Direction 1, architecture with SmolVLA: RGB matcher, spaced releases, rejection, *balanced 360* and *Repeated24*, pure SmolVLA controls | 30% |
| 簡惟捷 (GitHub `mumi5487`) | Entry Level only | – |
| 李安之 (GitHub `ajcc3623`) | Entry Level only | – |
| 陳昱綾 (GitHub `yulinglingling`) | A1 poster | 5% |
| 黃銘宇 (GitHub `freddy645645`) | Entry Level only | – |

## References

1. J. Gao et al. *A Taxonomy for Evaluating Generalist Robot Manipulation Policies (STAR-Gen).* IEEE RA-L 2026.
2. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT).* RSS 2023.
3. M. Shukor et al. *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.* arXiv:2506.01844, 2025.
4. R. Cadene et al. *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch.* 2024.

## Appendix A
### Differences from the proposal
| Proposal | What we did |
|---|---|
| 180 episodes in two rounds, compared with each other | Shared environment: *v1* (120 episodes), then 240 more for *v2*; we compare policies trained on both. BlockMatcher study: *var*, 180 in one round. |
| About 10% keyboard teleoperation | None. The scripts succeed reliably (16/16 diagnostic episodes in the BlockMatcher study), and one strategy avoids conflicting actions for the same image. |
| 90% / 10% training and validation split | Plain policies and BlockMatcher train on all episodes and are evaluated by rollout. The RGB matcher policy trains on 108 and holds out 12. |
| Four test settings | Six: `unmatched_1` and `unmatched_3` add blocks without a box. |
| ACT against SmolVLA | Also two architectures with an explicit box choice and an ablation of the dataset. |

### Resources

| Study | Datasets | Checkpoints | Code and records |
|---|---|---|---|
| Dataset features (and *v1* baselines) | [*v1*](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01/tree/4bb6eb152fbba9d6bb0fcf6944e8bea62f5853bb) (`4bb6eb1`), [*v2*](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01/tree/e1e111e51c9714f3916faf9767e6ecd762d15859) (`e1e111e`), [*all-bridge v1*](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge) | ACT: [*v1*](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01) (`e25af97`, tag `v1`), *v2* (the same repository, `f870c07`, tag `v2`), [*all-bridge v1*](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01-all-bridge) (`599d74e`). SmolVLA: [*v1*](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01) (`e50c231`, tag `v1`), *v2* (`55a7ccf`, tag `v2`), [*all-bridge v1*](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01-all-bridge) (`79e7788`) | branches `feat/all-bridge-ablation`, `main_b0e4114_ko` (*v2*) |
| Architecture, ACT + BlockMatcher | [*var*](https://huggingface.co/datasets/Eric-Hong/toyblocks-color-matching-v1) (`a9c7f39`) | [**act_cm_match_v2**](https://huggingface.co/Eric-Hong/act-toyblocks-color-matching) (`8cfc643`) | branch `ACT_Eric` |
| Architecture, SmolVLA + RGB matcher | *v1*; *balanced 360* and *Repeated24*: not published | RGB matcher policy and plain SmolVLA on *balanced 360*: not published | branch `smolVLA_advance` |

**Repository:** https://github.com/DerekKO226/physical-ai26-course-project-advanced-level. It runs on top of the [course project](https://github.com/DerekKO226/physical-ai26-course-project).

### Reproducibility Checklist
| Item | Dataset features | ACT + BlockMatcher | SmolVLA + RGB matcher |
|---|---|---|---|
| Software | Isaac Sim 5.1, LeRobot 0.4.4 | Isaac Sim 5.1, LeRobot 0.4.4, PyTorch 2.7.0 | Course project `60e3e6e` |
| Code read for this report | `cbb2b44`; *v2*: `343687d` | `df1b012` | `252ab5b` |
| Training seed | 1000 | 1000 | Not set in the aligned script (LeRobot default: 1000) |
| Evaluation | seed 42, 50 episodes, 10 envs | seeds 42 and 123, 50 episodes, 4 envs | seed 42, 50 episodes, 10 envs (RGB matcher alone: 1 env in the four proposal tests) |
| Instructions and full results | `docs/evaluation.md`, `docs/model_evaluation.md` (*v2*: on `main_b0e4114_ko`) | `notes/act/REPRODUCE_advanced.md`, `notes/act/report_draft.md` | `docs/smolvla_schedule.md`, `report.md` |
