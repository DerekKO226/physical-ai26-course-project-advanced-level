# TAICA 2026 FW Physical-ai Course Final Project

**Group**: Group 4

| Name | Student ID |
| --- | --- |
| 葛岱岩 | 513557012 |
| 陳柏夆 | 315551049 |
| 簡惟捷 | 110654013 |
| 李安之 | 315551115 |
| 陳昱綾 | 315551080 |
| 黃銘宇 | 315551036 |
| 向子聰 | 315551002 |

**Advanced Level Technical Report: Same-Color Block Sorting Without Color Names in the Instruction**

> **Summary.** A Franka arm must put three blocks into the boxes of the same color, while the instruction names no color. We ask whether a policy learns "same color" as a relation that transfers to new colors and to blocks that share a color. Three members ran separate experiment lines, and this report brings their results together. **(A)** Plain ACT and SmolVLA, trained on 120 demonstrations, succeed in 46% and 36% of the in-distribution episodes and in at most 4% once blocks share a color or a block has no box. They move blocks well but choose the wrong box. **(B)** In its own environment, ACT with a learned block-to-box matcher and counterfactual training targets reaches 50/50, 48/50, 50/50 and 50/50 on the four proposal tests, where a plain ACT reaches 39, 34, 0 and 0. **(C)** On line A's tests, a hybrid of SmolVLA, a hand-written RGB matcher and spaced releases reaches 49/50 on each of the four proposal tests, but 0/50 when a block has no box. In both B and C the gain came from how the box choice is represented and trained, not from more demonstrations.

---

## 1. Task Description *(Advanced Level)*

**Motivation.** Sorting instructions usually state a rule ("put each item into the box of the same color") and not the colors. The robot has to read the relation between object and container from the image. In the Entry Level task all blocks go into one box, and shape and color are tied, so a policy can succeed by repeating one trajectory pattern. Here the colors of blocks and boxes change in every episode, so the destination must be decided from color.

**Task** (`HCIS-ToyBlocksColorMatching-SingleArm-v0`). Three blocks (bridge, cylinder, triangle) and three boxes of different colors stand on a table. The text is always "pick up each block and place it into the box of the same color." An episode succeeds when, within 60 s, the center of every block is inside the box of its color, at least 1 cm from the inner walls, above the floor and below the rim. One block in a wrong box fails the episode.

**Scene.** The task runs in Isaac Sim 5.1 with the course's single-arm Franka template, as in the Entry Level. The table, blocks and boxes are our own USD files; none come from the Entry Level. The boxes measure 20 × 14 × 8 cm and stand side by side 35 cm in front of the base. Each block starts within ±5 cm of its reference point. The policy interface is that of the Entry Level: front and wrist RGB (480 × 640), 9 joint values, and an 8-D action at 60 Hz. Training uses red, blue, green, yellow and purple. Orange, cyan, pink, brown and white appear only in tests.

![Figure 1](figures/fig_tests.png)
*Figure 1. One scene of each test of lines A and C (front camera, first frame). The first scene shows the all-bridge blocks of the ablation in Section 4.3.*

**Hypotheses from the proposal.** (H1) Both models learn the matching for training colors, and the best one reaches 50%. (H2) Both drop on new colors, SmolVLA less than ACT because of its pretraining. (H3) If a policy relies on "one block per box", matching drops when blocks share a color.

**Three experiment lines.** Three members worked independently, and the results were combined at the end (Table 1). Lines A and C share the environment, the 120 demonstrations and the tests, so their numbers can be read side by side. Line B has its own implementation of the same task, with other camera views, box positions, demonstrations and test scenes. **Its scores must not be compared directly with those of A and C**, so we report them in their own table, against their own controls.

*Table 1. The three experiment lines.*

| Line | Question | Environment and data | Policies |
|---|---|---|---|
| A (葛岱岩) | What do plain policies learn, and do block shapes matter? | Shared environment, 120 episodes, six tests | ACT, SmolVLA |
| B (向子聰) | Which structure and training make ACT follow the color relation? | Own environment, 180 episodes, four tests | ACT, ACT + BlockMatcher |
| C (陳柏夆) | Can SmolVLA solve the task with an explicit matcher, or with more data? | Line A's environment and tests; 120 episodes, plus 360 of its own | SmolVLA, SmolVLA + RGB matching |

*Table 2. Differences from the proposal.*

| Proposal | What we did |
|---|---|
| 180 episodes in two rounds, compared with each other | A has round 1 only (120). B recorded 180 in one round. C recorded 360 new episodes to study data size. The planned two-round comparison was not made. |
| About 10% keyboard teleoperation | None. B's final script succeeded in every diagnostic episode (16/16), and one strategy avoids conflicting actions for the same image. |
| 90% / 10% training and validation split | A and B train on all episodes and evaluate by rollout. C's hybrid trains on 108 and holds out 12. |
| Four test settings | A and C have six: `unmatched_1` and `unmatched_3` add blocks without a box. B has the four of the proposal. |
| ACT against SmolVLA | Also an all-bridge shape ablation (A) and two ways to make the box choice explicit (B, C). |

## 2. Data Collection *(Advanced Level)*

*Table 3. Demonstrations behind the reported policies. All were recorded by scripted state machines.*

| Dataset | Line | Episodes | Frames (60 fps) | State machine / teleoperation / own method |
|---|---|---:|---:|---|
| Round 1 | A, C | 120 | 193,800 | 100% / 0% / 0% |
| Round 1, all-bridge | A | 120 | 193,800 | 100% / 0% / 0% |
| `matching_v1` | B | 180 | 387,900 | 100% / 0% / 0% |
| Balanced 360 | C | 360 | 581,400 | 100% / 0% / 0% |
| **Total** | | **780** | **1,356,900** | **100% / 0% / 0%** |

Only successful episodes are kept. The state machine always handles bridge, cylinder and triangle in this order, so that one image never has several valid next actions.

**Changes and improvements compared to the Entry Level.**

1. **A color schedule instead of random draws.** Three of five colors give 10 color sets, and each set can be assigned to the three shapes in 6 ways: 60 cases. Round 1 records every case twice, so each color is on each shape 24 times. The planner reads the existing dataset and queues only the missing cases and the least-filled position cells, so an interrupted recording continues where it stopped.
2. **Balance of box positions.** Round 1 draws the box order at random without balancing it, so it covers 106 of the 360 combinations of block colors and box order. B shifts the box colors at each repetition, so every block of a case goes to each box position once. C's 360 episodes contain each combination exactly once.
3. **Recorded labels.** Every episode stores the colors of all blocks and boxes, the start positions and the light. The coverage check, the evaluation log and B's matching loss use them.
4. **Paired ablation data.** The all-bridge set puts a bridge in every slot and replays round 1 episode by episode: colors and light are equal in all 120 episodes, and start positions agree within 1.5 mm. Only the shapes differ.
5. **Cleaner first frames.** The renderer blends successive images, so the first frames after a reset show the previous episode's colors. Line A renders 60 extra times after a reset instead of 5. B reads the colors from step 20 on.

![Figure 2](figures/fig_demo.png)
*Figure 2. Episode 0 of round 1 (front and wrist camera). The state machine places the purple bridge, the yellow cylinder and the red triangle in the boxes of their colors. Every round 1 episode lasts 26.9 s.*

**TODO (manual):** screenshot of round 1 in the LeRobot dataset visualizer (Hugging Face Space `lerobot/visualize_dataset`).

**A limit of all training sets.** The three boxes always have the three block colors. No demonstration shows two blocks with one destination, a box that no block belongs to, or a block without a box. Section 4 shows how much this matters.

## 3. Policy Training *(Advanced Level)*

### 3.1 Plain Policies (Line A)

*Table 4. Training settings of line A. Each policy was trained once on round 1 and once on the all-bridge set, with seed 1000.*

| | ACT | SmolVLA |
|---|---|---|
| Inputs | 2 images, 9 joint values | The same, plus the task text |
| Output | 100-step chunk, all executed | 50-step chunk, all executed |
| Steps / batch size | 200,000 / 8 | 30,000 / 32, fine-tuned from a SmolVLA base |
| Optimizer | AdamW, lr 1e-5, weight decay 1e-4 | AdamW, lr 1e-4, 1,000 warm-up steps, cosine decay |

ACT is the baseline without language; SmolVLA adds vision-language pretraining. Neither uses image augmentation. The text is the same in every episode, so both must find the match in the images, and the comparison is one of whole checkpoints, not of the language input alone.

### 3.2 ACT with a Learned Matcher (Line B)

**Why a new structure.** On a simpler predecessor task (6 colors), a plain ACT solved 12/50 episodes, and the same network with the true target boxes in its input solved 50/50. The gap was the decision "which box", not the motion.

**Architecture.** A *BlockMatcher* looks at the front image at the start of the episode (Figure 3). Six fixed windows give one feature per block and per box. One shared function embeds all six, and each block gets its own softmax over the three boxes. ACT receives these 9 probabilities next to the 9 joint values and is otherwise unchanged. Every block chooses on its own, so two blocks may choose the same box.

![Figure 3](figures/fig_architecture_b.png)
*Figure 3. Line B's policy. Orange: the matcher. Blue: ACT, with 9 more state values.*

**Training.** Matcher and ACT are trained together from scratch for 200k steps (v1): action loss plus cross-entropy of the matching, with recorded colors as labels. In 80% of the samples the whole image gets one random hue, saturation and brightness change. This keeps "same color" intact but makes the identity of a color useless. Inference uses temporal ensembling (k = 0.01).

**Counterfactual targets (v2).** v1 failed when blocks shared a color although its matcher was right (Section 4.4). In the demonstrations the three targets always differ, so ACT never had to learn that each block depends only on its own target. v2 continues v1 for 40k steps and changes only the training: (a) the targets of the blocks not in the hand are often replaced by random boxes; (b) during the carry, the target of the held block is replaced by a random box in half of the samples, with action labels from another demonstration that really goes there. No demonstration was added.

![Figure 4](figures/fig_loss_b.png)
*Figure 4. Training loss in line B (mean of 1,000 steps). v1x continues v1 for the same 40k steps without counterfactual targets.*

Figure 4 repeats an Entry Level lesson: **the loss does not rank the policies.** v1, v2 and the plain ACT end at 0.025 to 0.026. v1x has the lowest loss of all (0.023) and solves no same-color episode, while v2 solves all 100. **TODO:** the loss curves of line A are in a W&B project that we could not open for this report.

### 3.3 SmolVLA with RGB Matching (Line C)

**Hybrid system.** A hand-written front end reads the first front image. It finds blocks and boxes in fixed image regions, normalizes their RGB values and sends each block to the box with the nearest color. SmolVLA is fine-tuned on 108 round 1 episodes (15k steps), with 8 extra state values such as image offset, target box and phase of a fixed pick schedule. It predicts 50 actions every 10 steps and averages the overlaps. Two additions work at inference only:
- **Spaced releases.** When a box is chosen again, the second and third release move by −48 mm and +52 mm along the box.
- **Rejection.** When the nearest color is farther than a threshold (0.242, set on training demonstrations), the gripper stays open for that block.

**Pure SmolVLA controls.** C also trained SmolVLA without any of these aids: a replication of line A's recipe (*Aligned*), short fine-tuning of the vision layers on 120 or 360 episodes (*Vision120*, *Vision360*), joint fine-tuning with more samples from the turn after each grasp (*Turns360*), and the full recipe on the 360 balanced episodes (*Aligned360*).

## 4. Experimental Results *(Advanced Level)*

### 4.1 Data Quality Analysis

We check three STAR-Gen axes [Gao et al., 2026] with the course's ontology-based verifier. The Object Properties axis assumes fixed object colors, so it does not fit this task. We added a **Visual Task Object** axis for the color combinations, with its own ontology terms, SHACL shapes and queries.

*Table 5. Coverage requirements and results. All were fixed before recording.*

| Axis | Requirement | Rationale | Round 1 (A) | `matching_v1` (B) |
|---|---|---|---|---|
| Visual Task Object (new) | ≥ 2 episodes for each of the 60 color-to-shape cases; every block has a box of its color | Shape must not predict color or destination | 60/60 (2 each), met | 60/60 (3 each), met |
| Object Poses | Per block ±5 cm, 3 × 3 cells, ≥ 5 per cell | The range the tests sample | 9/9 per block, met | 9/9 per block, met |
| Image Augmentations | Intensity 4500–5500 in 3 cells, 5300–5900 K in 2 cells, ≥ 2 per cell | The range the tests sample | 6/6, met | 6/6, met |

![Figure 5](figures/fig_coverage.png)
*Figure 5. Coverage of round 1 from `store.py verify`: start positions of the three blocks (at least 5 episodes per cell) and light (at least 2). Every cell is met.*

The all-bridge set meets the same three specs.

**Success within and beyond the coverage.** Positions and light of the tests stay inside the recorded ranges, so only the colors can leave the coverage. All color assignments of the in-distribution test are covered, and none of the other tests are (Table 6).

*Table 6. Success by color coverage. The rows of A pool the recorded results of its six tests; B has four.*

| Policy | Covered colors | Uncovered colors |
|---|---:|---:|
| A: ACT | 23/50 | 18/250 |
| A: SmolVLA | 18/50 | 11/250 |
| B: ACT + matcher, v2 | 50/50 | 148/150 |

**Is the data sufficient?** For grasping and placing, yes: ACT puts 99% of the blocks into a box. For matching, no. Round 1 met every requirement, and still more than half of the covered episodes failed. The spec could not show the cause, because it asked about the cases we had planned and not about the missing ones: shared destinations and distractor boxes. B and C answered this in two ways: B changed the training targets, and C balanced all 360 color and box-order combinations (Section 4.5).

### 4.2 Evaluation Design

*Table 7. The six tests of lines A and C: 50 episodes each, seed 42, 60 s.*

| Test | Blocks | Distractor boxes | Question |
|---|---|---:|---|
| `in_distribution` | 3 different training colors | 0 | Basic ability |
| `ood_color` | 3 different new colors | 0 | Is it a relation or a list of known colors? |
| `same_color_2` | Two blocks share a training color | 1 | Does each block follow its own color? |
| `same_color_1` | All three share a training color | 2 | Extreme case: one box for all |
| `unmatched_1` | 3 training colors, one without a box | 1 | Can it leave a block on the table? |
| `unmatched_3` | 3 training colors, none with a box | 3 | The same for all blocks |

**Rationale.** Only the colors change between tests, so a difference is an effect of the color condition. A scene depends only on test, seed and episode number, so every policy faces the same scenes and can be compared in pairs. Color combinations are spread evenly within a test. A block without a box must end in no box and not be lifted; such an episode is judged only when the 60 s run out. Line B runs the first four tests on its own scenes (there called seen, novel, same2, same1) under the same rules.

**Metrics.** Besides success (with Wilson 95% interval) we report **color matching**, the share of the placed blocks that are in the box of their color (about 33% by chance), and **placement**, the share of the blocks that reach any box. The two separate a wrong decision from a failed grasp. The course's rollout log has no colors, so the evaluation files write an additional log with the outcome of every block. A SHACL check confirms that each log follows the test plan. All 48 logs of line A pass, and their outcomes agree with the course's log in all 2,400 episodes.

### 4.3 Line A: Plain Policies and the Shape Ablation

![Figure 6](figures/fig_success.png)
*Figure 6. Success on the shared tests of lines A and C (50 episodes each, Wilson 95% intervals). Line C's bars are hybrid systems whose box choice is made by a color rule.*

*Table 8. Line A on the task's blocks.*

| Test | ACT: success | Matching | Placement | SmolVLA: success | Matching | Placement |
|---|---:|---:|---:|---:|---:|---:|
| `in_distribution` | **46%** [33, 60] | 61% | 99% | 36% [24, 50] | 65% | 91% |
| `ood_color` | **34%** [22, 48] | 52% | 99% | 16% [8, 29] | 50% | 72% |
| `same_color_2` | 2% [0, 10] | 43% | 99% | 4% [1, 13] | 43% | 96% |
| `same_color_1` | 0% [0, 7] | 32% | 100% | 0% [0, 7] | 31% | 85% |
| `unmatched_1` | 0% [0, 7] | 35% | 100% | 2% [0, 10] | 42% | 93% |
| `unmatched_3` | 0% [0, 7] | – | – | 0% [0, 7] | – | – |

1. **The policies move blocks well; the box choice is the problem.** ACT misses one grasp in 900 blocks. Nearly every failed episode has a block in the wrong box: all 27 for ACT and 29 of 32 for SmolVLA in `in_distribution`.
2. **They learned "one block per box" better than "same color".** In `same_color_1` all blocks belong in one box, yet ACT gets exactly one right in 42 of 50 episodes, with matching at chance (32%). This is the pattern of every demonstration.
3. **A block without a box still goes into a box.** ACT leaves none of them on the table and SmolVLA leaves 8%.
4. **New colors cost SmolVLA more than ACT** (20 points against 12), mainly because it places fewer blocks. The intervals overlap, so 50 episodes do not show which generalizes better.

**All-bridge ablation.** Does a policy lean on the block shapes instead of the colors? We trained both policies on the paired dataset in which all blocks are bridges.

*Table 9. `in_distribution` success and color matching by training and test shapes (exact McNemar test on the paired scenes, each policy on its own training shapes).*

| Policy | Own shapes: mixed → all-bridge | Matching | p | Other shapes: mixed / all-bridge policy |
|---|---|---|---:|---|
| ACT | 46% → 36% | 61% → 58% | 0.23 | 6% / 0% |
| SmolVLA | 36% → 56% | 65% → 74% | 0.06 | 0% / 2% |

- **No measurable effect on matching.** The two policies move in opposite directions and neither change is significant. The all-bridge policies also fail the other tests in the same way (0% to 4%, except 22% and 24% on `ood_color`).
- **Shapes matter for the grasp.** On shapes they were not trained on, all policies fail, because 22% to 78% of the blocks in the slots whose shape changed are never grasped. Even round 1 ACT, which always grasps a bridge in the bridge's slot, misses a bridge in 29 and 33 of 50 cases in the other two slots. Each policy learned one grasp per slot, tied to the shape it saw there.

### 4.4 Line B: ACT with a Matcher and Counterfactual Targets

*Table 10. Line B in its own environment (50 episodes per test, seed 42, Wilson 95% intervals). Matching and placement are in brackets.*

| Policy | seen | novel | same2 | same1 |
|---|---:|---:|---:|---:|
| Plain ACT (control) | 39/50 [65–87%] (85%, 100%) | 34/50 [54–79%] (79%, 100%) | 0/50 (55%, 100%) | 0/50 (40%, 100%) |
| v1: matcher + ACT | 50/50 [93–100%] (100%, 100%) | 49/50 [90–100%] (99%, 100%) | 1/50 (60%, 99%) | 0/50 (48%, 94%) |
| v1x: v1 + 40k steps (control) | – | – | 0/50 (57%, 98%) | 0/50 (50%, 93%) |
| **v2: v1 + 40k steps with counterfactual targets** | **50/50** [93–100%] (100%, 100%) | **48/50** [87–99%] (99%, 99%) | **50/50** [93–100%] (100%, 100%) | **50/50** [93–100%] (100%, 100%) |

- **The matcher fixes the box choice for different colors.** On the same scenes v2 beats the plain ACT by 11 to 0 discordant episodes on seen and 16 to 2 on novel (McNemar p = 0.001 for both). The plain ACT also transfers in part, possibly because both were trained with the hue augmentation; this was not tested.
- **A correct matcher is not enough when blocks share a color.** On same2 and same1 v1's matcher read all 100 scenes correctly, yet v1 solved one. ACT ignored its targets: on same2, 42 of 49 episodes with three placed blocks ended in three different boxes.
- **Counterfactual targets close this gap.** v2 solves all 100 same-color episodes (49 to 0 and 50 to 0 against v1, p < 0.001). v1x, with the same extra steps but normal targets, solves none, so longer training is not the reason.
- **Remaining failures.** v2 failed in exactly the two novel scenes that the matcher misread; both misreadings involve the white block.

![Figure 7a](figures/fig_rollout_same1_b.jpg)
![Figure 7b](figures/fig_rollout_novel_b.jpg)
*Figure 7. Rollouts of line B. (a) One same1 scene, in which every block belongs in the green box: v1 (top) spreads the blocks and times out, v2 (bottom) places all three. (b) v2 on new colors (orange, cyan, brown).*

**Reading these results.** v2 was designed after v1 had failed on the same scenes, so its same-color scores are not a blind test. Changes (a) and (b) were not tested separately. A follow-up (v3), meant to leave a block without a box on the table, failed its development check (0/12): the arm often did not leave its start pose. Frames that say "stay at the start pose" were about 55 times more frequent in its data than frames that start to move.

### 4.5 Line C: SmolVLA with Explicit Matching, and Pure Controls

*Table 11. Line C on line A's tests: successes out of 50. "–": not run or not yet reported.*

| System | in_distr. | ood_color | same_color_2 | same_color_1 | unmatched_1 | unmatched_3 |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid systems** | | | | | | |
| RGB matching | 50 | 50 | 50 | 30 | 0 | – |
| **+ spaced releases** | **49** | **49** | **49** | **49** | 0 | 0 |
| + spaced releases, learned matcher | 49 | 42 | 47 | 49 | 0 | 0 |
| + spaced releases, rejection | 49 | 49 | 49 | 47 | 24 | 39 |
| + spaced releases, rejection, finger mask | 50 | 48 | 49 | 46 | 25 | 38 |
| **Pure SmolVLA** | | | | | | |
| Line A's checkpoint (120 episodes) | 18 | 8 | 2 | 0 | 1 | 0 |
| Aligned (120 episodes, 30k steps) | 19 | – | – | – | – | – |
| Vision120 / Vision360 (+3k steps) | 12 / 10 | – | – | – | – | – |
| Turns360 (+12k steps) | 21 | – | – | – | – | – |
| Aligned360 (360 episodes, 30k steps) | 24 | 10 | 0 | 0 | – | – |

- **Explicit matching solves the box choice; spacing solves the crowded box.** With RGB matching alone, all 20 failures of `same_color_1` were the third block missing the placement rule in a box that already held two. With spaced releases the score rose from 30 to 49. The number of parallel environments also changed between these runs, so the gain is not a clean single-factor effect.
- **A learned color matcher transfers less well.** A small network trained on pairs of training colors drops to 42/50 on new colors. Seven failures are wrong boxes; the matcher sent brown blocks to the orange box.
- **Rejection trades one error for another.** In `unmatched_1` every block without a box stays on the table, but only 69 of the other 100 blocks reach their box, because the policy often fails to grasp after a skipped block. Feeding the policy a typical finger position during the skip (finger mask) did not change this clearly (24 → 25).
- **More balanced data did not clearly help pure SmolVLA.** Aligned360 has the best in-distribution score (24/50, against 19/50 for Aligned), but the paired difference is not significant (14 scenes gained, 9 lost, p = 0.41). It still solves no same-color episode. Covering every box order does not teach a policy to put two blocks into one box.

**Reading these results.** The hybrid scores measure the whole system. The color rule chooses the box, so they do not show that SmolVLA learned the relation. The fixed image regions and the pick schedule tie the system to this scene. The same 50 scenes per test guided the design, so 98% is a development result, not a blind one.

### 4.6 What the Three Lines Show Together

1. **The same failure appears in two environments and two architectures.** Plain ACT (A, B) and SmolVLA (A, C) grasp and place, but solve at most 2 of 50 episodes when blocks share a color.
2. **Both successful systems decide per block and make the decision explicit.** B learns this decision and C writes it by hand. B also shows that the action policy must be trained to obey it.
3. **Blocks without a box remain open.** Only C's rejection solves part of these tests.

**Effectiveness of the verification tools.** The tools worked well for what we could specify. The new color axis guaranteed a balanced dataset, the planner used the same counts to decide what to record next, and `compare` separated covered from uncovered colors. The check also has a clear limit: round 1 met every requirement after one round, so verification alone gave no reason to change the data. The evidence for the next step came from rollouts with separate matching and placement metrics. C's iteration from 120 to 360 episodes raised box-order coverage from 106/360 to 360/360 and success only from 19 to 24 of 50. **Coverage was necessary but not sufficient**, as in the Entry Level.

## 5. Discussion *(Advanced Level)*

*Table 12. The hypotheses of the proposal.*

| Hypothesis | Outcome |
|---|---|
| H1: the best model reaches 50% on training colors | Not with plain policies on round 1 (46% and 36%). Reached with an explicit matcher (B 50/50, C 49/50). B's plain ACT reached 39/50 in its own environment. |
| H2: SmolVLA drops less than ACT on new colors | Not supported: 20 points against 12 in line A, with overlapping intervals. |
| H3: with "one block per box", matching drops when blocks share a color | Supported in A and B: matching falls to 31–60%, and blocks spread over different boxes. |

**Lessons learned.**
1. **A policy learns the regularity of the data, not the rule in the instruction.** "One block per box" explained every demonstration as well as "same color", and the policies followed the simpler pattern.
2. **Separate the decision from the motion.** Success alone would have suggested poor manipulation. Matching and placement showed at once that the box choice was at fault.
3. **A policy can ignore a correct input that the demonstrations never made necessary.** Breaking the correlation during training took B from 1/50 and 0/50 to 50/50 on both same-color tests without a new demonstration.
4. **Coverage specs should also list what the data never shows.** A requirement for shared destinations and distractor boxes would have exposed the gap before training.

**Challenges.** Rendered images mix two episodes for a short time after a reset, which matters in a task about color. B's matcher can confuse colors that differ mainly in brightness, such as brown and orange, when it has little data, and C's learned matcher did so too. The lines grew separately, so environments, episode counts and inference settings differ, and B cannot be ranked against C.

**Limitations.**
- Every policy has one training seed and 50 episodes per test. An interval spans about 25 points near 40% success.
- The training data has neither shared colors nor distractor boxes, so the tests with both cannot tell the two effects apart.
- In line A the outcome "left on the table" does not record whether the block was ever lifted.
- B and C rely on a fixed camera and fixed box positions. Everything was tested only in simulation.

**Future work.** Test B's method on the shared environment and C's hybrid on fresh seeds. Record demonstrations with shared colors, distractors and blocks without a box; line C has designed a first pilot with 24 shared-color demonstrations, without results yet. Replace the fixed windows with learned object localization.

## 6. Work Distribution *(Advanced Level)*

**Strategy.** Three members each ran one experiment line from data to evaluation, and the results were combined in this report. Lines A and C shared the environment, dataset and tests; line B was developed on its own.

*Table 13. Member roles and contributions. Percentages must sum to 100%.*

| Member | Responsibilities in the Advanced Level | Contribution |
|---|---|---|
| 葛岱岩 (GitHub `DerekKO226`) | Line A: shared environment, color planner and state machine, round 1 and all-bridge datasets, color axis of the verifier, six evaluation tests and their metrics, ACT and SmolVLA baselines, shape ablation; report | **TODO**% |
| 向子聰 (GitHub `remww`, Eric) | Line B: own environment and 180 demonstrations, BlockMatcher, counterfactual targets, controls and failure analysis | **TODO**% |
| 陳柏夆 (GitHub `daniel1688tw`) | Line C: RGB matching, spaced releases, rejection, 360 balanced demonstrations, pure SmolVLA controls | **TODO**% |
| 簡惟捷 (GitHub `mumi5487`, Jackson) | **TODO** | **TODO**% |
| 李安之 (GitHub `ajcc3623`) | **TODO** | **TODO**% |
| 陳昱綾 (GitHub `yulinglingling`) | **TODO** | **TODO**% |
| 黃銘宇 (GitHub `freddy645645`) | **TODO** | **TODO**% |

## 7. Resources *(Advanced Level)*

| Line | Datasets | Checkpoints | Code and records |
|---|---|---|---|
| A | [round 1](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01), [all-bridge](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge) | ACT: [round 1](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01) (`e25af97`), [all-bridge](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01-all-bridge) (`599d74e`). SmolVLA: [round 1](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01) (`e50c231`), [all-bridge](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01-all-bridge) (`79e7788`) | branch `feat/all-bridge-ablation` |
| B | [matching_v1](https://huggingface.co/datasets/Eric-Hong/toyblocks-color-matching-v1) (`a9c7f39`) | [**act_cm_match_v2**](https://huggingface.co/Eric-Hong/act-toyblocks-color-matching) (`8cfc643`) | branch `ACT_Eric` |
| C | round 1; balanced 360: **TODO** (not published) | hybrid and Aligned360: **TODO** (not published) | branch `smolVLA_advance` |

**Repository:** https://github.com/DerekKO226/physical-ai26-course-project-advanced-level. It runs on top of the [course project](https://github.com/DerekKO226/physical-ai26-course-project).

## References

1. J. Gao et al. *A Taxonomy for Evaluating Generalist Robot Manipulation Policies (STAR-Gen).* IEEE RA-L 2026.
2. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT).* RSS 2023.
3. M. Shukor et al. *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.* arXiv:2506.01844, 2025.
4. R. Cadene et al. *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch.* 2024.

## Appendix A. Reproducibility Checklist

| Item | Line A | Line B | Line C |
|---|---|---|---|
| Software | Isaac Sim 5.1, LeRobot 0.4.4 | Isaac Sim 5.1, LeRobot 0.4.4, PyTorch 2.7.0 | Course project `60e3e6e` |
| GPU | Rollouts: RTX 4090. Training: **TODO** | RTX 5070 Ti 16 GB | **TODO**; Aligned360 trained in 3 h 3 min |
| Code read for this report | `cbb2b44` | `715fa2f` | `667fb07` |
| Training seed | 1000 | 1000 | **TODO** |
| Evaluation | seed 42, 50 episodes, 10 envs | seed 42, 50 episodes, 4 envs | seed 42, 50 episodes, 10 envs (RGB matching alone: 1 env in the four proposal tests) |
| Instructions and full results | `docs/evaluation.md`, `docs/model_evaluation.md` | `notes/act/REPRODUCE_advanced.md`, `notes/act/report_draft.md` | `docs/smolvla_schedule.md`, `report.md` |
