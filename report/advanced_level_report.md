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

> **Summary.** A Franka arm must put three blocks into the boxes of the same color, while the instruction names no color. We ask whether a policy learns "same color" as a relation that transfers to new colors and to blocks that share a color. Three members ran separate experiment lines, and this report brings their results together. **(A)** Plain ACT and SmolVLA, trained on 120 demonstrations, succeed in 46% and 36% of the in-distribution episodes. With 360 demonstrations and three times the steps, SmolVLA reaches 82% and ACT stays at 48%. Both still solve at most 4% once blocks share a color or a block has no box: they move blocks well but choose the wrong box. **(B)** In its own environment, ACT with a learned block-to-box matcher and counterfactual training targets reaches 50/50, 48/50, 50/50 and 50/50 on the four proposal tests, where a plain ACT reaches 39, 34, 0 and 0. It also solves all 200 episodes on new scenes, but none when a block has no box. **(C)** On line A's tests, a hybrid of SmolVLA, a hand-written RGB matcher and spaced releases reaches 49/50 on each of the four proposal tests, but 0/50 when a block has no box. More demonstrations helped on the kind of scene they show. Shared colors were solved only by changing how the box choice is represented and trained.

---

## 1. Task Description *(Advanced Level)*

**Motivation.** Sorting instructions usually state a rule ("put each item into the box of the same color") and not the colors. The robot has to read the relation between object and container from the image. In the Entry Level task all blocks go into one box, and shape and color are tied, so a policy can succeed by repeating one trajectory pattern. Here the colors of blocks and boxes change in every episode, so the destination must be decided from color.

**Task** (`HCIS-ToyBlocksColorMatching-SingleArm-v0`). Three blocks (bridge, cylinder, triangle) and three boxes of different colors stand on a table. The text is always "pick up each block and place it into the box of the same color." An episode succeeds when, within 60 s, the center of every block is inside the box of its color, at least 1 cm from the inner walls, above the floor and below the rim. One block in a wrong box fails the episode.

**Scene.** The task runs in Isaac Sim 5.1 with the course's single-arm Franka template, as in the Entry Level. The table, blocks and boxes are our own USD files; none come from the Entry Level. The boxes measure 20 × 14 × 8 cm and stand side by side 35 cm in front of the base. Each block starts within ±5 cm of its reference point. The policy interface is that of the Entry Level: front and wrist RGB (480 × 640), 9 joint values, and an 8-D action at 60 Hz. Training uses red, blue, green, yellow and purple. Orange, cyan, pink, brown and white appear only in tests (Figure 1).

![Figure 1](figures/fig_tests.png)
*Figure 1. One scene of each test of lines A and C (front camera, first frame). The first scene shows the all-bridge blocks of the ablation in Section 4.3.*

**Hypotheses from the proposal.** (H1) Both models learn the matching for training colors, and the best one reaches 50%. (H2) Both drop on new colors, SmolVLA less than ACT because of its pretraining. (H3) If a policy relies on "one block per box", matching drops when blocks share a color.

**Three experiment lines.** Three members worked independently, and the results were combined at the end (Table 1). Lines A and C share the environment, the 120 demonstrations of round 1 and the tests, so their numbers can be read side by side. Line B has its own implementation of the same task, with other camera views, box positions, demonstrations and test scenes. **Its scores must not be compared directly with those of A and C**, so we report them in their own table, against their own controls. Table 2 lists what differs from the proposal.

*Table 1. The three experiment lines.*

| Line | Question | Environment and data | Policies |
|---|---|---|---|
| A (葛岱岩) | What do plain policies learn, do block shapes matter, and does more data help? | Shared environment, 120 and 360 episodes, six tests | ACT, SmolVLA |
| B (向子聰) | Which structure and training make ACT follow the color relation? | Own environment, 180 episodes, six tests | ACT, ACT + BlockMatcher |
| C (陳柏夆) | Can SmolVLA solve the task with an explicit matcher, or with other demonstrations? | Line A's environment and tests; 120 episodes, plus 360 and 24 of its own | SmolVLA, SmolVLA + RGB matching |

*Table 2. Differences from the proposal.*

| Proposal | What we did |
|---|---|
| 180 episodes in two rounds, compared with each other | A recorded 120 episodes, then 240 more, and compares policies trained on 120 and on all 360. B recorded 180 in one round. C recorded 360 episodes of its own. |
| About 10% keyboard teleoperation | None. B's final script succeeded in every diagnostic episode (16/16), and one strategy avoids conflicting actions for the same image. |
| 90% / 10% training and validation split | A and B train on all episodes and evaluate by rollout. C's hybrid trains on 108 and holds out 12. |
| Four test settings | Six: `unmatched_1` and `unmatched_3` add blocks without a box. B ran these two only for its main model. |
| ACT against SmolVLA | Also an all-bridge shape ablation (A) and two ways to make the box choice explicit (B, C). |

## 2. Data Collection *(Advanced Level)*

*Table 3. Demonstrations behind the reported policies. All were recorded by scripted state machines.*

| Dataset | Line | Episodes | Frames (60 fps) | State machine / teleoperation / own method |
|---|---|---:|---:|---|
| Round 1 | A, C | 120 | 193,800 | 100% / 0% / 0% |
| Round 2 (version 2 = rounds 1 + 2, 360 episodes) | A | 240 | 387,600 | 100% / 0% / 0% |
| Round 1, all-bridge | A | 120 | 193,800 | 100% / 0% / 0% |
| `matching_v1` | B | 180 | 387,900 | 100% / 0% / 0% |
| Balanced 360 | C | 360 | 581,400 | 100% / 0% / 0% |
| Repeated24 (shared colors) | C | 24 | 38,760 | 100% / 0% / 0% |
| **Total** | | **1,044** | **1,783,260** | **100% / 0% / 0%** |

Table 3 lists the datasets. Only successful episodes are kept. The state machine (Figure 2) always handles bridge, cylinder and triangle in this order, so that one image never has several valid next actions.

**Changes and improvements compared to the Entry Level.**

1. **A color schedule instead of random draws.** Three of five colors give 10 color sets, and each set can be assigned to the three shapes in 6 ways: 60 cases. Round 1 records every case twice, so each color is on each shape 24 times. The planner reads the existing dataset and queues only the missing cases and the least-filled position cells, so an interrupted recording continues where it stopped.
2. **Balance of box positions.** Round 1 draws the box order at random, so it covers 106 of the 360 combinations of block colors and box order. Round 2 records the missing orders first, and version 2 covers 346. B shifts the box colors at each repetition, so every block of a case goes to each box position once. C's 360 episodes contain each combination exactly once.
3. **Recorded labels.** Every episode stores the colors of all blocks and boxes, the start positions and the light. The coverage check, the evaluation log and B's matching loss use them.
4. **Paired ablation data.** The all-bridge set puts a bridge in every slot and replays round 1 episode by episode: colors and light are equal in all 120 episodes, and start positions agree within 1.5 mm. Only the shapes differ.
5. **Cleaner first frames.** The renderer blends successive images, so the first frames after a reset show the previous episode's colors. Line A renders 60 extra times after a reset instead of 5. B reads the colors from step 20 on.

![Figure 2](figures/fig_demo.png)
*Figure 2. Episode 0 of round 1 (front and wrist camera). The state machine places the purple bridge, the yellow cylinder and the red triangle in the boxes of their colors. Every round 1 episode lasts 26.9 s.*

![Figure 3](figures/advanced_wrist_front.png)
*Figure 3. The same episode in the LeRobot dataset visualizer: wrist and front camera at t ≈ 8.9 s, just after the purple bridge is released in the purple box.*

Figure 3 shows the published dataset in the official viewer (Hugging Face Space `lerobot/visualize_dataset`).

**A limit of the training sets.** The three boxes always have the three block colors. Except for C's 24 extra episodes, no demonstration shows two blocks with one destination or a box that no block belongs to, and none shows a block without a box. Section 4 shows how much this matters.

## 3. Policy Training *(Advanced Level)*

### 3.1 Plain Policies (Line A)

*Table 4. Training settings of line A. Each policy was trained on round 1, on the all-bridge set and on version 2, once each, with seed 1000.*

| | ACT | SmolVLA |
|---|---|---|
| Inputs | 2 images, 9 joint values | The same, plus the task text |
| Output | 100-step chunk, all executed | 50-step chunk, all executed |
| Steps / batch size | 200,000 / 8 | 30,000 / 32, fine-tuned from `smolvla_base`, vision encoder frozen |
| Steps on version 2 | 600,000 | 90,000 |
| Optimizer | AdamW, lr 1e-5, weight decay 1e-4 | AdamW, lr 1e-4, 1,000 warm-up steps, cosine decay |

Table 4 gives the settings. ACT is the baseline without language; SmolVLA adds vision-language pretraining. Neither uses image augmentation. Version 2 has three times the frames, so three times the steps keep the number of epochs (about 8.3 for ACT and 5.0 for SmolVLA). The text is the same in every episode, so both must find the match in the images, and the comparison is one of whole checkpoints, not of the language input alone.

![Figure 4](figures/fig_loss_a.png)
*Figure 4. Training loss of line A (mean of 1,000 steps). The two panels use different loss functions, so their values cannot be compared.*

In Figure 4, the loss on 360 episodes is higher at the same step, after fewer passes over the data, and ends lower only after the extra steps. The last logged loss falls from 0.0179 to 0.0114 for ACT and from 0.0018 to 0.0010 for SmolVLA. The two all-bridge runs end close to round 1 (0.0167 and 0.0015).

### 3.2 ACT with a Learned Matcher (Line B)

**Why a new structure.** On a simpler predecessor task (6 colors), a plain ACT solved 12/50 episodes, and the same network with the true target boxes in its input solved 50/50. The gap was the decision "which box", not the motion.

**Architecture.** A *BlockMatcher* looks at the front image at the start of the episode (Figure 5). Six fixed windows give one feature per block and per box. One shared function embeds all six, and each block gets its own softmax over the three boxes. ACT receives these 9 probabilities next to the 9 joint values and is otherwise unchanged. Every block chooses on its own, so two blocks may choose the same box.

![Figure 5](figures/fig_architecture_b.png)
*Figure 5. Line B's policy. Orange: the matcher. Blue: ACT, with 9 more state values.*

**Training.** Matcher and ACT are trained together from scratch for 200k steps (v1): action loss plus cross-entropy of the matching, with recorded colors as labels. In 80% of the samples the whole image gets one random hue, saturation and brightness change. This keeps "same color" intact but makes the identity of a color useless. Inference uses temporal ensembling (k = 0.01).

**Counterfactual targets (v2).** v1 failed when blocks shared a color although its matcher was right (Section 4.4). In the demonstrations the three targets always differ, so ACT never had to learn that each block depends only on its own target. v2 continues v1 for 40k steps and changes only the training: (a) the targets of the blocks not in the hand are often replaced by random boxes; (b) during the carry, the target of the held block is replaced by a random box in half of the samples, with action labels from another demonstration that really goes there. No demonstration was added.

![Figure 6](figures/fig_loss_b.png)
*Figure 6. Training loss in line B (mean of 1,000 steps). v1x continues v1 for the same 40k steps without counterfactual targets.*

Figure 6 repeats an Entry Level lesson: **the loss does not rank the policies.** v1, v2 and the plain ACT end at 0.025 to 0.026. v1x has the lowest loss of all (0.023) and solves no same-color episode, while v2 solves all 100 of seed 42. Line A shows the same (Figure 4): version 2 lowers the loss of both policies, but only SmolVLA matches colors better in distribution.

### 3.3 SmolVLA with RGB Matching (Line C)

**Hybrid system.** A hand-written front end reads the first front image. It finds blocks and boxes in fixed image regions, normalizes their RGB values and sends each block to the box with the nearest color. SmolVLA is fine-tuned on 108 round 1 episodes (15k steps), with 8 extra state values such as image offset, target box and phase of a fixed pick schedule. It predicts 50 actions every 10 steps and averages the overlaps. Two additions work at inference only:
- **Spaced releases.** When a box is chosen again, the second and third release move by −48 mm and +52 mm along the box.
- **Rejection.** When the nearest color is farther than a threshold (0.242, set on training demonstrations), the gripper stays open for that block.

**Pure SmolVLA controls.** C also trained SmolVLA without any of these aids: a replication of line A's recipe (*Aligned*), short fine-tuning of the vision layers on 120 or 360 episodes (*Vision120*, *Vision360*), joint fine-tuning with more samples from the turn after each grasp (*Turns360*), and the full recipe on the 360 balanced episodes (*Aligned360*). *Repeated24* continues Aligned360 for 3k steps on 24 new demonstrations, 12 with two and 12 with three blocks of one color.

## 4. Experimental Results *(Advanced Level)*

### 4.1 Data Quality Analysis

We check three STAR-Gen axes [Gao et al., 2026] with the course's ontology-based verifier. The Object Properties axis assumes fixed object colors, so it does not fit this task. We added a **Visual Task Object** axis for the color combinations, with its own ontology terms, SHACL shapes and queries. Table 5 and Figure 7 show that round 1 meets every requirement.

*Table 5. Coverage requirements and results. All were fixed before recording.*

| Axis | Requirement | Rationale | Round 1 (A) | `matching_v1` (B) |
|---|---|---|---|---|
| Visual Task Object (new) | ≥ 2 episodes for each of the 60 color-to-shape cases; every block has a box of its color | Shape must not predict color or destination | 60/60 (2 each), met | 60/60 (3 each), met |
| Object Poses | Per block ±5 cm, 3 × 3 cells, ≥ 5 per cell | The range the tests sample | 9/9 per block, met | 9/9 per block, met |
| Image Augmentations | Intensity 4500–5500 in 3 cells, 5300–5900 K in 2 cells, ≥ 2 per cell | The range the tests sample | 6/6, met | 6/6, met |

![Figure 7](figures/fig_coverage.png)
*Figure 7. Coverage of round 1 from `store.py verify`: start positions of the three blocks (at least 5 episodes per cell) and light (at least 2). Every cell is met.*

The all-bridge set meets the same three specs.

**Success within and beyond the coverage.** Positions and light of the tests stay inside the recorded ranges, so only the colors can leave the coverage. All color assignments of the in-distribution test are covered, and none of the other tests are (Table 6).

*Table 6. Success by color coverage, pooled over the six tests of seed 42.*

| Policy | Covered colors | Uncovered colors |
|---|---:|---:|
| A: ACT, round 1 → version 2 | 23/50 → 24/50 | 18/250 → 25/250 |
| A: SmolVLA, round 1 → version 2 | 18/50 → 41/50 | 11/250 → 15/250 |
| B: ACT + matcher, v2 | 50/50 | 148/250 |
| C: Aligned360 (pure SmolVLA) | 24/50 | 11/250 |

**Is the data sufficient?** For grasping and placing, yes: ACT puts 99% of the blocks into a box. For matching, round 1 was not: it met every requirement, and still more than half of the covered episodes failed. Round 2 was enough for SmolVLA on covered colors (82%) but not for ACT (48%), and it did not help with shared colors. The spec could not show this gap, because it asked about the cases we had planned and not about the missing ones: shared destinations and distractor boxes.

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

**Rationale.** Only the colors change between the tests of Table 7, so a difference is an effect of the color condition. A scene depends only on test, seed and episode number, so every policy faces the same scenes and can be compared in pairs. Color combinations are spread evenly within a test. A block without a box must end in no box and not be lifted; such an episode is judged only when the 60 s run out. Line B runs the tests on its own scenes under the same rules and calls the first four seen, novel, same2 and same1.

**Metrics.** Besides success (with Wilson 95% interval) we report **color matching**, the share of the placed blocks that are in the box of their color (about 33% by chance), and **placement**, the share of the blocks that reach any box. The two separate a wrong decision from a failed grasp. The course's rollout log has no colors, so the evaluation files write an additional log with the outcome of every block. A SHACL check confirms that each log follows the test plan. All logs of line A pass.

### 4.3 Line A: Plain Policies, More Data and the Shape Ablation

![Figure 8](figures/fig_success.png)
*Figure 8. Success on the shared tests of lines A and C (50 episodes each, Wilson 95% intervals). Line C's bars are hybrid systems whose box choice is made by a color rule.*

*Table 8. Line A on the task's blocks, trained on round 1 (120 episodes) or version 2 (360): success [Wilson 95% interval] (color matching, placement), in %.*

| Test | ACT, 120 | ACT, 360 | SmolVLA, 120 | SmolVLA, 360 |
|---|---:|---:|---:|---:|
| `in_distribution` | 46 [33, 60] (61, 99) | 48 [35, 62] (61, 100) | 36 [24, 50] (65, 91) | **82** [69, 90] (88, 99) |
| `ood_color` | 34 [22, 48] (52, 99) | **50** [37, 63] (66, 99) | 16 [8, 29] (50, 72) | 30 [19, 44] (63, 88) |
| `same_color_2` | 2 [0, 10] (43, 99) | 0 [0, 7] (45, 99) | 4 [1, 13] (43, 96) | 0 [0, 7] (55, 99) |
| `same_color_1` | 0 [0, 7] (32, 100) | 0 [0, 7] (33, 99) | 0 [0, 7] (31, 85) | 0 [0, 7] (36, 96) |
| `unmatched_1` | 0 [0, 7] (35, 100) | 0 [0, 7] (39, 98) | 2 [0, 10] (42, 93) | 0 [0, 7] (45, 96) |
| `unmatched_3` | 0 [0, 7] | 0 [0, 7] | 0 [0, 7] | 0 [0, 7] |

Figure 8 and Table 8 show the results.

1. **The policies move blocks well; the box choice is the problem.** Round 1 ACT misses one grasp in 900 blocks. Nearly every failed episode has a block in the wrong box: all 27 for ACT and 29 of 32 for SmolVLA in `in_distribution`. With version 2, this holds for every failed episode of all six tests except 2 grasp failures of SmolVLA on new colors.
2. **More data and training help SmolVLA on the demonstrated kind of scene.** On the paired `in_distribution` scenes, version 2 SmolVLA gains 26 and loses 3 (exact McNemar p < 0.001). Its color matching rises from 65% to 88%, with at least 86% for each training color. ACT gains 12 and loses 11 (p = 1), and its matching stays at 61%: of its 26 failed episodes, 12 swap two blocks and 10 shift all three. Episodes and steps grew together, so their effects are not separated.
3. **They learned "one block per box" better than "same color".** No policy solves more than 2 of 50 same-color episodes, with either dataset. In `same_color_1` all blocks belong in one box, yet with version 2 they end in three different boxes in 43 (ACT) and 32 (SmolVLA) of 50 episodes. In `same_color_2` this happens in 41 and 37 of 50.
4. **A block without a box still goes into a box.** In `unmatched_1` the policies leave at most 8% of these blocks on the table.
5. **New colors cost SmolVLA more than ACT.** The drop is 20 points against 12 with round 1. With version 2, SmolVLA drops 52 points and ACT does not drop (48% and 50%). Version 2 SmolVLA misses 18 of 150 blocks in `ood_color` and matches white at chance level (36%). Both policies score higher there than with round 1, but 50 episodes do not show a real gain (ACT p = 0.19, SmolVLA p = 0.14), nor a clear difference between the two (17 scenes for ACT, 7 for SmolVLA, p = 0.06).

**All-bridge ablation.** Does a policy lean on the block shapes instead of the colors? We trained both policies on the dataset paired with round 1, in which all blocks are bridges (Table 9).

*Table 9. `in_distribution` success and color matching by training and test shapes (exact McNemar test on the paired scenes, each policy on its own training shapes).*

| Policy | Own shapes: mixed → all-bridge | Matching | p | Other shapes: mixed / all-bridge policy |
|---|---|---|---:|---|
| ACT | 46% → 36% | 61% → 58% | 0.23 | 6% / 0% |
| SmolVLA | 36% → 56% | 65% → 74% | 0.06 | 0% / 2% |

- **No measurable effect on matching.** The two policies move in opposite directions and neither change is significant. The all-bridge policies also fail the other tests in the same way (0% to 4%, except 22% and 24% on `ood_color`).
- **Shapes matter for the grasp.** On shapes they were not trained on, all policies fail, because 22% to 78% of the blocks in the slots whose shape changed are never grasped. Even round 1 ACT, which always grasps a bridge in the bridge's slot, misses a bridge in 29 and 33 of 50 cases in the other two slots. Each policy learned one grasp per slot, tied to the shape it saw there.

### 4.4 Line B: ACT with a Matcher and Counterfactual Targets

*Table 10. Line B in its own environment (50 episodes per test, seed 42 unless stated, Wilson 95% intervals). Matching and placement are in brackets.*

| Policy | seen | novel | same2 | same1 |
|---|---:|---:|---:|---:|
| Plain ACT (control) | 39/50 [65–87%] (85%, 100%) | 34/50 [54–79%] (79%, 100%) | 0/50 (55%, 100%) | 0/50 (40%, 100%) |
| v1: matcher + ACT | 50/50 [93–100%] (100%, 100%) | 49/50 [90–100%] (99%, 100%) | 1/50 (60%, 99%) | 0/50 (48%, 94%) |
| v1x: v1 + 40k steps (control) | – | – | 0/50 (57%, 98%) | 0/50 (50%, 93%) |
| **v2: v1 + 40k steps with counterfactual targets** | **50/50** [93–100%] (100%, 100%) | **48/50** [87–99%] (99%, 99%) | **50/50** [93–100%] (100%, 100%) | **50/50** [93–100%] (100%, 100%) |
| v2 on new scenes (seed 123) | 50/50 [93–100%] (100%, 100%) | 50/50 [93–100%] (100%, 100%) | 50/50 [93–100%] (100%, 100%) | 50/50 [93–100%] (100%, 100%) |

- **The matcher fixes the box choice for different colors** (Table 10). On the same scenes v2 beats the plain ACT by 11 to 0 discordant episodes on seen and 16 to 2 on novel (McNemar p = 0.001 for both). The plain ACT also transfers in part, possibly because both were trained with the hue augmentation; this was not tested.
- **A correct matcher is not enough when blocks share a color.** On same2 and same1 v1's matcher read all 100 scenes correctly, yet v1 solved one (Figure 9a). ACT ignored its targets: on same2, 42 of 49 episodes with three placed blocks ended in three different boxes.
- **Counterfactual targets close this gap.** v2 solves all 100 same-color episodes (49 to 0 and 50 to 0 against v1, p < 0.001). v1x, with the same extra steps but normal targets, solves none, so longer training is not the reason.
- **It holds on new scenes.** On seed 123, which was not used in development, v2 solves all 200 episodes. On seed 42 it fails in exactly the two novel scenes that the matcher misreads; both misreadings involve the white block.
- **v2 cannot leave a block on the table.** On B's versions of `unmatched_1` and `unmatched_3` it scores 0/50 and 0/50. All 200 blocks without a box were put into one, often of a similar color (yellow to red, green to yellow). The matcher must choose one of three boxes, and its confidence stays high for these blocks (median 0.95 and 0.997).

![Figure 9a](figures/fig_rollout_same1_b.jpg)
![Figure 9b](figures/fig_rollout_novel_b.jpg)
*Figure 9. Rollouts of line B. (a) One same1 scene, in which every block belongs in the green box: v1 (top) spreads the blocks and times out, v2 (bottom) places all three. (b) v2 on new colors (orange, cyan, brown).*

**Reading these results.** v2 was designed after v1 had failed on the same seed 42 scenes, so those same-color scores are not a blind test; the seed 123 scores are on scenes that were never used. Changes (a) and (b) were not tested separately. Two follow-ups meant to leave a block without a box on the table, v3 and v3b, failed their development checks. They added 96 demonstrations that skip such blocks, and the arm then mostly stayed still at its start pose. In v3's data, frames that stay there were about 55 times more frequent than frames that start to move. v3b removed most of them and still stayed still in most episodes. This work stopped for lack of time.

### 4.5 Line C: SmolVLA with Explicit Matching, and Pure Controls

*Table 11. Line C on line A's tests: successes out of 50. "–": not run.*

| System | in_distr. | ood_color | same_color_2 | same_color_1 | unmatched_1 | unmatched_3 |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid systems** | | | | | | |
| RGB matching | 50 | 50 | 50 | 30 | 0 | – |
| **+ spaced releases** | **49** | **49** | **49** | **49** | 0 | 0 |
| + spaced releases, learned matcher | 49 | 42 | 47 | 49 | 0 | 0 |
| + spaced releases, rejection | 49 | 49 | 49 | 47 | 24 | 39 |
| + spaced releases, rejection, finger mask | 50 | 48 | 49 | 46 | 25 | 38 |
| **Pure SmolVLA** | | | | | | |
| Line A's checkpoint (120 episodes, 30k steps) | 18 | 8 | 2 | 0 | 1 | 0 |
| Aligned (120 episodes, 30k steps) | 19 | – | – | – | – | – |
| Vision120 / Vision360 (+3k steps) | 12 / 10 | – | – | – | – | – |
| Turns360 (+12k steps) | 21 | 9 | 1 | 0 | 1 | 1 |
| Aligned360 (360 episodes, 30k steps) | 24 | 10 | 0 | 0 | 1 | 0 |
| Repeated24 (Aligned360 + 24 shared-color episodes, +3k steps) | 2 | – | 1 | 1 | – | – |

- **Explicit matching solves the box choice; spacing solves the crowded box** (Table 11). With RGB matching alone, all 20 failures of `same_color_1` were the third block missing the placement rule in a box that already held two. With spaced releases the score rose from 30 to 49. The number of parallel environments also changed between these runs, so the gain is not a clean single-factor effect.
- **A learned color matcher transfers less well.** A small network trained on pairs of training colors drops to 42/50 on new colors. Seven failures are wrong boxes; the matcher sent brown blocks to the orange box.
- **Rejection trades one error for another.** In `unmatched_1` every block without a box stays on the table, but only 69 of the other 100 blocks reach their box, because the policy often fails to grasp after a skipped block. Feeding the policy a typical finger position during the skip (finger mask) did not change this clearly (24 → 25).
- **Balanced data alone did not clearly help pure SmolVLA.** Aligned360 scores 24/50 in distribution against 19/50 for Aligned, not a significant paired difference (14 scenes gained, 9 lost, p = 0.41). Line A's version 2 SmolVLA has a similar 360 episodes but 90k steps instead of 30k, and it gains 18 of these scenes and loses 1 (p < 0.001). This points to the longer training, although the two datasets are not identical.
- **Sharing a box is the hard part.** In `same_color_2`, Aligned360 places 30 of the 50 blocks that have a box to themselves correctly, but only 37 of the 100 that must share one.
- **A few shared-color demonstrations did not fix this and harmed the rest.** Repeated24 solves one episode in each same-color test, while its correct blocks there fall from 120 to 93 of 300. In distribution it drops from 24 to 2 of 50 (none gained, 22 lost, p < 0.001). The fine-tuning contained no three-color demonstrations, so this looks like forgetting; the data mix, learning rate and steps were not tested separately.

**Reading these results.** The hybrid scores measure the whole system. The color rule chooses the box, so they do not show that SmolVLA learned the relation. The fixed image regions and the pick schedule tie the system to this scene. The same 50 scenes per test guided the design, so 98% is a development result, not a blind one.

### 4.6 What the Three Lines Show Together

1. **The same failure appears in two environments and two architectures.** Plain ACT (A, B) and SmolVLA (A, C) grasp and place, but solve at most 2 of 50 episodes when blocks share a color. Neither 360 three-color demonstrations nor 24 shared-color ones changed this.
2. **Both successful systems decide per block and make the decision explicit.** B learns this decision and C writes it by hand. B also shows that the action policy must be trained to obey it.
3. **Blocks without a box remain open.** Plain policies solve at most 1 of 50, and B's v2 and C's hybrid without rejection solve none. Only C's rejection solves part of these tests.

**Effectiveness of the verification tools.** The tools worked well for what we could specify. The new color axis guaranteed a balanced dataset, the planner used the same counts to decide what to record next, and `compare` separated covered from uncovered colors. The check also has a clear limit: round 1 met every requirement after one round, so verification alone gave no reason to change the data. The evidence for the next step came from rollouts with separate matching and placement metrics. A and C both went from 120 to 360 episodes and raised box-order coverage from 106 to 346 and 360 of 360. Success in distribution rose from 18 to 41 of 50 for A's SmolVLA with longer training, but only from 23 to 24 for ACT and from 19 to 24 for C's SmolVLA. **Coverage was necessary but not sufficient**, as in the Entry Level.

## 5. Discussion *(Advanced Level)*

Table 12 returns to the hypotheses of Section 1.

*Table 12. The hypotheses of the proposal.*

| Hypothesis | Outcome |
|---|---|
| H1: the best model reaches 50% on training colors | Not with 120 episodes (46% and 36%). Reached by plain SmolVLA with 360 episodes and longer training (82%), and by an explicit matcher (B 50/50, C 49/50). |
| H2: SmolVLA drops less than ACT on new colors | Not supported. SmolVLA drops more: 20 points against 12 with 120 episodes, 52 against none with 360. |
| H3: with "one block per box", matching drops when blocks share a color | Supported in all three lines: the matching of plain policies falls to 30–55%, and blocks spread over different boxes. |

**Lessons learned.**
1. **A policy learns the regularity of the data, not the rule in the instruction.** "One block per box" explained every demonstration as well as "same color", and the policies followed the simpler pattern.
2. **Separate the decision from the motion.** Success alone would have suggested poor manipulation. Matching and placement showed at once that the box choice was at fault.
3. **A policy can ignore a correct input that the demonstrations never made necessary.** Breaking the correlation during training took B from 1/50 and 0/50 to 50/50 on both same-color tests without a new demonstration. C's 24 demonstrations of shared colors, trained on alone, did not achieve this.
4. **Coverage specs should also list what the data never shows.** A requirement for shared destinations and distractor boxes would have exposed the gap before training.

**Challenges.** Rendered images mix two episodes for a short time after a reset, which matters in a task about color. B's matcher can confuse colors that differ mainly in brightness, such as brown and orange, when it has little data, and C's learned matcher did so too. The lines grew separately, so environments, episode counts and inference settings differ, and B cannot be ranked against C.

**Limitations.**
- Every policy has one training seed and 50 episodes per test and seed. An interval spans about 25 points near 40% success.
- The main training sets have neither shared colors nor distractor boxes, so the tests with both cannot tell the two effects apart.
- Line A changed the number of episodes and of steps together, so we cannot say how much each adds.
- In line A the outcome "left on the table" does not record whether the block was ever lifted.
- B and C rely on a fixed camera and fixed box positions. Everything was tested only in simulation.

**Future work.** Test B's method on the shared environment and C's hybrid on fresh seeds. Train on one mixed set of three-color, shared-color and no-box demonstrations, instead of adding the new cases afterwards. Separate data size from training length. Replace the fixed windows with learned object localization.

## 6. Work Distribution *(Advanced Level)*

**Strategy.** Three members each ran one experiment line from data to evaluation, and the results were combined in this report. A fourth member made the poster. Lines A and C shared the environment, dataset and tests; line B was developed on its own (Table 13).

*Table 13. Member roles and contributions. The percentages are for the Advanced Level and sum to 100%.*

| Member | Responsibilities in the Advanced Level | Contribution |
|---|---|---|
| 葛岱岩 (GitHub `DerekKO226`) | Line A: shared environment, color planner and state machine, round 1, round 2 and all-bridge datasets, color axis of the verifier, six evaluation tests and their metrics, ACT and SmolVLA baselines, shape ablation; report | 35% |
| 向子聰 (GitHub `remww`, Eric) | Line B: own environment and 180 demonstrations, BlockMatcher, counterfactual targets, controls and failure analysis | 30% |
| 陳柏夆 (GitHub `daniel1688tw`) | Line C: RGB matching, spaced releases, rejection, 360 balanced and 24 shared-color demonstrations, pure SmolVLA controls | 30% |
| 簡惟捷 (GitHub `mumi5487`, Jackson) | Did not take part in the Advanced Level; see the Entry Level table | – |
| 李安之 (GitHub `ajcc3623`) | Did not take part in the Advanced Level; see the Entry Level table | – |
| 陳昱綾 (GitHub `yulinglingling`) | A1 poster | 5% |
| 黃銘宇 (GitHub `freddy645645`) | Did not take part in the Advanced Level; see the Entry Level table | – |

## 7. Resources *(Advanced Level)*

| Line | Datasets | Checkpoints | Code and records |
|---|---|---|---|
| A | [round 1](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01/tree/4bb6eb152fbba9d6bb0fcf6944e8bea62f5853bb) (`4bb6eb1`), [version 2](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01/tree/e1e111e51c9714f3916faf9767e6ecd762d15859) (`e1e111e`), [all-bridge](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge) | ACT: [round 1](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01) (`e25af97`, tag `v1`), version 2 (the same repository, `f870c07`, tag `v2`), [all-bridge](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01-all-bridge) (`599d74e`). SmolVLA: [round 1](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01) (`e50c231`, tag `v1`), version 2 (`55a7ccf`, tag `v2`), [all-bridge](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01-all-bridge) (`79e7788`) | branches `feat/all-bridge-ablation`, `main_b0e4114_ko` (version 2) |
| B | [matching_v1](https://huggingface.co/datasets/Eric-Hong/toyblocks-color-matching-v1) (`a9c7f39`) | [**act_cm_match_v2**](https://huggingface.co/Eric-Hong/act-toyblocks-color-matching) (`8cfc643`) | branch `ACT_Eric` |
| C | round 1; balanced 360 and Repeated24: **TODO** (not published) | hybrid and Aligned360: **TODO** (not published) | branch `smolVLA_advance` |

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
| Code read for this report | `cbb2b44`; version 2: `343687d` | `df1b012` | `252ab5b` |
| Training seed | 1000 | 1000 | Not set in the aligned script (LeRobot default: 1000); others **TODO** |
| Evaluation | seed 42, 50 episodes, 10 envs | seeds 42 and 123, 50 episodes, 4 envs | seed 42, 50 episodes, 10 envs (RGB matching alone: 1 env in the four proposal tests) |
| Instructions and full results | `docs/evaluation.md`, `docs/model_evaluation.md` (version 2: on `main_b0e4114_ko`) | `notes/act/REPRODUCE_advanced.md`, `notes/act/report_draft.md` | `docs/smolvla_schedule.md`, `report.md` |
