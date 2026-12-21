# Data Design

What the training data and the evaluation tests contain, and the simulated scene they come from. The colors and
positions are those of `packages/simulator/src/color_matching/layout.py`; the dataset figures are counted from the
120 episodes of round 1 ([taica-physical-ai-2026fw/toy-blocks-color-matching-01](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01)).
How to record and verify the data is in [data_collection.md](data_collection.md), how to run the tests in
[evaluation.md](evaluation.md). The all-bridge ablation, with a bridge block in every slot, is at the
[end](#ablation-all-bridge).

## Colors

Linear RGB, as written to the materials. The two sets do not overlap.

| Training colors | RGB | OOD colors (testing only) | RGB |
|---|---|---|---|
| red | (0.80, 0.02, 0.02) | orange | (0.95, 0.25, 0.01) |
| blue | (0.02, 0.08, 0.80) | cyan | (0.02, 0.65, 0.75) |
| green | (0.02, 0.45, 0.05) | pink | (0.95, 0.35, 0.55) |
| yellow | (0.90, 0.70, 0.02) | brown | (0.16, 0.06, 0.02) |
| purple | (0.30, 0.03, 0.55) | white | (0.90, 0.90, 0.90) |

## Training data (round 1)

**Color cases.** Every episode gives the three blocks three different training colors. A color set (5 choose 3) has
10 options, and the colors of a set go to the three block shapes in 3! = 6 ways: 60 cases. Round 1 has 2 episodes of
each case.

| Color set | Episodes | Share |
|---|---|---|
| blue-green-purple | 12 | 10% |
| blue-green-red | 12 | 10% |
| blue-green-yellow | 12 | 10% |
| blue-purple-red | 12 | 10% |
| blue-purple-yellow | 12 | 10% |
| blue-red-yellow | 12 | 10% |
| green-purple-red | 12 | 10% |
| green-purple-yellow | 12 | 10% |
| green-red-yellow | 12 | 10% |
| purple-red-yellow | 12 | 10% |

Each color appears 24 times on each block shape (bridge, cylinder, triangle), 72 times in all.

**Boxes.** The three boxes always have the three block colors, in a random left-to-right order. There is never a box
whose color no block has (a distractor); see
[the box color limitation](data_collection.md#limitation-box-colors).

**Other factors**, as set and as measured in the 120 episodes:

| Factor | Setting | Measured |
|---|---|---|
| Block start position | Within +-5 cm of the block's reference point; the coverage spec splits that square into 3 x 3 cells, at least 5 episodes each | Within +-5.1 cm |
| Light intensity | Uniform in 4500 to 5500; 3 bins in the spec | 4507 to 5481 |
| Light color temperature | Uniform in 5300 to 5900 K; 2 bins in the spec | 5304 to 5900 K |
| Episode length | Ends at success, at most 60 s | 26.9 s (1,615 frames) in every episode: the state machine's timing is fixed |

The 120 episodes have 193,800 frames at 60 fps, all recorded by the state machine.

## Simulated scene

| Item | Setting |
|---|---|
| Simulator | Isaac Sim 4.5 / Isaac Lab, the course project's single-arm Franka template |
| Robot | Franka Panda, base at the origin. Start joints (0, -pi/4, 0, -3pi/4, 0, pi/2, pi/4), gripper open |
| Control | Joint position targets, decimation 1, recorded at 60 fps |
| Observation | Joint state (9: 7 joints, 2 fingers); front and wrist cameras, 640 x 480 RGB each, updated every 1/30 s |
| Action | 8: 7 joint targets and the gripper |
| Front camera | At (1.25, 0, 0.85) m, looking at (0.43, 0, 0.03), focal length 55 |
| Table | 0.75 m high; the table top is z = 0 |
| Blocks | Bridge 4.8 cm, cylinder 3.6 cm, triangle 5.0 cm high. Reference points at x = 0.575 m, y = +0.2 / 0 / -0.2 m. The ablation has a bridge at all three ([below](#ablation-all-bridge)) |
| Boxes | 20 x 14 x 8 cm outside, 0.5 cm walls. At x = 0.35 m, y = +0.17 / 0 / -0.17 m (left, center, right) |
| Light | One disk light 2.2 m above the table, radius 0.6 m |
| Task text | Always "pick up each block and place it into the box of the same color." |
| Success | The center of every block is in the box of its color, at least 1 cm from the inner walls, below the rim |
| Time limit | 60 s |

Positions are in the env frame: +x points away from the robot.

## Evaluation tests

Six tests of 50 episodes each, seed 42. The scene of an episode depends only on the test, the seed and the episode
id, so every model sees the same scenes.

| Test | Palette | Block colors per episode | Colors without a box | Combinations | Episodes each |
|---|---|---|---|---|---|
| `in_distribution` | Training | 3 different | 0 | 10 | 5 |
| `ood_color` | OOD | 3 different | 0 | 10 | 5 |
| `same_color_2` | Training | 2, two blocks share one | 0 | 20 | 2 or 3 |
| `same_color_1` | Training | 1 for all three blocks | 0 | 5 | 10 |
| `unmatched_1` | Training | 3 different | 1 | 30 | 1 or 2 |
| `unmatched_3` | Training | 3 different | 3 | 10 | 5 |

- **`in_distribution`** uses the 10 color sets of the training data, 5 episodes each; each color is on 30 blocks.
- **`ood_color`** draws 3 of the 5 OOD colors per episode: the 10 sets brown-cyan-orange, brown-cyan-pink,
  brown-cyan-white, brown-orange-pink, brown-orange-white, brown-pink-white, cyan-orange-pink, cyan-orange-white,
  cyan-pink-white and orange-pink-white, 5 episodes each; each color is on 30 blocks.
- The boxes have different colors from the same palette and include every block color except those without a box.
  The others are distractors: 0 in `in_distribution` and `ood_color`, 1 in `same_color_2` and `unmatched_1`, 2 in
  `same_color_1`, 3 in `unmatched_3`.
- **`unmatched_3`** gives the blocks 3 of the 5 training colors (the 10 sets of `in_distribution`, 5 episodes each).
  The boxes take the 2 training colors left and 1 of the 5 OOD colors, drawn at random per episode, so no block has
  a box.
- A block whose color no box has belongs on the table: in no box and not held when the 60 s run out.

Everything else is as in training: block positions within +-5 cm of their reference points (new samples), the box
positions, the light ranges, the task text and the 60 s limit.

## Ablation: all bridge

A second training set and a second copy of every test, with a bridge block in every slot, so that the three blocks
differ only in color.

**Purpose.** Both datasets have the same 120 scenes, and the policies train the same way on each. The only thing that
changes is the block shapes. The ablation answers two questions:

1. **Colors or shapes.** Does a policy match blocks to boxes by color, or does it lean on the block shapes?
2. **Shape variety at a fixed data size.** Different block shapes add variety to the samples. With the data fixed at
   120 episodes, does giving the three blocks different shapes, rather than one shared shape, change how well a
   policy puts each block into the box of its color?

**Note: in the current datasets the shape is tied to the slot.** In the task's dataset the bridge is always in the
slot at y = +0.2 m, the cylinder at y = 0 and the triangle at y = -0.2 m. Within one slot, each dataset has only one
shape. The variety that the task's dataset adds is therefore that the three blocks look different from each other,
not that one slot shows several shapes. The policies learned a grasp per slot together with its shape: on the shape
set they were not trained on, 22% to 78% of the blocks in the two changed slots are never grasped
([model_evaluation.md](model_evaluation.md#all-bridge-ablation)). Question 2 is answered for this kind of variety
only. Variety within a slot needs a dataset that puts several shapes in each slot.

The dataset is
[taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge): 120 episodes, 193,800 frames at 60 fps,
all recorded by the state machine.

**Slots.** The block names `bridge_block`, `cylinder_block` and `triangle_block` are slots: a start area, a pick order
and the dataset columns of one block. The task puts the shape of the same name in each slot; the ablation puts a
bridge in all three. The columns keep the slot names, so `object_position.cylinder_block` is the bridge in the middle
slot (y = 0).

| | Task (`mixed`) | Ablation (`all_bridge`) |
|---|---|---|
| Environment | `HCIS-ToyBlocksColorMatching-SingleArm-v0` | `HCIS-ToyBlocksColorMatching-AllBridge-SingleArm-v0` |
| Block in the slot at y = +0.2 / 0 / -0.2 m | bridge / cylinder / triangle | bridge / bridge / bridge |
| Block height | 4.8 / 3.6 / 5.0 cm | 4.8 cm each |
| Grasp height of the state machine (point between the fingertips) | 3.0 / 1.8 / 2.0 cm | 3.0 cm each |
| Training data | Round 1, above | Episode *i* repeats the scene of episode *i* of round 1 |
| Eval files | `eval/color_matching_<setting>_eval.py` | `eval/color_matching_all_bridge_<setting>_eval.py` |

**Training data.** Episode *i* has the block colors, the box order, the block start positions and the light
(intensity, color temperature) of episode *i* of the round 1 dataset; the light randomization is off and the recorded
values are set instead. The color cases, box orders, position cells and light bins are therefore those counted above:
120 episodes, 2 per case, with the same [box color limitation](data_collection.md#limitation-box-colors). Everything
else in the scene is unchanged.

| Check against round 1 | Measured |
|---|---|
| Episodes | 120, episode *i* from source episode *i* (`meta/collection_log.jsonl`), recorded in 2 runs |
| Block and box colors, light in the first frame | Equal in all 120 episodes |
| Block start positions | Within 1.5 mm in episodes 0 and 2, the first of each run; within 0.002 mm in the others |
| Block start height | 2.4 cm (half the bridge) in every slot |
| Episode length | 26.9 s (1,615 frames) in every episode, as in round 1 |
| Last frame | Every block in the box of its color |
| Coverage specs (`store.py verify`) | All three met |

**Evaluation tests.** Each of the six tests has an all-bridge eval file. The scene of an episode depends only on the
test, the seed and the episode id, not on the shapes, so episode *i* has the same block colors, box colors, block
positions and light in both files. The outcome log records `"shapes": "all_bridge"`, and the report shows those logs in
a section of their own. Run the models of both datasets on both sets of files to compare them.
