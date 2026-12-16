# Three-shape SmolVLA control

Use [team data design](data_design.md) and [evaluation](evaluation.md) at 859c95d.
The main comparison uses the 120 original demonstrations, 30,000 steps,
batch 32, learning rate 0.0001, checkpoints every 10,000 steps and
the final checkpoint selected before evaluation. Run
`bash scripts/train_smolvla_aligned.sh` from the repository root after
configuring COURSE_ROOT, BASE_MODEL and the dataset. Use the course rollout
as documented in model_evaluation.md with the 50-action chunk executed
in full, unchanged task text, two RGB views, 9 joint values and 8 actions.
Use seed 42 and 50 episodes per setting. Report the four proposal settings
separately plus unmatched_1. The published weights are revision e50c231.
A local retraining is a replication, not that exact checkpoint.

For the all-bridge ablation, only geometry should change. Pair the same
initial XY, color assignment per slot, box order and lighting by episode.
Ten unordered palettes still give 60 ordered slot assignments if the
three locations remain distinct. Keep all 60 twice to avoid changing
the data coverage. Check grasp and release differences separately from
choice of destination. If demonstration timing or camera settings change,
record them as additional differences. Compare paired outcomes by seed
and episode, including placed fraction and color accuracy among placements.

The earlier 108-demo R1 and R2 pilots have their own [audit](smolvla_audit.md).
Do not compare R2 against a plain all-bridge policy to estimate a shape effect.
R2 has a hand-written visual matcher and a phase clock. Its evaluation
uses one environment and overlapping chunks at stride 10.
