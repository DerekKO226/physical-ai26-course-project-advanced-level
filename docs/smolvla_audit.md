# SmolVLA experiment audit

The team reference is commit b0e4114. The published 120-demo, 30k-step
SmolVLA baseline and the following 108-demo, 15k-step experiments differ
in training budget, data and inference. Do not attribute differences to
the network architecture alone.

R1 uses two cameras, nine joint positions, fixed text and temporal
averaging. Its ID pilot stopped at 3/14 after 11 failures. R2 uses
the same action model family plus an explicit RGB matching algorithm.
Only R2 uses the eight extra state inputs. See color_matching/front.py.
The algorithm uses fixed image regions, foreground segmentation and
nearest normalized RGB to select destinations. It assumes a fixed pick
order and 540 control steps per pick. It has no rejection class for
an unmatched block. A high OOD score measures the combined pipeline.
It does not demonstrate that SmolVLA learned visual equality or understood
the text. Report R2 separately as a hybrid ablation. It requires a custom
17-dimensional input pipeline and is incompatible with stock 9D rollout.

The policy receives no simulator colors, object poses, scene IDs or
success flags. The team evaluation term decides success. An independent
placement check reads geometry before reset for logging only.
Seed 42 ID was used for development. The original four settings require
40/50 each. Unmatched_1 is a separate diagnostic. Do not pool settings.

Among the 50 ID and 50 OOD scenes, none shared all three initial XY pairs
with any of the 108 training examples. Twelve ID scenes and zero OOD
scenes shared an ordered assignment of all block and box colors with
training. This does not rule out dependence on fixed camera geometry,
lighting range, motion timing or repeated use of one evaluation seed.

The R2 checkpoint used state normalization from 108 episodes but inherited
action normalization from all 120 demonstrations. The 12 excluded episodes
are not a clean validation set. No rollout scenes contributed to these
statistics. New builds of prepare_front.py recompute both from the training
subset. Build a fresh dataset directory to apply this correction. Never
edit normalization in a trained checkpoint to simulate retraining.
