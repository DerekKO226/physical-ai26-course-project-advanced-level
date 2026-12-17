"""Continue SmolVLA on demonstrations with only the last visual block and connector trainable."""
import os
from pathlib import Path

from lerobot.scripts import lerobot_train as train

factory = train.make_policy
processors = train.make_pre_post_processors


def fixed_processors(**kwargs):
    from lerobot.datasets.utils import load_stats
    stats = load_stats(Path(os.environ["VISION_STATS_ROOT"]))
    kwargs["dataset_stats"] = stats
    kwargs["preprocessor_overrides"]["normalizer_processor"]["stats"] = stats
    kwargs["postprocessor_overrides"]["unnormalizer_processor"]["stats"] = stats
    return processors(**kwargs)


def enable_visual_updates(backbone):
    # A 1e-5 step is easily lost in BF16. Keep visual parameters in FP32
    # during training and hand the original dtype back to the language stack.
    dtype = next(backbone.connector.parameters()).dtype
    backbone.vision_model.float()
    backbone.connector.float()
    backbone.connector.register_forward_hook(lambda _m, _args, output: output.to(dtype))
    modules = (backbone.vision_model.encoder.layers[-1], backbone.vision_model.post_layernorm,
               backbone.connector)
    for module in modules:
        module.requires_grad_(True)


def visual_policy(*args, **kwargs):
    model = factory(*args, **kwargs)
    model.requires_grad_(False)
    enable_visual_updates(model.model.vlm_with_expert.get_vlm_model())
    names = [n for n,p in model.named_parameters() if p.requires_grad]
    if not names or not all(".vision_model." in n or ".connector." in n for n in names):
        raise RuntimeError("Unexpected parameter selection")
    print("Trainable tensors:", names, flush=True)
    # The VLM stays in eval mode to avoid dropout. Gradient updates are explicit.
    return model


if __name__ == "__main__":
    if os.environ.get("VISION_STATS_ROOT"):
        train.make_pre_post_processors = fixed_processors
    train.make_policy = visual_policy
    train.main()
