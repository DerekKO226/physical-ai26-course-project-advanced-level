"""Continue SmolVLA on demonstrations with only the last visual block and connector trainable."""
from lerobot.scripts import lerobot_train as train

factory = train.make_policy


def visual_policy(*args, **kwargs):
    model = factory(*args, **kwargs)
    model.requires_grad_(False)
    backbone = model.model.vlm_with_expert.get_vlm_model()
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
    names = [n for n,p in model.named_parameters() if p.requires_grad]
    if not names or not all(".vision_model." in n or ".connector." in n for n in names):
        raise RuntimeError("Unexpected parameter selection")
    print("Trainable tensors:", names, flush=True)
    # The VLM stays in eval mode to avoid dropout. Gradient updates are explicit.
    return model


if __name__ == "__main__":
    train.make_policy = visual_policy
    train.main()
