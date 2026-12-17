"""Joint SmolVLA tuning with extra training samples during post-grasp turns."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import tune_vision as vision

train = vision.train
load_dataset = train.make_dataset


def turn_indices(actions):
    grip = actions[:, 7]
    closes = np.flatnonzero((grip[:-1] > 0) & (grip[1:] <= 0)) + 1
    if len(closes) != 3 or closes[-1] + 160 > len(grip):
        raise ValueError("Expected three complete grasp-and-transfer segments")
    return (closes[:, None] + np.arange(60, 160)).reshape(-1)


class TurnSamples(torch.utils.data.Subset):
    def __init__(self, dataset, root):
        columns = ["action", "index", "episode_index", "frame_index"]
        frames = pd.concat(pd.read_parquet(p, columns=columns)
                           for p in sorted((Path(root) / "data").rglob("*.parquet")))
        frames = frames.sort_values("index")
        if not np.array_equal(frames["index"].to_numpy(), np.arange(len(dataset))):
            raise ValueError("Expected full dataset with contiguous frame indices")
        turns = []
        for _, ep in frames.groupby("episode_index"):
            if not np.array_equal(ep.frame_index.to_numpy(), np.arange(len(ep))):
                raise ValueError("Broken episode order")
            turns.extend(ep["index"].to_numpy()[turn_indices(np.stack(ep.action))].tolist())
        self.meta = dataset.meta
        self.num_frames = dataset.num_frames
        self.num_episodes = dataset.num_episodes
        indices = list(range(len(dataset))) + turns * 4
        print(f"Sampling {len(turns)*5}/{len(indices)} post-grasp frames", flush=True)
        super().__init__(dataset, indices)

    def __getitems__(self, indices):
        return [self[i] for i in indices]


def joint(*args, **kwargs):
    model = vision.factory(*args, **kwargs)
    original = [p for p in model.parameters() if p.requires_grad]
    if not original or not model.config.train_expert_only:
        raise RuntimeError("Expected pretrained expert-only configuration")
    backbone = model.model.vlm_with_expert.get_vlm_model()
    vision.enable_visual_updates(backbone)
    print("Jointly train expert and visual tensors", sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model


def weighted_dataset(cfg):
    return TurnSamples(load_dataset(cfg), cfg.dataset.root)


if __name__ == "__main__":
    train.make_policy = joint
    train.make_dataset = weighted_dataset
    train.make_pre_post_processors = vision.fixed_processors
    train.main()
