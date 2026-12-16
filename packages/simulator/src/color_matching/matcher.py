"""Shared neural pair scorer. No location or color IDs supplied to the scorer."""
import numpy as np
import torch
from torch import nn

from .front import extract


def candidates(rgb):
    centers, blocks, boxes = extract(rgb)
    pairs = np.concatenate([np.repeat(blocks[:, None], 3, axis=1),
                            np.repeat(boxes[None], 3, axis=0)], axis=2)
    return centers, torch.as_tensor(pairs, dtype=torch.float32)


def network():
    return nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))


def predict(model, rgb):
    centers, pairs = candidates(rgb)
    with torch.inference_mode():
        return centers, model(pairs).squeeze(-1).argmax(-1).tolist()
