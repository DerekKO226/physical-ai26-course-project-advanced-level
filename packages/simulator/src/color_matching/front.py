"""Extract image-space block centers and matching destinations from reset RGB only."""
import cv2
import numpy as np


def chroma(rgb):
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1)


def extract(rgb):
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 640x480 RGB uint8")
    boxes = chroma(np.array([np.median(rgb[181:202, x-23:x+23], axis=(0, 1))
                             for x in (452, 320, 185)]))
    centers, colors = [], []
    for start, end in ((403, 590), (241, 400), (50, 238)):
        crop = rgb[272:415, start:end].astype(np.float32)
        background = np.median(crop, axis=(0, 1))
        mask = (np.linalg.norm(crop-background, axis=-1) > 40).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            raise ValueError("No block visible")
        label = 1 + np.argmax(stats[1:, 4])
        x, y, w, h, _ = stats[label]
        centers.append((start+x+w/2, 272+y+h/2))
        core = cv2.erode((labels == label).astype(np.uint8), np.ones((5,5), np.uint8))
        pixels = crop[core.astype(bool)]
        color = chroma(np.median(pixels, axis=0))
        colors.append(color)
    return np.array(centers), np.array(colors), boxes


def locate(rgb, threshold=None):
    centers, colors, boxes = extract(rgb)
    distances = np.linalg.norm(colors[:,None]-boxes, axis=2)
    destinations = distances.argmin(axis=1)
    if threshold is not None:
        destinations[distances.min(axis=1)>threshold] = -1
    return centers, destinations.tolist()


NAMES = ["image_dx", "image_dy", "destination", "previous_destination",
         "pick_index", "phase_cos", "phase_sin", "phase"]


def features(scene, ticks):
    centers, dest = scene
    # Keep the policy input within its trained range during an open-gripper pass.
    dest = [1 if d == -1 else d for d in dest]
    ticks = np.minimum(np.atleast_1d(ticks), 1614)
    stage = ticks // 540
    phase = ticks % 540 / 540
    angle = 2 * np.pi * phase
    offsets = centers - np.array([[496,335], [317,338], [148,340]])
    return np.column_stack((offsets[stage], np.asarray(dest)[stage],
                            np.asarray([1, *dest[:2]])[stage], stage,
                            np.cos(angle), np.sin(angle), phase)).astype(np.float32)
