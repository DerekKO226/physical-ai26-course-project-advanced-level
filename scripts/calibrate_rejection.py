"""Train-only threshold. The nearest incorrect box simulates withholding the correct one."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from color_matching.front import extract
from color_matching.layout import BLOCKS, BOXES
from prepare_front import reset_image


def main(root):
    split = json.loads(Path("outputs/split.json").read_text())
    assert not set(split["train"]).intersection(split["validation"])
    meta = {r["episode_index"]:r for r in pq.read_table(root/"meta/episodes").to_pylist()}
    rows = pq.read_table(root/"data", filters=[("frame_index","=",0)]).to_pylist()
    scores = {}
    for r in rows:
        i = r["episode_index"]
        _, blocks, boxes = extract(reset_image(root,meta[i]))
        colors = [r["object_color."+b] for b in BOXES]
        targets = [colors.index(r["object_color."+b]) for b in BLOCKS]
        distances = np.linalg.norm(blocks[:,None]-boxes, axis=2)
        positive = distances[np.arange(3),targets]
        distances[np.arange(3),targets] = np.inf
        scores[i] = np.stack([positive, distances.min(1)],axis=1)
    train = np.concatenate([scores[i] for i in split["train"]])
    lo, hi = train[:,0].max(), train[:,1].min()
    if lo >= hi:
        raise ValueError("No separation on training examples")
    threshold = (lo+hi)/2
    print("train max positive, min negative, threshold",lo,hi,threshold)
    for name,ids in split.items():
        a = np.concatenate([scores[i] for i in ids])
        print(name,"accepted correct",sum(a[:,0]<=threshold),"rejected absent",sum(a[:,1]>threshold),"of",len(a))
    Path("outputs/rejection.json").write_text(json.dumps({"threshold":float(threshold)}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
