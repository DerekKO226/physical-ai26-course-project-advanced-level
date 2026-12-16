"""Offline CPU experiment. Recorded colors only provide supervised training/validation labels."""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn.functional import cross_entropy

from color_matching.layout import BLOCKS, BOXES
from color_matching.matcher import candidates, network
from prepare_front import reset_image


def main(root, out):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    split = json.loads(Path("outputs/split.json").read_text())
    assert not set(split["train"]).intersection(split["validation"])
    episodes = {r["episode_index"]:r for r in pq.read_table(root/"meta/episodes").to_pylist()}
    rows = pq.read_table(root/"data", filters=[("frame_index","=",0)]).to_pylist()
    inputs, labels = {}, {}
    for row in rows:
        i = row["episode_index"]
        _, inputs[i] = candidates(reset_image(root,episodes[i]))
        boxes = [row["object_color."+b] for b in BOXES]
        labels[i] = [boxes.index(row["object_color."+b]) for b in BLOCKS]

    def data(ids):
        return torch.stack([inputs[i] for i in ids]), torch.tensor([labels[i] for i in ids])

    x, y = data(split["train"])
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(500):
        optimizer.zero_grad()
        logits = model(x).squeeze(-1)
        loss = cross_entropy(logits.flatten(0,1), y.flatten())
        loss.backward()
        optimizer.step()
    model.eval()
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    with torch.inference_mode():
        for name, ids in split.items():
            x, y = data(ids)
            matches = model(x).squeeze(-1).argmax(-1) == y
            print(name, "blocks", int(matches.sum()), "/", matches.numel(),
                  "scenes", int(matches.all(-1).sum()), "/", len(ids))


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
