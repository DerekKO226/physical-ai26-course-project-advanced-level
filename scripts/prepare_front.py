"""Build a separate LeRobot dataset. No object metadata is used for conditioning."""
import json
import shutil
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from color_matching.front import NAMES, features, locate

STATE = "observation.state"


def reset_image(root, row):
    key = "videos/observation.images.front/"
    path = root / key / ("chunk-%03d/file-%03d.mp4" % (row[key+"chunk_index"], row[key+"file_index"]))
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        target = round(row[key+"from_timestamp"]*60)
        container.seek(int(target/60/stream.time_base), stream=stream)
        frame = next(f for f in container.decode(stream) if round(f.time*60) >= target)
        assert round(frame.time*60) == target
        return frame.to_ndarray(format="rgb24")


def stats(x):
    x = x.astype(np.float64)
    out = {k:getattr(x,k)(axis=0).tolist() for k in ("min","max","mean","std")}
    out.update({f"q{i:02d}":np.quantile(x, i/100, axis=0).tolist() for i in (1,10,50,90,99)})
    return dict(out, count=[len(x)])


def build(root, out):
    out.mkdir(parents=True)
    (out/"videos").symlink_to(root.resolve()/"videos", target_is_directory=True)
    shutil.copytree(root/"meta",out/"meta")
    info = json.loads((root/"meta/info.json").read_text())
    assert info["fps"] == 60
    state = info["features"][STATE]
    state["names"].extend(NAMES)
    dim = len(state["names"])
    state["shape"] = [dim]
    (out/"meta/info.json").write_text(json.dumps(info))
    scenes = {r["episode_index"]:locate(reset_image(root,r))
              for r in pq.read_table(root/"meta/episodes").to_pylist()}
    values = {}
    for path in (root/"data").rglob("*.parquet"):
        table = pq.read_table(path)
        meta = dict(table.schema.metadata)
        desc = json.loads(meta[b"huggingface"])
        desc["info"]["features"][STATE]["length"] = dim
        meta[b"huggingface"] = json.dumps(desc).encode()
        ep = table["episode_index"].to_numpy()
        ticks = table["frame_index"].to_numpy()
        x = np.empty((len(ep),dim),np.float32)
        x[:,:9] = np.stack(table[STATE].to_numpy())
        for i in np.unique(ep):
            mask = ep == i
            x[mask,9:] = features(scenes[i],ticks[mask])
            values.setdefault(int(i),[]).append(x[mask])
        col = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()),dim)
        table = table.set_column(table.schema.get_field_index(STATE),STATE,col)
        dest = out/path.relative_to(root)
        dest.parent.mkdir(exist_ok=True,parents=True)
        pq.write_table(table.replace_schema_metadata(meta), dest)
    values = {i:np.concatenate(v) for i,v in values.items()}
    for path in (out/"meta/episodes").rglob("*.parquet"):
        table = pq.read_table(path)
        rows = [stats(values[i]) for i in table["episode_index"].to_pylist()]
        for k in rows[0]:
            name = f"stats/{STATE}/{k}"
            table = table.set_column(table.schema.get_field_index(name),name,pa.array([r[k] for r in rows]))
        pq.write_table(table,path)
    data = json.loads((root/"meta/stats.json").read_text())
    train = json.loads(Path("outputs/split.json").read_text())["train"]
    data[STATE] = stats(np.concatenate([values[i] for i in train]))
    train_actions = pq.read_table(root/"data", columns=["action"],
                                  filters=[("episode_index", "in", train)])
    data["action"] = stats(np.stack(train_actions["action"].to_numpy()))
    (out/"meta/stats.json").write_text(json.dumps(data))
    print(len(values), "episodes;", dim, "state features")


if __name__ == "__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
