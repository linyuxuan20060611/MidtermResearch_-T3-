"""Bundle just the displayed sequences so that listen.html works over file://."""
import json
from pathlib import Path

import numpy as np


def bundle(root):
    record = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((root / "checks/trace.json").read_text(encoding="utf-8"))
    with np.load(root / "sequences.npz", allow_pickle=False) as data:
        generated = data["generated"][record["selected"]].tolist()
    content = dict(examples=record["examples"], generated=generated, trace=trace)
    return "const music = " + json.dumps(content, ensure_ascii=False, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    Path("appendix/listen-data.js").write_text(bundle(Path("results")), encoding="utf-8")
