import argparse
import json
from pathlib import Path

import numpy as np


def comparison(root):
    with np.load(root / "checks/generation.npz", allow_pickle=False) as data:
        return {name: data[name][8].tolist() for name in ("parallel", "serial")}


def bundle(root):
    record = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((root / "checks/trace.json").read_text(encoding="utf-8"))
    with np.load(root / "sequences.npz", allow_pickle=False) as data:
        generated = data["generated"][record["selected"]].tolist()
    content = dict(examples=record["examples"], generated=generated, trace=trace)
    if (root / "checks/generation.npz").exists():
        content["comparison"] = comparison(root)
    return "const music = " + json.dumps(content, ensure_ascii=False, separators=(",", ":")) + ";\n"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path, default=Path("appendix"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "listen-data.js").write_text(bundle(args.results), encoding="utf-8")


if __name__ == "__main__":
    main()
