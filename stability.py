import argparse
import json
from pathlib import Path

import torch

import experiment as ex
from analysis import save_table, score_table
from rerun import ROOT, load_checked

SEEDS = (1101, 1102, 1103)


def run(data, out):
    torch.set_num_threads(4)
    study = json.loads((ROOT / "experiment.json").read_text(encoding="utf-8"))
    rows, samples = load_checked(data, study)
    results = []
    for seed in SEEDS:
        folder = out / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        model = ex.Denoiser()
        history = ex.fit(model, samples["train"], samples["valid"], folder, 20, train_seed=seed)
        scores, *_ = ex.evaluate(model, samples["train"], samples["test"], rows["test"])
        record = dict(seed=seed, history=history, scores=scores, device="cpu", torch=torch.__version__)
        (folder / "experiment.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        results.extend(training_rows(record))
        save_table(out / "stability.csv", results)
        print("Completed seed", seed, flush=True)


def training_rows(record):
    best = min(record["history"], key=lambda r: r[2])
    return [dict(seed=record["seed"], best_epoch=best[0], validation_loss=round(best[2], 6), **row)
            for row in score_table(record["scores"]) if row["repeat"] == "pooled"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("source-cache"))
    parser.add_argument("--out", type=Path, default=Path("runs/refits"))
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
