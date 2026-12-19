import argparse
import csv
import json
from pathlib import Path

import numpy as np

LEVELS = (4, 10, 16)
METHODS = ("diffusion", "one_pass", "unigram", "position")
FIELDS = ("affected", "two_hidden", "retained", "correct", "inserted", "correct_two_hidden")
N_BOOT = 5000
BOOT_SEED = 61027


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ratio(num, den):
    return round(100 * int(num) / int(den), 5) if den else ""


def score_table(scores):
    table = []
    for step in LEVELS:
        for repeat in (0, 1, 2, "pooled"):
            rows = [r for r in scores if r["step"] == step
                    and (repeat == "pooled" or repeat == r["repeat"])]
            totals = {}
            for method in METHODS[:3]:
                a = np.sum([r["counts"][method] for r in rows if r["region"] == "all"], axis=0)
                regional = np.sum([r["counts"][method] for r in rows if r["region"] != "all"], axis=0)
                if not np.array_equal(a, regional):
                    raise ValueError(f"Inconsistent regional counts for {method}")
                totals[method] = a
                table.append(dict(mask_pct=5 * step, repeat=repeat, method=method,
                                  correct_tokens=a[0], masked=a[1], correct_pitches=a[2],
                                  hidden_onsets=a[3], correct=a[4], affected=a[5],
                                  token_pct=ratio(*a[:2]), pitch_pct=ratio(*a[2:4]),
                                  contour_pct=ratio(*a[4:])))
            for a in totals.values():
                if not np.array_equal(a[1::2], totals["diffusion"][1::2]):
                    raise ValueError("Inconsistent denominators")
    return table


def original_tables(root):
    study = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    return score_table(study["scores"])


def subsets(rows, overlaps):
    exact = np.zeros(len(rows), dtype=bool)
    shifted = exact.copy()
    for item in overlaps:
        i = int(item["test_index"])
        shifted[i] = True
        exact[i] = int(item["shift"]) == 0
    songs = [(r["region"], r["piece"]) for r in rows]
    seen = {songs[i] for i in np.flatnonzero(exact)}
    return {"all": np.ones(len(rows), dtype=bool), "no_exact": ~exact, "no_shift": ~shifted,
            "no_exact_song": np.array([s not in seen for s in songs])}


def paired(rows, counts):
    songs, group = np.unique([(r["region"], r["piece"]) for r in rows], axis=0, return_inverse=True)
    group = group.ravel()
    rng = np.random.default_rng(BOOT_SEED)
    weights = np.zeros((N_BOOT, len(songs)), dtype=np.int64)
    for region in np.unique(songs[:, 0]):
        idx = np.flatnonzero(songs[:, 0] == region)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), N_BOOT)
    table = []
    for step, values in zip(LEVELS, counts):
        totals = np.zeros((len(songs), len(METHODS) + 1), dtype=np.int64)
        by_window = values.sum(axis=0)
        np.add.at(totals, group, np.column_stack((by_window[:, 0, 0], by_window[:, :, 3])))
        obs = totals.sum(axis=0)
        stats = weights @ totals
        for j, method in enumerate(METHODS[1:], 2):
            delta = 100 * (stats[:, 1] - stats[:, j]) / stats[:, 0]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            table.append(dict(mask_pct=step * 5, comparison="diffusion-" + method,
                              delta_pp=ratio(obs[1] - obs[j], obs[0]),
                              low_pp=round(lo, 5), high_pp=round(hi, 5)))
    return table


def summarize(root, checks):
    with (root / "split.tsv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["split"] == "test"]
    with (checks / "overlap.csv").open(encoding="utf-8") as f:
        keep = subsets(rows, list(csv.DictReader(f)))
    with np.load(checks / "counts.npz", allow_pickle=False) as data:
        counts = data["counts"].astype(np.int64)
        if tuple(data["steps"]) != LEVELS or tuple(data["methods"]) != METHODS or tuple(data["fields"]) != FIELDS:
            raise ValueError("Unexpected columns in counts.npz")
    if counts.shape != (len(LEVELS), 3, len(rows), len(METHODS), len(FIELDS)):
        raise ValueError("counts.npz and split.tsv do not match")
    if np.any(counts[..., :2] != counts[..., :1, :2]):
        raise ValueError("Methods use different masked pairs")
    table = []
    for step, values in zip(LEVELS, counts):
        for name, select in keep.items():
            for method, vector in zip(METHODS, values[:, select].sum(axis=(0, 1))):
                n, two, both, right, extra, right_two = vector
                table.append(dict(mask_pct=step * 5, subset=name, windows=select.sum(), method=method,
                                  **dict(zip(FIELDS, vector)), retention_pct=ratio(both, n),
                                  conditional_pct=ratio(right, both), contour_pct=ratio(right, n),
                                  adjacent_pct=ratio(right - extra, n),
                                  one_hidden_pct=ratio(right - right_two, n - two),
                                  two_hidden_pct=ratio(right_two, two)))
    return {"original.csv": original_tables(root), "summary.csv": table, "paired.csv": paired(rows, counts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks", type=Path, default=Path("results/checks"))
    parser.add_argument("--out", type=Path, default=Path("runs/tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, records in summarize(Path("results"), args.checks).items():
        save_table(args.out / filename, records)
        if (args.checks / filename).exists():
            with (args.checks / filename).open(encoding="utf-8") as f:
                expected = list(csv.DictReader(f))
            if expected != [{k: str(v) for k, v in row.items()} for row in records]:
                raise ValueError(f"{filename} differs from the archived table")
            print(filename, "OK", len(records))


if __name__ == "__main__":
    main()
