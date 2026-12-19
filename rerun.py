import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import experiment as ex
from analysis import FIELDS, LEVELS, METHODS, save_table, summarize

ARCHIVES = {
    "beijing": "01636693fe96c3497565ff3bd2170ba516bad4d9f20e21f6985d69b5ffd2a94a",
    "hainan": "37197c3746297c0bd2c75bf28da20a1d9a85f7b81c2974f053879f0f44639da3",
}
ROOT = Path("results")


def load_checked(data, study):
    for region, digest in ARCHIVES.items():
        path = data / f"ACFS-v261103-scores-{region}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Different input ZIP: {path}")
    songs, audit = ex.load_songs(data)
    rows = ex.split_songs(songs)
    with (ROOT / "split.tsv").open(encoding="utf-8") as f:
        expected = list(csv.reader(f, delimiter="\t"))[1:]
    got = [[key, r, p, str(start)] for key, group in rows.items() for r, p, start, _ in group]
    if got != expected or audit != study["audit"]:
        raise ValueError("Published sample split could not be reproduced")
    samples = {k: torch.tensor(np.stack([r[3] for r in group]), dtype=torch.long)
               for k, group in rows.items()}
    if ex.summarize_sequences(samples["test"].numpy()) != study["generation"]["real"]:
        raise ValueError("Test notes differ from published totals")
    train_keys = set(map(tuple, samples["train"].numpy()))
    with np.load(ROOT / "sequences.npz", allow_pickle=False) as sequences:
        exact = sum(tuple(x) in train_keys for x in sequences["generated"])
    if exact != study["generation"]["train_exact"]:
        raise ValueError("Generated/training matches differ")
    return rows, samples


def relative(tokens):
    x = np.asarray(tokens, dtype=int).copy()
    notes = x < ex.REST
    x[notes] -= x[notes][0]
    return tuple(x)


def overlap(train, test):
    lookup = defaultdict(list)
    for item in train:
        lookup[relative(item[3])].append(item)
    matches = []
    for i, (region, piece, start, x) in enumerate(test):
        candidates = lookup.get(relative(x), [])
        if candidates:
            r, p, offset, y = min(candidates, key=lambda item: not np.array_equal(x, item[3]))
            shift = int((x - y)[x < ex.REST][0])
            matches.append(dict(test_index=i, region=region, piece=piece, start=start,
                                train_region=r, train_piece=p, train_start=offset,
                                shift=shift, matches=len(candidates)))
    return matches


def pair_counts(clean, mask, pred):
    old = np.flatnonzero(clean < ex.REST)
    a, b = old[:-1], old[1:]
    use = mask[a] | mask[b]
    both = mask[a] & mask[b]
    direction = np.sign(clean[b] - clean[a])
    got = use & (pred[a] < ex.REST) & (pred[b] < ex.REST)
    same = got & (np.sign(pred[b] - pred[a]) == direction)
    onsets = np.cumsum(pred < ex.REST)
    extra = same & (onsets[b] - onsets[a] > 1)
    return np.array([
        use.sum(), both.sum(), got.sum(), same.sum(), extra.sum(), (same & both).sum()
    ], dtype=int)


def common_pairs(clean, mask, first, second):
    notes = np.flatnonzero(clean < ex.REST)
    a, b = notes[:-1], notes[1:]
    use = mask[a] | mask[b]
    for pred in (first, second):
        use &= (pred[a] < ex.REST) & (pred[b] < ex.REST)
    direction = np.sign(clean[b] - clean[a])
    correct = [(use & (np.sign(x[b] - x[a]) == direction)).sum() for x in (first, second)]
    return [use.sum(), *correct]


def position_sample(train, test, rng):
    pred = torch.empty_like(test)
    for i in range(4):
        freq = torch.bincount(train[:, i::4].flatten(), minlength=ex.MASK).float()
        view = pred[:, i::4]
        view[:] = torch.multinomial(freq, view.numel(), True, generator=rng).reshape(view.shape)
    return pred


def predictions(model, train, noisy, step, rep, index, trace):
    missing = noisy == ex.MASK
    for method in METHODS:
        rng = torch.Generator().manual_seed(40200 + rep)
        if method == "unigram":
            freq = torch.bincount(train.flatten(), minlength=ex.MASK).float()
            draft = torch.multinomial(freq, noisy.numel(), True, generator=rng).reshape(noisy.shape)
            result = torch.where(missing, draft, noisy)
        elif method == "position":
            result = torch.where(missing, position_sample(train, noisy, rng), noisy)
        else:
            batches = []
            for j, batch in enumerate(noisy.split(128)):
                track = method == "diffusion" and step == 10 and rep == 0 and j == index // 128
                path = [] if track else None
                batches.append(ex.restore(model, batch, step, rng, once=method == "one_pass", trace=path))
                if track:
                    trace["reverse"] = [noisy[index].tolist()] + [x[index % 128].tolist() for x in path]
            result = torch.cat(batches)
        if not torch.equal(result[~missing], noisy[~missing]) or torch.any(result >= ex.MASK):
            raise ValueError("Reverse process changed visible symbols or left a mask")
        yield result.numpy()


@torch.no_grad()
def evaluate(model, train, test, idx, trace):
    clean = test.numpy()
    counts = np.empty((len(LEVELS), 3, len(test), len(METHODS), len(FIELDS)), dtype=np.uint8)
    shared = np.empty((len(LEVELS), 3, len(test), 3), dtype=np.uint8)
    for k, step in enumerate(LEVELS):
        for rep in range(3):
            rng = torch.Generator().manual_seed(30100 + rep)
            noisy, missing = ex.corrupt(test, torch.full((len(test),), step), rng)
            mask = missing.numpy()
            if step == 10 and rep == 0:
                first = torch.randint(1, ex.STEPS + 1, test.shape, generator=torch.Generator().manual_seed(30100))
                if not torch.equal(first <= step, missing):
                    raise ValueError("Inconsistent mask in the example")
                trace["first"] = first[idx].tolist()
            methods = dict(zip(METHODS, predictions(model, train, noisy, step, rep, idx, trace), strict=True))
            shared[k, rep] = [common_pairs(y, m, x, z) for y, m, x, z in
                              zip(clean, mask, methods["diffusion"], methods["position"])]
            for j, pred in enumerate(methods.values()):
                values = np.array([pair_counts(y, m, x) for y, m, x in zip(clean, mask, pred)])
                if not np.array_equal(values[:, [3, 0]], ex.metrics(clean, mask, pred)[:, 4:]):
                    raise ValueError("Inconsistent contour counts")
                counts[k, rep, :, j] = values
            print(f"CPU {step * 5}% repeat {rep + 1}/3", flush=True)
    return counts, shared


def run(data, out):
    torch.set_num_threads(4)
    study = json.loads((ROOT / "experiment.json").read_text(encoding="utf-8"))
    rows, samples = load_checked(data, study)
    out.mkdir(exist_ok=True, parents=True)
    save_table(out / "overlap.csv", overlap(rows["train"], rows["test"]))
    test = samples["test"]
    model = ex.Denoiser()
    model.load_state_dict(torch.load(ROOT / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    trace = next(e for e in study["examples"] if e["region"] == "hainan")
    trace = {k: trace[k] for k in ("name", "region", "offset", "ref")}
    idx = next(i for i, (r, p, offset, _) in enumerate(rows["test"])
               if (r, p, offset) == (trace["region"], trace["name"], trace["offset"]))
    if test[idx].tolist() != trace["ref"]:
        raise ValueError("Test example differs from the original score")
    counts, shared = evaluate(model, samples["train"], test, idx, trace)
    distances = [np.abs(np.diff(x[x < ex.REST])) for x in test.numpy()]
    np.savez_compressed(out / "onsets.npz", shared=shared,
                        distances=np.bincount(np.concatenate(distances), minlength=128))
    np.savez_compressed(out / "counts.npz", counts=counts, steps=LEVELS, methods=METHODS, fields=FIELDS)
    info = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                device="cpu", architecture=platform.machine(), threads=torch.get_num_threads(),
                model_sha256=hashlib.sha256((ROOT / "model.pt").read_bytes()).hexdigest())
    for name, content in [("trace", trace), ("environment", info)]:
        (out / (name + ".json")).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    for filename, table in summarize(ROOT, out).items():
        save_table(out / filename, table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("source-cache"))
    parser.add_argument("--out", type=Path, default=Path("runs/checks"))
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
