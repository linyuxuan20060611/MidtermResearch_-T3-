import argparse
from pathlib import Path

import numpy as np
import torch

import experiment as ex
from analysis import sampling_tables, save_table

SEEDS = tuple(range(50301, 50317))
BATCH = 128


@torch.no_grad()
def generate(model, rng, order, batch=BATCH):
    x = torch.full((batch, ex.LENGTH), ex.MASK, dtype=torch.long)
    y = x.clone()
    steps = torch.zeros_like(x)
    for t in range(ex.STEPS, 0, -1):
        time = torch.full((batch,), t, dtype=torch.long)
        reveal = x == ex.MASK
        if t > 1:
            reveal &= torch.rand(x.shape, generator=rng) < 1 / t
        steps[reveal] = t

        # 每步先按原算法同时填入，再用同一组随机数逐格填入。
        state = rng.get_state()
        x = torch.where(reveal, ex.draw(model(x, time), rng), x)
        priority = torch.rand(y.shape, generator=order).masked_fill(~reveal, 2)
        rank = priority.argsort(dim=1).argsort(dim=1)
        for j in range(int(reveal.sum(dim=1).max())):
            rng.set_state(state)
            update = reveal & (rank == j)
            y = torch.where(update, ex.draw(model(y, time), rng), y)
    return x.numpy(), y.numpy(), steps.numpy()


def run(out):
    torch.set_num_threads(4)
    model = ex.Denoiser()
    model.load_state_dict(torch.load("results/model.pt", map_location="cpu", weights_only=True))
    model.eval()
    batches = []
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        order = torch.Generator().manual_seed(seed + 10000)
        batches.extend(generate(model, rng, order) for _ in range(2))
        print("seed", seed, flush=True)
    parallel, serial, steps = (np.concatenate(items).astype(np.uint8) for items in zip(*batches))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "generation.npz", parallel=parallel, serial=serial, steps=steps, seeds=SEEDS)
    for name, rows in sampling_tables(out).items():
        save_table(out / name, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/checks"))
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
