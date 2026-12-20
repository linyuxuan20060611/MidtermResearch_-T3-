import csv
from pathlib import Path

import numpy as np

ROOT = Path(r"D:/MidtermResearch_T3-main/results")
CHECKS = ROOT / "checks"
LEVELS = (4, 10, 16)
METHODS = ("diffusion", "one_pass", "unigram", "position")
FIELDS = ("affected", "two_hidden", "retained", "correct", "inserted", "correct_two_hidden")
N_BOOT, BOOT_SEED = 5000, 61027

def read_table(path, delim=","):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delim))

def main():
    with np.load(CHECKS / "counts.npz", allow_pickle=False) as d:
        counts = d["counts"].astype(np.int64)
        steps = d["steps"]

    F = {f: i for i, f in enumerate(FIELDS)}
    corr = counts[..., F["correct"]]
    ins = counts[..., F["inserted"]]
    ret = counts[..., F["retained"]]
    aff = counts[..., F["affected"]]

    rows = [r for r in read_table(ROOT / "split.tsv", "\t") if r["split"] == "test"]
    song_keys = [r["region"] + "|" + r["piece"] for r in rows]
    uniq, group = np.unique(np.array(song_keys), return_inverse=True)
    group = group.ravel()
    regions = np.array([u.split("|")[0] for u in uniq])
    rng = np.random.default_rng(BOOT_SEED)
    weights = np.zeros((N_BOOT, len(uniq)), dtype=np.int64)
    for region in np.unique(regions):
        idx = np.flatnonzero(regions == region)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), N_BOOT)
    print(f"测试片段={len(rows)} 歌曲数={len(uniq)} bootstrap={N_BOOT}\n")

    out = []
    for k, step in enumerate(steps):
        per_song = {}
        for name, arr in (("corr", corr), ("ins", ins), ("ret", ret), ("aff", aff)):
            w = np.zeros((len(uniq), arr.shape[3]), dtype=np.int64)
            window_vals = arr[k].sum(axis=0)
            np.add.at(w, group, window_vals)
            per_song[name] = w
        print(f"=== 遮盖率 {step*5}% ===")
        for mi, m in enumerate(METHODS):
            c = per_song["corr"][:, mi].sum()
            i = per_song["ins"][:, mi].sum()
            r = per_song["ret"][:, mi].sum()
            a = per_song["aff"][:, mi].sum()
            cut = 100 * i / c
            keep = 100 * r / a
            w_i = weights @ per_song["ins"][:, mi]
            w_c = weights @ per_song["corr"][:, mi]
            lo, hi = np.percentile(100 * w_i / w_c, [2.5, 97.5])
            print(f"  {m:<10} 保留起奏={keep:6.2f}%  切碎率={cut:6.2f}%  CI[{lo:.2f},{hi:.2f}]  "
                  f"(affected={a}, retained={r}, correct={c}, inserted={i})")
            out.append(dict(mask_pct=step * 5, method=m, affected=a, retained=r,
                            correct=c, inserted=i, onset_keep_pct=round(keep, 5),
                            cut_pct=round(cut, 5), cut_lo=round(lo, 5), cut_hi=round(hi, 5)))

        for m in METHODS[1:]:
            dm, cm = METHODS.index("diffusion"), METHODS.index(m)
            wd = 100 * (weights @ per_song["ins"][:, dm]) / (weights @ per_song["corr"][:, dm])
            wc = 100 * (weights @ per_song["ins"][:, cm]) / (weights @ per_song["corr"][:, cm])
            d = wd - wc
            lo, hi = np.percentile(d, [2.5, 97.5])
            pt = 100 * per_song["ins"][:, dm].sum() / per_song["corr"][:, dm].sum() - \
                 100 * per_song["ins"][:, cm].sum() / per_song["corr"][:, cm].sum()
            print(f"    Δ diffusion-{m:<9} = {pt:+6.2f} pp  95%CI [{lo:+.2f}, {hi:+.2f}]")
        print()

    dest = ROOT / "checks" / "rhythm.csv"
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print("写入:", dest)


if __name__ == "__main__":
    main()
