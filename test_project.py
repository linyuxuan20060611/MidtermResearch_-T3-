import csv
import hashlib
import json
import unittest
import wave
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch

import analysis
import experiment as ex
import intervals
from listen_data import bundle, comparison
from rerun import common_pairs, overlap, pair_counts
from stability import SEEDS, training_rows

ROOT = Path("results")
CHECKS = ROOT / "checks"
MEDIA = Path("appendix")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def presented(tokens):
    x = np.array(tokens, dtype=int)
    for i, v in enumerate(x):
        if v == ex.HOLD and (i == 0 or x[i-1] == ex.REST):
            x[i] = ex.REST
    return x


class Metrics(unittest.TestCase):
    def test_leaving_out_the_turn_loses_two_edges(self):
        y = np.array([74, 72, 74])
        m = np.array([False, True, False])
        np.testing.assert_array_equal(pair_counts(y, m, np.array([74, ex.HOLD, 74])), [2, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(pair_counts(y, m, np.array([74, 70, 74])), [2, 0, 2, 2, 0, 0])

    def test_extra_note_changes_adjacency(self):
        y, x = np.array([72, ex.HOLD, 69]), np.array([76, 80, 69])
        mask = np.ones(3, dtype=bool)
        np.testing.assert_array_equal(pair_counts(y, mask, x), [1, 1, 1, 1, 1, 1])
        self.assertEqual(ex.measure(y, mask, x)[4:].tolist(), [1, 1])
        mask[:] = False
        np.testing.assert_array_equal(pair_counts(y, mask, x), [0] * 6)

    def test_paired_draws_keep_whole_songs(self):
        rows = [dict(region="a", piece="1"), dict(region="a", piece="1"), dict(region="b", piece="1")]
        counts = np.zeros((3, 3, 3, 4, 6), dtype=int)
        counts[..., 0] = 2
        counts[:, :, 0, 0, 3] = 1
        counts[:, :, 1, 0, 3] = 2
        for row in analysis.paired(rows, counts):
            self.assertEqual([row[k] for k in ("delta_pp", "low_pp", "high_pp")], [50., 50., 50.])

    def test_common_onsets(self):
        x = np.array([60, 64, 67, 65])
        y = np.array([60, 63, 61, ex.HOLD])
        z = np.array([ex.HOLD, 64, 68, 60])
        mask = np.ones(4, dtype=bool)
        self.assertEqual(common_pairs(x, mask, y, z), [1, 0, 1])
        mask[1:3] = False
        self.assertEqual(common_pairs(x, mask, y, z), [0, 0, 0])

    def test_fill_steps(self):
        seq = np.array([69, 129, 62, 64, 128, 64], dtype=np.uint8)
        steps = np.array([3, 1, 3, 2, 2, 1])
        self.assertEqual(analysis.step_counts(seq, steps), [3, 1, 1, 1, 0, 1])

    def test_repeated_pitch(self):
        y = np.array([70, 70])
        m = np.array([True, True])
        self.assertEqual(pair_counts(y, m, np.array([74, 74]))[3], 1)
        self.assertEqual(pair_counts(y, m, np.array([74, 75]))[3], 0)

    def test_shift_does_not_move_rests_or_holds(self):
        def row(*x):
            return "beijing", "song", 0, np.array(x)
        ref = row(67, 129, 128, 69)
        shifted = row(65, 129, 128, 67)
        other = row(65, 128, 129, 67)
        self.assertEqual(overlap([ref], [shifted])[0]["shift"], -2)
        self.assertEqual(overlap([ref], [other]), [])
        self.assertEqual(overlap([ref, shifted], [shifted])[0]["shift"], 0)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = read_json(ROOT / "experiment.json")
        with np.load(ROOT / "sequences.npz", allow_pickle=False) as data:
            cls.gen = data["generated"]

    def test_tables(self):
        for filename, records in analysis.summarize(ROOT, CHECKS).items():
            self.assertEqual(read_csv(CHECKS / filename), [{k: str(v) for k, v in r.items()} for r in records])
        refits = []
        for seed in SEEDS:
            record = read_json(ROOT / "refits" / str(seed) / "experiment.json")
            refits.extend(training_rows(record))
        self.assertEqual(read_csv(ROOT / "refits/stability.csv"),
                         [{k: str(v) for k, v in r.items()} for r in refits])

    def test_song_groups(self):
        groups = {}
        with (ROOT / "split.tsv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        for r in rows:
            key = r["region"], r["piece"]
            self.assertEqual(groups.setdefault(key, r["split"]), r["split"])
        for region, detail in self.study["splits"].items():
            for split, counts in detail.items():
                group = [r for r in rows if r["region"] == region and r["split"] == split]
                self.assertEqual(counts, dict(songs=len(set(r["piece"] for r in group)), windows=len(group)))
        pairs = read_csv(CHECKS / "overlap.csv")
        self.assertEqual((len(pairs), sum(x["shift"] == "0" for x in pairs)), (27, 25))

    def test_saved_weights_and_reverse_path(self):
        self.assertEqual(hashlib.sha256((ROOT / "model.pt").read_bytes()).hexdigest(),
                         read_json(CHECKS / "environment.json")["model_sha256"])
        paths = [ROOT / "model.pt"] + [ROOT / "refits" / str(seed) / "model.pt" for seed in SEEDS]
        for path in paths:
            model = ex.Denoiser()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            model.eval()
            self.assertEqual(sum(t.numel() for t in model.parameters()), self.study["params"])
            x = torch.tensor([[60, ex.MASK, ex.HOLD, ex.MASK]])
            trace = []
            pred = ex.restore(model, x, 4, torch.Generator().manual_seed(7), trace=trace)
            self.assertEqual(len(trace), 4)
            self.assertFalse((pred == ex.MASK).any())
            torch.testing.assert_close(pred[x != ex.MASK], x[x != ex.MASK])
        trace = read_json(CHECKS / "trace.json")
        path = np.array(trace["reverse"])
        np.testing.assert_array_equal(path[0], np.where(np.array(trace["first"]) <= 10, ex.MASK, trace["ref"]))
        self.assertEqual(path.shape, (11, 32))
        for before, after in zip(path, path[1:]):
            known = before != ex.MASK
            np.testing.assert_array_equal(before[known], after[known])
        self.assertFalse(np.any(path[-1] == ex.MASK))

    def test_generated(self):
        self.assertEqual(ex.summarize_sequences(self.gen), self.study["generation"]["generated"])
        self.assertEqual(len(set(map(tuple, self.gen))), self.study["generation"]["unique"])
        self.assertEqual((MEDIA / "listen-data.js").read_text(encoding="utf-8"), bundle(ROOT))

    def test_generation_order(self):
        model = ex.Denoiser()
        model.load_state_dict(torch.load(ROOT / "model.pt", weights_only=True, map_location="cpu"))
        model.eval()
        seed = intervals.SEEDS[0]
        rng = torch.Generator().manual_seed(seed)
        order = torch.Generator().manual_seed(seed + 10000)
        first, second, steps = intervals.generate(model, rng, order, batch=8)
        full = torch.full((8, ex.LENGTH), ex.MASK, dtype=torch.long)
        trace = []
        ref = ex.restore(model, full, ex.STEPS, torch.Generator().manual_seed(seed), trace=trace)
        np.testing.assert_array_equal(first, ref.numpy())
        np.testing.assert_array_equal(steps, (torch.stack(trace) != ex.MASK).sum(dim=0).numpy())
        self.assertFalse(np.any(second >= ex.MASK))
        with np.load(CHECKS / "generation.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["seeds"], intervals.SEEDS)
            self.assertEqual(data["parallel"].shape, (4096, 32))
            self.assertEqual(data["serial"].shape, data["parallel"].shape)
            self.assertEqual(data["steps"][8, [0, 4]].tolist(), [4, 4])
            a, b = data["parallel"][8], data["serial"][8]
            self.assertEqual(np.flatnonzero(a != b).tolist(), [4])
            self.assertEqual((a[0], a[4], b[4], a[6]), (69, 62, 69, 67))

    def test_shared_counts(self):
        for row in read_csv(CHECKS / "distances.csv"):
            record = self.study["generation"][row["method"]]
            self.assertEqual(int(row["intervals"]), record["intervals"])
            self.assertEqual(int(row["large"]), record["large"])
        with np.load(CHECKS / "onsets.npz", allow_pickle=False) as z:
            shared = z["shared"].sum(axis=(1, 2))
            self.assertEqual(z["distances"].sum(), self.study["generation"]["real"]["intervals"])
        for item, total in zip(read_csv(CHECKS / "common.csv"), shared, strict=True):
            self.assertEqual(total.tolist(), [int(item[k]) for k in
                                              ("common", "diffusion_correct", "position_correct")])
        self.assertEqual(shared[2].tolist(), [11167, 4680, 4666])
        self.assertEqual([self.study["examples"][1]["variants"][k]["counts"][4:]
                          for k in ("4", "10", "16")], [[0, 1], [1, 9], [0, 9]])

    def test_examples_and_audio(self):
        examples = {}
        for example in self.study["examples"]:
            name = example["region"]
            ref = np.array(example["ref"])
            examples[name + "_original"] = ref
            for step, variant in example["variants"].items():
                m, x = np.array(variant["mask"]), np.array(variant["pred"])
                np.testing.assert_array_equal(x[~m], ref[~m])
                self.assertEqual(ex.measure(ref, m, x).tolist(), variant["counts"])
                examples[name + "_reconstruction_" + str(5 * int(step))] = x
        for letter, i in zip("AB", self.study["selected"]):
            examples["generated_" + letter] = self.gen[i]
        for method, seq in comparison(ROOT).items():
            examples["sampling_" + method] = np.array(seq)
        self.assertEqual(len(examples), 12)
        for name, seq in examples.items():
            with self.subTest(name=name):
                notes = presented(seq)
                xml = (MEDIA / (name + ".musicxml")).read_bytes()
                np.testing.assert_array_equal(ex.parse_score(xml), notes)
                self.assertTrue(ET.parse(MEDIA / (name + ".svg")).getroot().tag.endswith("svg"))
                with wave.open(str(MEDIA / (name + ".wav")), "rb") as audio:
                    self.assertEqual((audio.getnchannels(), audio.getframerate(),
                                      audio.getnframes(), audio.getsampwidth()), (1, 24000, 120000, 2))
                    got = np.frombuffer(audio.readframes(120000), dtype="<i2")
                target = np.zeros(120000)
                for i in np.flatnonzero(notes < ex.REST):
                    j = i + 1
                    while j < len(notes) and notes[j] == ex.HOLD:
                        j += 1
                    t = np.arange((j - i) * 3750) / 24000
                    f = 440 * 2 ** ((notes[i] - 69) / 12)
                    tone = sum(np.sin(2 * np.pi * f * t * k) / k ** 1.6 for k in (1, 2, 3, 4))
                    env = np.minimum(t / .012, 1) * np.minimum(t[::-1] / .035, 1) * np.exp(-2 * t)
                    target[i * 3750:j * 3750] = np.round(.36 * tone * env * 32767)
                self.assertLessEqual(np.abs(got - target).max(), 1)

    def test_report_numbers(self):
        with ZipFile("第三题研究报告.docx") as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
        tables = [[["".join(t.text or "" for t in c.findall(".//{*}t")) for c in r.findall("{*}tc")]
                   for r in tbl.findall("{*}tr")] for tbl in root.findall(".//{*}tbl")]
        source = [r for r in analysis.original_tables(ROOT) if r["repeat"] == "pooled"]
        self.assertEqual(len(tables), 10)
        for record, cells in zip(source, tables[1][1:], strict=True):
            self.assertEqual([f'{record[k]:.2f}%' for k in ("token_pct", "pitch_pct", "contour_pct")],
                             cells[2:])
        for name, cells in zip(("real", "generated"), tables[2][1:], strict=True):
            g = self.study["generation"][name]
            self.assertEqual([f'{100 * g[k] / g["intervals"]:.2f}%' for k in ("up", "down", "flat", "large")],
                             cells[3:])
        cpu = [r for r in read_csv(CHECKS / "summary.csv") if r["subset"] == "all"]
        for r, cells in zip(cpu[::4], tables[4][1:], strict=True):
            self.assertEqual([f"{float(r[k]):.2f}%" for k in ("retention_pct", "conditional_pct", "contour_pct")],
                             cells[2:])
        for r, cells in zip(cpu[3::4], tables[5][1:], strict=True):
            self.assertEqual(f"{float(r['contour_pct']):.2f}%", cells[1])
        sampling = read_csv(CHECKS / "sampling.csv")
        for i, cells in zip((0, 3), tables[3][1:], strict=True):
            row, same = sampling[i:i+2]
            self.assertEqual(cells[1:4], [f"{int(row['intervals']):,}", f"{int(row['large']):,}",
                                          f"{float(row['large_pct']):.2f}%"])
            self.assertIn(f"{float(same['large_pct']):.2f}%", cells[4])
        common = read_csv(CHECKS / "common.csv")
        for row, cells, fixed in zip(common, tables[6][1:], tables[7][1:], strict=True):
            self.assertEqual(cells[1], f"{int(row['common']):,}")
            self.assertEqual(cells[2:4], [f"{float(row[k]):.2f}%" for k in ("diffusion_pct", "position_pct")])
            self.assertEqual(fixed[4], f"{float(row['fixed_pct']):.2f}%")
        fits = read_csv(ROOT / "refits/stability.csv")
        for seed, cells in zip(SEEDS, tables[8][2:], strict=True):
            rs = [r for r in fits if int(r["seed"]) == seed and r["method"] != "unigram"]
            diffs = [100 * (int(a["correct"]) - int(b["correct"])) / int(a["affected"])
                     for a, b in zip(rs[::2], rs[1::2])]
            self.assertEqual([f"{x:+.2f}".replace("-", "−") for x in diffs], cells[1:4])


if __name__ == "__main__":
    unittest.main()
