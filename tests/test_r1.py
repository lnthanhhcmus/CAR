"""Offline tests of the unified pipeline (no model weights, no downloads)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_tmp = tempfile.mkdtemp()
os.environ["CAR_WORK"] = _tmp

from PIL import Image  # noqa: E402
from r1 import common, infer, prompts, retrieve, score  # noqa: E402


def _toy(n=4000, d=32, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n, d)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    rels = np.array(sorted(retrieve.PAPER_MAP))[rng.integers(0, 23, n)]
    texts = [f"statement {i} ({r})" for i, r in enumerate(rels)]
    return emb, rels, texts, rng


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.emb, self.rels, self.texts, self.rng = _toy()
        self.index = retrieve.NumpyIndex(self.emb)
        self.q = self.emb[7] + 0.3 * self.emb[11]

    def R(self, **kw):
        return retrieve.Retriever(self.index, self.rels, self.texts, tau=-1.0, **kw)

    def test_maps_are_partitions(self):
        for name in ["paper", "legacy", "onto", "useA", "rand1", "rand2", "rand3"]:
            m = retrieve.stage_map(name)
            self.assertEqual(set(m), set(retrieve.PAPER_MAP))
            self.assertTrue(set(m.values()) <= set("PAI"))
        sizes = [list(retrieve.random_map(1).values()).count(s) for s in "PAI"]
        self.assertEqual(sizes, [6, 9, 8])
        self.assertNotEqual(retrieve.random_map(1), retrieve.random_map(2))

    def test_car_blocks_follow_mapping_and_bound(self):
        rows, log = self.R().retrieve(self.q)
        self.assertEqual(len(rows), 9)
        for block, text, s, c in rows:
            rel = text.split("(")[1][:-1]
            self.assertEqual(retrieve.PAPER_MAP[rel], block)
            self.assertGreaterEqual(c + 1e-6, s if s > 0 else c)
        self.assertEqual(len({r[1] for r in rows}), 9)
        self.assertEqual(len(log), 2)
        bound = np.degrees(np.arcsin(0.4 / 0.6))
        for e in log:
            self.assertLessEqual(e["angle"], bound + 1e-3)

    def test_alpha1_gamma0_equals_single_typed(self):
        a, _ = self.R(alpha=1.0, gamma=0.0).retrieve(self.q)
        b, _ = self.R(mode="single_typed").retrieve(self.q)
        self.assertEqual([r[1] for r in a], [r[1] for r in b])

    def test_flat_is_plain_top_k(self):
        rows, _ = self.R(mode="single_flat").retrieve(self.q)
        q = self.q / np.linalg.norm(self.q)
        top = np.argsort(-(self.emb @ q))[:9]
        self.assertEqual([r[1] for r in rows], [self.texts[i] for i in top])

    def test_rocchio_untyped_no_repeats(self):
        rows, log = self.R(mode="rocchio").retrieve(self.q)
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({r[1] for r in rows}), 9)
        self.assertEqual({r[0] for r in rows}, {"round1", "round2", "round3"})

    def test_stage_subsets_are_prefixes(self):
        full, _ = self.R().retrieve(self.q)
        p, _ = self.R(n_stages=1).retrieve(self.q)
        pa, _ = self.R(n_stages=2).retrieve(self.q)
        self.assertEqual([r[1] for r in p], [r[1] for r in full[:3]])
        self.assertEqual([r[1] for r in pa], [r[1] for r in full[:6]])

    def test_order_and_k(self):
        rows, _ = self.R(order="IAP").retrieve(self.q)
        self.assertEqual([r[0] for r in rows], list("IIIAAAPPP"))
        rows, _ = self.R(k_final=5).retrieve(self.q)
        self.assertEqual(len(rows), 15)

    def test_legacy_sends_isafter_to_first_stage(self):
        r = self.R(legacy=True)
        self.assertTrue(all(r.stage_of[self.rels == "isAfter"] == "P"))
        self.assertTrue(all(self.R().stage_of[self.rels == "isAfter"] == "A"))

    def test_torch_index_matches_numpy(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        t = retrieve.TorchIndex(self.emb, device="cpu")
        q = (self.q / np.linalg.norm(self.q)).astype(np.float32)
        a, _ = self.index.search(q, 50)
        b, _ = t.search(q, 50)
        self.assertEqual(list(a), list(b))


class PromptTests(unittest.TestCase):
    def test_baseline_is_car_prompt_minus_block(self):
        streams = {"I": [["P", "a cup can be made of plastic", 0.3, 0.3]],
                   "Q": [["A", "PersonX pours water. As a result, the cup is full", 0.2, 0.25],
                         ["P", "a cup can be made of plastic", 0.3, 0.3]],
                   "C": [["I", "PersonX wants to drink", 0.2, 0.2]]}
        block = prompts.knowledge_block(streams)
        self.assertEqual(block.count("a cup can be made of plastic"), 1)
        for ds in ["scienceqa", "aokvqa", "mmmu", "textvqa"]:
            row = dict(question="What is shown?", choices=["cup", "dog"] if ds != "textvqa" else [],
                       ocr_tokens=["abc"])
            car = prompts.render(ds, row, "a cup on a table", block)
            base = prompts.render(ds, row, "a cup on a table", "")
            self.assertEqual(car.replace(block + "\n\n", ""), base, ds)
            self.assertIn("a cup on a table", base)

    def test_hint_style_adds_the_same_context_to_every_condition(self):
        row = dict(question="Which is heavier?", choices=["a", "b"], hint="Both objects are made of iron.")
        blk = prompts.knowledge_block({"I": [["P", "iron is a metal", 0.3, 0.3]], "Q": [], "C": []})
        base, car = (prompts.render("scienceqa", row, "cap", x, 1, "hint") for x in ("", blk))
        self.assertIn("Context:\nBoth objects are made of iron.", base)
        self.assertEqual(car.replace(blk + "\n\n", ""), base)
        self.assertNotIn("Context", prompts.render("scienceqa", row, "cap", blk, 1))
        self.assertEqual(prompts.render("scienceqa", dict(row, hint=""), "cap", "", 1, "hint"),
                         prompts.render("scienceqa", row, "cap", "", 1))
        self.assertIn("Both objects are made of iron.", prompts.render_minimal("scienceqa", row, "hint"))
        self.assertNotIn("iron", prompts.render_minimal("scienceqa", row))

    def test_sel_style_moves_the_block_before_the_instructions(self):
        streams = {"I": [["P", "iron is a metal", 0.3, 0.3]], "Q": [["A", "x causes y", 0.2, 0.2]], "C": []}
        for ds, style in [("scienceqa_dev", "hint+sel"), ("aokvqa", "sel"), ("mmmu_dev", "direct+sel"), ("textvqa", "sel")]:
            row = dict(question="Which is heavier?", choices=[] if "textvqa" in ds else ["a", "b"], hint="ctx")
            blk = prompts.knowledge_block(streams, style)
            self.assertIn("Optional Background Knowledge", blk)
            self.assertNotIn("Retrieved Commonsense Knowledge", blk)
            text = prompts.render(ds, row, "cap", blk, 1, style)
            base = prompts.render(ds, row, "cap", "", 1, style)
            self.assertEqual(text.replace(blk + "\n\n", ""), base, ds)
            self.assertGreater(text.index(blk), text.index("Which is heavier?"), ds)
            self.assertTrue(base.endswith(text[text.index(blk) + len(blk) + 2:]), ds)
            self.assertEqual(base, prompts.render(ds, row, "cap", "", 1, style.replace("+sel", "").replace("sel", "default")))

    def test_flat_block_has_no_stage_labels(self):
        block = prompts.knowledge_block({"Q": [["flat", "x is y", 0.1, 0.1]]})
        self.assertNotIn("Observation", block)
        self.assertIn("- x is y", block)
        self.assertEqual(prompts.knowledge_block({"Q": []}), "")


class ScoreTests(unittest.TestCase):
    def test_parse_mc(self):
        ch = ["red", "green", "blue", "black"]
        self.assertEqual(score.parse_mc("Reasoning...\nAnswer: B", ch), 1)
        self.assertEqual(score.parse_mc("Answer: (C) blue", ch), 2)
        self.assertEqual(score.parse_mc("The answer is D.", ch), 3)
        self.assertEqual(score.parse_mc("Answer: green", ch), 1)
        self.assertEqual(score.parse_mc("Answer: A\nwait.\nAnswer: B", ch), 1)
        self.assertEqual(score.parse_mc("I cannot tell", ch), -1)
        self.assertEqual(score.parse_mc("Answer: unanswerable", ch), -1)
        self.assertEqual(score.parse_mc("Answer: E", ch), -1)

    def test_mcnemar(self):
        self.assertAlmostEqual(score.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(score.mcnemar_exact(1, 9), 2 * (1 + 10) / 2 ** 10)
        self.assertAlmostEqual(score.mcnemar_exact(5, 5), 1.0)

    def test_vqa(self):
        self.assertAlmostEqual(score.vqa_score("Nokia", ["nokia"] * 10), 1.0)
        self.assertAlmostEqual(score.vqa_score("x", ["nokia"] * 10), 0.0)


class EndToEndTests(unittest.TestCase):
    def test_infer_resume_and_compare(self):
        ds = "scienceqa"
        rows = [dict(id=f"q{i}", question=f"question {i}?", choices=["a", "b", "c"], answer=i % 3,
                     images=[Image.new("RGB", (8, 8))], kind="mc", group="g") for i in range(10)]
        common_load = infer.load_rows
        infer.load_rows = lambda d, limit=None: rows[:limit] if limit else rows
        try:
            out = common.RUNS / ds
            (out / "retr").mkdir(parents=True, exist_ok=True)
            common.save_json(out / "captions.json", {r["id"]: "a caption" for r in rows})
            fake = [dict(id=r["id"], streams={s: [["P", f"fact {s}", 0.2, 0.2]] for s in "IQC"},
                         log={s: [] for s in "IQC"}) for r in rows]
            common.save_json(out / "retr" / "car.json", fake)
            calls = []

            def gen(texts, images, max_new, temperature):
                calls.append(len(texts))
                return ["Answer: " + ("A" if "fact I" in t else "B") for t in texts]

            s0 = infer.run(ds, "none", generate=gen, chunk=4, batch=2)
            s1 = infer.run(ds, "car", generate=gen, chunk=4, batch=2)
            self.assertEqual(s0["n"], 10)
            self.assertEqual(s0["correct"], 3.0)      # answers 1 at i = 1, 4, 7
            self.assertEqual(s1["correct"], 4.0)      # answers 0 at i = 0, 3, 6, 9
            n = len(calls)
            infer.run(ds, "car", generate=gen, chunk=4, batch=2)
            self.assertEqual(len(calls), n)           # resume: nothing recomputed
            c = score.compare(ds, "qwen", "none", "car", n_boot=200)
            self.assertEqual((c["gained"], c["lost"]), (4, 3))
            self.assertAlmostEqual(c["p"], 1.0)
            only = infer.build_inputs(ds, rows, "only_Q", "qwen")
            common.save_json(out / "retr" / "car.json", fake)
            text = next(iter(only))[1]
            self.assertIn("fact Q", text)
            self.assertNotIn("fact I", text)
        finally:
            infer.load_rows = common_load


if __name__ == "__main__":
    unittest.main()
