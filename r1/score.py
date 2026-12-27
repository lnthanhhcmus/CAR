"""Scoring and paired comparisons.

Multiple choice: the option letter is parsed from the response. A response without a parsable
option counts as wrong (no random guess). MMMU open questions: numeric match at two decimals
or containment of the reference string. TextVQA: official VQA accuracy per question.
"""
import re
from math import comb, sqrt

import numpy as np

from .common import RUNS, read_json


def parse_mc(response, choices):
    m = re.findall(r"\banswer\s*(?:[:=\-]|is\b)\s*([^\n]+)", response, re.I)
    value = (m[-1] if m else response).strip().strip("*").strip()
    letter = re.match(r"^\(?([a-z])\b[\).]?", value, re.I)
    if letter:
        idx = ord(letter[1].upper()) - 65
        if 0 <= idx < len(choices):
            return idx
    exact = [i for i, c in enumerate(choices) if str(c).strip().casefold() == value.casefold()]
    if len(exact) == 1:
        return exact[0]
    br = re.findall(r"\(([a-z])\)", value, re.I)
    if br:
        idx = ord(br[-1].upper()) - 65
        if 0 <= idx < len(choices):
            return idx
    return -1


def parse_open(response):
    m = re.findall(r"answer\s*[:\-]\s*(.+)", response, re.I)
    return (m[-1] if m else response).strip()


def open_match(gold, pred):
    gold, pred = str(gold).strip().lower(), pred.strip().lower().rstrip(".")
    def num(s):
        try:
            return round(float(s.replace(",", "")), 2)
        except ValueError:
            return s
    g, p = num(gold), num(pred)
    return g == p or (isinstance(g, str) and isinstance(p, str) and g != "" and g in p)


_vqa = None


def vqa_score(pred, answers):
    global _vqa
    if _vqa is None:
        from evaluation.vqa_evaluator import EvalAIAnswerProcessor
        _vqa = EvalAIAnswerProcessor()
    p, gts = _vqa(pred), [_vqa(a) for a in answers]
    accs = [min(1.0, sum(1 for j, a in enumerate(gts) if j != i and a == p) / 3.0) for i in range(len(gts))]
    return float(np.mean(accs)) if accs else 0.0


def judge(dataset, row, raw):
    res = dict(id=row["id"], raw=raw, kind=row["kind"], group=row.get("group", ""))
    if row["kind"] == "mc":
        pred = parse_mc(raw, row["choices"])
        res.update(pred=pred, label=row["answer"], score=float(pred == row["answer"]))
    elif row["kind"] == "open":
        pred = parse_open(raw)
        res.update(pred=pred, label=row["raw_answer"], score=float(open_match(row["raw_answer"], pred)))
    else:
        pred = parse_open(raw)
        res.update(pred=pred, score=vqa_score(pred, row["answers"]))
    return res


def load_run(folder):
    return [r for p in sorted(folder.glob("part-*.json")) for r in read_json(p)]


def summarise(dataset, folder, expected=None):
    res = load_run(folder)
    if expected is not None and len(res) != expected:
        raise ValueError(f"{folder}: {len(res)}/{expected} predictions")
    s = dict(dataset=dataset, n=len(res), accuracy=round(100 * float(np.mean([r["score"] for r in res])), 2),
             correct=float(sum(r["score"] for r in res)),
             unparsed=sum(1 for r in res if r["kind"] == "mc" and r["pred"] == -1))
    mc = [r for r in res if r["kind"] == "mc"]
    if mc and len(mc) != len(res):
        s["mc_n"], s["mc_accuracy"] = len(mc), round(100 * float(np.mean([r["score"] for r in mc])), 2)
    groups = sorted({r["group"] for r in res if r.get("group")})
    if groups:
        s["groups"] = {g: [sum(1 for r in res if r["group"] == g),
                           round(100 * float(np.mean([r["score"] for r in res if r["group"] == g])), 2)]
                       for g in groups}
    return s


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n)


def compare(dataset, model, a, b, n_boot=10000, seed=0):
    """Paired comparison of run b against run a on the same questions."""
    base = RUNS / dataset / "pred" / model
    A = {r["id"]: r["score"] for r in load_run(base / a)}
    B = {r["id"]: r["score"] for r in load_run(base / b)}
    ids = sorted(set(A) & set(B))
    assert len(ids) > 0, "no predictions found for one of the runs"
    assert len(ids) == len(A) == len(B), "runs cover different questions"
    x, y = np.array([A[i] for i in ids]), np.array([B[i] for i in ids])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    d = (y[idx] - x[idx]).mean(axis=1)
    out = dict(dataset=dataset, model=model, a=a, b=b, n=len(ids), acc_a=round(100 * x.mean(), 2),
               acc_b=round(100 * y.mean(), 2), diff=round(100 * (y.mean() - x.mean()), 2),
               ci95=[round(100 * float(np.percentile(d, 2.5)), 2), round(100 * float(np.percentile(d, 97.5)), 2)])
    if set(np.unique(np.concatenate([x, y]))) <= {0.0, 1.0}:
        gained, lost = int(((y == 1) & (x == 0)).sum()), int(((y == 0) & (x == 1)).sum())
        out.update(gained=gained, lost=lost, diff_questions=gained - lost, p=mcnemar_exact(gained, lost),
                   test="McNemar exact")
    else:
        dd = y - x
        signs = rng.choice([-1.0, 1.0], size=(n_boot, len(dd)))
        out.update(p=float(((np.abs((signs * dd).mean(axis=1)) >= abs(dd.mean()) - 1e-12).sum() + 1) / (n_boot + 1)),
                   test="paired permutation")
    return out


def table(dataset=None):
    rows = []
    for f in sorted(RUNS.glob("*/pred/*/*/summary.json")):
        s = read_json(f)
        if dataset and s["dataset"] != dataset:
            continue
        rows.append((s["dataset"], f.parts[-3], f.parts[-2], s["n"], s["accuracy"], s.get("mc_accuracy", ""),
                     s["unparsed"], s.get("seconds_per_question", "")))
    return rows
