"""LaTeX fragments of the supplement, generated from the per-question prediction files."""
import json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
# CAR_WORK must contain the unpacked results/*.tar.gz (a "runs" directory)
os.environ.setdefault("CAR_WORK", str(REPO / "work"))
sys.path.insert(0, str(REPO))
from r1 import score, common, prompts, retrieve
F = str(REPO / "analysis" / "tables") + "/"
os.makedirs(F, exist_ok=True)
MOD = {"qwen": "Qwen2-VL", "phi": "Phi-3.5-Vision", "llava": "LLaVA-1.6"}
DS = {"scienceqa": "ScienceQA", "aokvqa": "A-OKVQA", "mmmu": "MMMU", "textvqa": "TextVQA"}
base = {"scienceqa": "none__hint", "aokvqa": "none", "mmmu": "none__direct", "textvqa": "none"}
st = {"scienceqa": "hint", "aokvqa": "", "mmmu": "direct", "textvqa": ""}
C = {}
def cmp(ds, m, a, b):
    k = (ds, m, a, b)
    if k not in C:
        C[k] = score.compare(ds, m, a, b)
    return C[k]
def summ(ds, m, run):
    return json.load(open(common.RUNS / ds / "pred" / m / run / "summary.json"))
def has(ds, m, run):
    return (common.RUNS / ds / "pred" / m / run / "summary.json").exists()
def run(c, ds, sel=False):
    f = [x for x in (st[ds], "sel" if sel else "") if x]
    return c + ("__" + "+".join(f) if f else "")
def pv(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"
def sg(x):
    return f"${x:+.2f}$".replace("-", "-")
def ci(c):
    return f"$[{c[0]:+.2f},\\,{c[1]:+.2f}]$"
def gl(c):
    return f"{c['gained']}/{c['lost']}" if c.get("gained") is not None else "n/a"
def star(c):
    return "*" if c["p"] < 0.05 else ""
W = lambda name, s: open(F + name, "w").write(s)

# ---- main: 12 pairs
rows = []
for m in ("qwen", "phi", "llava"):
    for i, ds in enumerate(("scienceqa", "aokvqa", "mmmu", "textvqa")):
        c = cmp(ds, m, base[ds], run("k1", ds, True))
        ua, ub = summ(ds, m, base[ds])["unparsed"], summ(ds, m, run("k1", ds, True))["unparsed"]
        rows.append(f"{MOD[m] if i == 0 else ''} & {DS[ds]} & {c['n']:,} & {c['acc_a']:.2f} & {c['acc_b']:.2f} & {sg(c['diff'])} & {ci(c['ci95'])} & {gl(c)} & {pv(c['p'])} & {ua}/{ub}\\\\")
    rows.append("\\addlinespace")
W("main.tex", "\n".join(rows[:-1]))

# ---- presentation (Qwen) and full standard block for the other backbones
rows = []
for lab, c0, sel in (("Full, standard", "car", False), ("Full, optional", "car", True), ("Compact, standard", "k1", False), ("Compact, optional (CAR)", "k1", True)):
    cells = []
    for ds in ("scienceqa", "aokvqa", "mmmu", "textvqa"):
        c = cmp(ds, "qwen", base[ds], run(c0, ds, sel))
        cells.append(f"{c['acc_b']:.2f} ({sg(c['diff'])}, {pv(c['p'])})")
    rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
b = " & ".join(f"{summ(ds, 'qwen', base[ds])['accuracy']:.2f}" for ds in ("scienceqa", "aokvqa", "mmmu", "textvqa"))
W("present.tex", f"No retrieval & {b}\\\\\n" + "\n".join(rows))
rows = []
for m in ("qwen", "phi", "llava"):
    cells = []
    for ds in ("scienceqa", "aokvqa", "mmmu", "textvqa"):
        if has(ds, m, run("car", ds)) and has(ds, m, base[ds]):
            c = cmp(ds, m, base[ds], run("car", ds))
            cells.append(f"{c['acc_a']:.2f} / {c['acc_b']:.2f} ({sg(c['diff'])}, {pv(c['p'])})")
        else:
            cells.append("not run")
    rows.append(f"{MOD[m]} & " + " & ".join(cells) + "\\\\")
W("fullstd.tex", "\n".join(rows))

# ---- template effect
rows = []
for lab, ds, a, b_ in (("ScienceQA, minimal template", "scienceqa", "none__hint", "minimal__hint"),
                       ("A-OKVQA, minimal template", "aokvqa", "none", "minimal"),
                       ("TextVQA, minimal template", "textvqa", "none", "minimal"),
                       ("MMMU, minimal template", "mmmu", "none__n1024", "minimal__n1024"),
                       ("MMMU, direct answer", "mmmu", "none__n1024", "none__direct"),
                       ("ScienceQA, without the context field", "scienceqa", "none__hint", "none")):
    c = cmp(ds, "qwen", a, b_)
    rows.append(f"{lab} & {c['acc_a']:.2f} & {c['acc_b']:.2f} & {sg(c['diff'])} & {ci(c['ci95'])} & {pv(c['p'])}\\\\")
W("template.tex", "\n".join(rows))

# ---- strategies
rows = []
S = (("Single-pass, untyped", "flat"), ("Single-pass, stage-typed", "typed1"), ("Rocchio feedback, untyped", "rocchio"),
     ("Staged, recursive query update", "recur"), ("Staged, anchored query update (CAR retrieval)", "car"))
cols = (("scienceqa", "none", ""), ("aokvqa", "none", ""), ("mmmu", "none__direct", "__direct"))
rows.append("No retrieval & " + " & ".join(f"{summ(ds, 'qwen', b_)['accuracy']:.2f} & " for ds, b_, s in cols) + "\\\\")
for lab, c0 in S:
    cells = []
    for ds, b_, suf in cols:
        if not has(ds, "qwen", c0 + suf):
            cells.append("-- & ")
            continue
        c = cmp(ds, "qwen", b_, c0 + suf)
        v = "" if c0 == "car" else pv(cmp(ds, "qwen", c0 + suf, "car" + suf)["p"])
        cells.append(f"{c['acc_b']:.2f} ({pv(c['p'])}) & {v}")
    rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
W("strategy.tex", "\n".join(rows))

# ---- ablations
A = (("Stages", "Perception only", "car_P"), ("", "Perception and Affordance", "car_PA"),
     ("Streams", "Image only", "only_I"), ("", "Question only", "only_Q"), ("", "Caption only", "only_C"),
     ("Stage order", "Inference, Affordance, Perception", "ord_IAP"), ("", "Affordance, Perception, Inference", "ord_API"),
     ("Mapping", "ATOMIC$^{20}_{20}$ ontological groups", "map_onto"), ("", "ObjectUse and CapableOf in Affordance", "map_useA"),
     ("", "Random partition, seed 1", "map_rand1"), ("", "Random partition, seed 2", "map_rand2"), ("", "Random partition, seed 3", "map_rand3"),
     ("Mechanisms", "$\\alpha=0$ (no anchor)", "a0"), ("", "$\\gamma=0$ (no re-ranking)", "g0"), ("", "$\\alpha=0$, $\\gamma=0$", "a0g0"),
     ("Budget", "$K_{final}=1$", "k1"), ("", "$K_{final}=5$", "k5"), ("", "$K_{final}=7$", "k7"), ("", "$K_{final}=9$", "k9"))
cols = (("mmmu", "__direct"), ("scienceqa", ""), ("aokvqa", ""))
rows = ["Full configuration & $K_{final}=3$, P, A, I, mapping of Table~1 & " + " & ".join(f"{summ(ds, 'qwen', 'car' + s)['accuracy']:.2f}" for ds, s in cols) + "\\\\", "\\addlinespace"]
for fac, lab, c0 in A:
    cells = []
    for ds, suf in cols:
        if not has(ds, "qwen", c0 + suf):
            cells.append("--")
            continue
        c = cmp(ds, "qwen", "car" + suf, c0 + suf)
        cells.append(f"{c['acc_b']:.2f} ({pv(c['p'])})")
    if fac and fac != "Stages":
        rows.append("\\addlinespace")
    rows.append(f"{fac} & {lab} & " + " & ".join(cells) + "\\\\")
W("abl.tex", "\n".join(rows))

# ---- development grid
devb = (("scienceqa_dev", "none__hint", "hint"), ("aokvqa_dev", "none", ""), ("mmmu_dev", "none__direct", "direct"), ("textvqa_dev", "none", ""))
G = (("Full block", "car", 27, True), ("Compact block, one statement per stage", "k1", 9, True), ("Question stream only", "only_Q", 9, False),
     ("Question stream, one per stage", "k1_Q", 3, False), ("Question and caption, one per stage", "k1_QC", 6, False), ("Single-pass, untyped", "flat", 27, False))
rows = ["No retrieval & 0 & & " + " & ".join(f"{summ(ds, 'qwen', b_)['accuracy']:.2f}" for ds, b_, f in devb) + f" & {sum(summ(ds, 'qwen', b_)['accuracy'] for ds, b_, f in devb) / 4:.2f}\\\\", "\\addlinespace"]
for lab, c0, n, full in G:
    for sel in (False, True):
        accs = []
        for ds, b_, f in devb:
            fl = "+".join(x for x in (f, "sel" if sel else "") if x)
            accs.append(summ(ds, "qwen", c0 + ("__" + fl if fl else ""))["accuracy"])
        rows.append(f"{lab if not sel else ''} & {n if not sel else ''} & {'optional' if sel else 'standard'} & " + " & ".join(f"{a:.2f}" for a in accs) + f" & {sum(accs) / 4:.2f}\\\\")
W("dev.tex", "\n".join(rows))

# ---- drift
rows = []
for lab, c0 in (("Anchored, $\\alpha=0.6$ (CAR)", "car"), ("Anchored, $K_{final}=1$ (final setting)", "k1"), ("Recursive, $\\alpha=0.6$", "recur"), ("Rocchio feedback, recursive", "rocchio"), ("No anchor, $\\alpha=0$", "a0")):
    cells = []
    for ds in ("mmmu", "aokvqa", "scienceqa"):
        if (common.RUNS / ds / "retr" / f"{c0}.json").exists():
            d = retrieve.drift_stats(ds, c0)
            cells.append(f"{d['mean']:.1f} & {d['p95']:.1f} & {d['max']:.1f}" if d else "-- & -- & --")
        else:
            cells.append("-- & -- & --")
    rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
W("drift.tex", "\n".join(rows))

# ---- step-by-step MMMU
rows = []
for lab, c0 in (("No retrieval", "none"), ("Single-pass, untyped", "flat"), ("Single-pass, stage-typed", "typed1"), ("Rocchio feedback, untyped", "rocchio"), ("CAR retrieval, full block, standard", "car")):
    s = summ("mmmu", "qwen", c0 + "__n1024")
    p = "" if c0 == "none" else pv(cmp("mmmu", "qwen", "none__n1024", c0 + "__n1024")["p"])
    rows.append(f"{lab} & {s['accuracy']:.2f} & {s['unparsed']} & {p}\\\\")
W("steps.tex", "\n".join(rows))

# ---- prompt listings rendered by the released code
dummy = lambda n: ["{choice A}", "{choice B}", "{choice C}", "{choice D}"][:n]
streams = {"I": [["P", "{perception statement}", 1, 1], ["A", "{affordance statement}", 1, 1], ["I", "{inference statement}", 1, 1]]}
L = {}
for ds, style, n in (("scienceqa", "hint", 3), ("aokvqa", "default", 4), ("mmmu", "direct", 4), ("textvqa", "default", 0)):
    row = dict(question="{question}", choices=dummy(n), hint="{context field}", ocr_tokens=["{OCR tokens}"] if ds == "textvqa" else None)
    sty = (style + "+sel") if style != "default" else "sel"
    L[ds] = prompts.render(ds, row, "{caption}", prompts.knowledge_block(streams, sty), 1, sty)
L["std"] = prompts.knowledge_block(streams, "default")
import textwrap
for k, v in L.items():
    out = []
    for line in v.split("\n"):
        out += textwrap.wrap(line, 96, subsequent_indent="  ") or [""]
    W(f"listing_{k}.txt", "\n".join(out))
print("tables written to", F)
