"""Collect every number used in the revised paper from the per-question prediction files."""
import json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
# CAR_WORK must contain the unpacked results/*.tar.gz (a "runs" directory)
os.environ.setdefault("CAR_WORK", str(REPO / "work"))
sys.path.insert(0, str(REPO))
from r1 import score, common
R = {}
def acc(ds, m, run):
    s = json.load(open(common.RUNS / ds / "pred" / m / run / "summary.json"))
    return dict(acc=s["accuracy"], n=s["n"], correct=s.get("correct"), unparsed=s.get("unparsed"))
def cmp(ds, m, a, b):
    key = f"{ds}|{m}|{a}|{b}"
    if key not in R:
        c = score.compare(ds, m, a, b)
        R[key] = {k: c.get(k) for k in ("acc_a", "acc_b", "diff", "ci95", "gained", "lost", "p", "n")}
    return R[key]
out = {"main": {}, "present": {}, "strategy": {}, "abl": {}, "dev": {}, "template": {}, "single": {}}
base = {"scienceqa": "none__hint", "aokvqa": "none", "mmmu": "none__direct", "textvqa": "none"}
st = {"scienceqa": "hint", "aokvqa": "", "mmmu": "direct", "textvqa": ""}
def run(c, ds, sel=False, hint=True):
    f = [x for x in ([st[ds]] if (ds != "scienceqa" or hint) else []) if x] + (["sel"] if sel else [])
    return c + ("__" + "+".join(f) if f else "")
for m in ("qwen", "phi", "llava"):
    for ds in base:
        out["main"][f"{m}|{ds}"] = cmp(ds, m, base[ds], run("k1", ds, True))
for ds in base:
    for c, sel in (("car", False), ("car", True), ("k1", False), ("k1", True)):
        out["present"][f"{ds}|{c}|{'sel' if sel else 'std'}"] = cmp(ds, "qwen", base[ds], run(c, ds, sel))
    out["present"][f"{ds}|k1sel_vs_car"] = cmp(ds, "qwen", run("car", ds), run("k1", ds, True))
    out["present"][f"{ds}|carsel_vs_car"] = cmp(ds, "qwen", run("car", ds), run("car", ds, True))
# retrieval strategies at K_final = 3, standard presentation
for ds, b, suf in (("aokvqa", "none", ""), ("mmmu", "none__direct", "__direct"), ("scienceqa", "none", "")):
    for c in ("flat", "typed1", "rocchio", "recur", "car", "car_legacy"):
        p = common.RUNS / ds / "pred" / "qwen" / (c + suf)
        if not (p / "summary.json").exists(): continue
        out["strategy"][f"{ds}|{c}"] = cmp(ds, "qwen", b, c + suf)
        if c != "car":
            out["strategy"][f"{ds}|{c}|vs_car"] = cmp(ds, "qwen", c + suf, "car" + suf)
abl = ["car_P", "car_PA", "only_I", "only_Q", "only_C", "ord_IAP", "ord_API", "map_onto", "map_useA",
       "map_rand1", "map_rand2", "map_rand3", "a0", "g0", "a0g0", "k1", "k5", "k7", "k9"]
for ds, b, suf in (("aokvqa", "none", ""), ("mmmu", "none__direct", "__direct"), ("scienceqa", "none", "")):
    for c in abl:
        p = common.RUNS / ds / "pred" / "qwen" / (c + suf)
        if not (p / "summary.json").exists(): continue
        out["abl"][f"{ds}|{c}"] = cmp(ds, "qwen", "car" + suf, c + suf)
        out["abl"][f"{ds}|{c}|vs_none"] = cmp(ds, "qwen", b, c + suf)
# dev grid
devb = {"scienceqa_dev": ("none__hint", "hint"), "aokvqa_dev": ("none", ""), "mmmu_dev": ("none__direct", "direct"), "textvqa_dev": ("none", "")}
for ds, (b, f) in devb.items():
    out["dev"][f"{ds}|none"] = acc(ds, "qwen", b)
    for c in ("car", "k1", "only_Q", "k1_Q", "k1_QC", "flat"):
        for sel in (False, True):
            fl = "+".join([x for x in (f, "sel" if sel else "") if x])
            r = c + ("__" + fl if fl else "")
            out["dev"][f"{ds}|{c}|{'sel' if sel else 'std'}"] = cmp(ds, "qwen", b, r)
# template effect and hint effect
out["template"]["scienceqa|minimal_vs_none(hint)"] = cmp("scienceqa", "qwen", "minimal__hint", "none__hint")
out["template"]["aokvqa|minimal_vs_none"] = cmp("aokvqa", "qwen", "minimal", "none")
out["template"]["textvqa|minimal_vs_none"] = cmp("textvqa", "qwen", "minimal", "none")
out["template"]["mmmu|minimal_vs_none(n1024)"] = cmp("mmmu", "qwen", "minimal__n1024", "none__n1024")
out["template"]["mmmu|none_direct_vs_n1024"] = cmp("mmmu", "qwen", "none__direct", "none__n1024")
out["template"]["mmmu|car_vs_none(n1024)"] = cmp("mmmu", "qwen", "none__n1024", "car__n1024")
out["template"]["scienceqa|none_vs_none_hint"] = cmp("scienceqa", "qwen", "none", "none__hint")
for m in ("qwen", "phi", "llava"):
    out["template"][f"scienceqa|{m}|car_hint"] = cmp("scienceqa", m, "none__hint", "car__hint")
    for ds, b, c in (("scienceqa", "none", "car"), ("aokvqa", "none", "car"), ("mmmu", "none__direct", "car__direct"), ("textvqa", "none", "car")):
        if (common.RUNS / ds / "pred" / m / c / "summary.json").exists() and (common.RUNS / ds / "pred" / m / b / "summary.json").exists():
            out["single"][f"{m}|{ds}|car_std"] = cmp(ds, m, b, c)
# unparsed counts for main runs
out["unparsed"] = {}
for m in ("qwen", "phi", "llava"):
    for ds in base:
        out["unparsed"][f"{m}|{ds}"] = [acc(ds, m, base[ds])["unparsed"], acc(ds, m, run("k1", ds, True))["unparsed"]]
json.dump(out, open(REPO / "analysis" / "numbers.json", "w"), indent=1)
print({k: len(v) for k, v in out.items()})
