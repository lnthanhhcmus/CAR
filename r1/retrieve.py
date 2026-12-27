"""Step 3. Retrieval variants. Everything shares the statement embeddings, the candidate budget,
the threshold and the number of retained statements, so that conditions differ only in how the
statements are selected.

Output: runs/<dataset>/retr/<condition>.json, one entry per question:
  {"id": ..., "streams": {"I": [[block, text, score, chained], ...], "Q": ..., "C": ...},
   "log": {"I": [{"round", "rho", "angle"}], ...}}
"""
import numpy as np

from .common import RUNS, read_json, save_json

PAPER_MAP = {
    "ObjectUse": "P", "AtLocation": "P", "MadeUpOf": "P", "HasProperty": "P", "CapableOf": "P",
    "isFilledBy": "P",
    "Causes": "A", "HinderedBy": "A", "isAfter": "A", "isBefore": "A", "HasSubEvent": "A",
    "xNeed": "A", "xAttr": "A", "xEffect": "A", "xReason": "A",
    "Desires": "I", "NotDesires": "I", "xIntent": "I", "xWant": "I", "xReact": "I",
    "oEffect": "I", "oReact": "I", "oWant": "I",
}


def legacy_map():
    """Earlier implementation: 'isAfter' / 'isBefore' were spelled 'IsAfter' / 'IsBefore' in the
    stage map, so both relations fell back to the first stage. Kept as the `car_legacy` condition."""
    m = dict(PAPER_MAP)
    m["isAfter"] = m["isBefore"] = "P"
    return m


def ontological_map():
    """Original ATOMIC-2020 groups: physical-entity, event-centred, social-interaction."""
    pe = ["ObjectUse", "AtLocation", "MadeUpOf", "HasProperty", "CapableOf", "Desires", "NotDesires"]
    ec = ["isAfter", "HasSubEvent", "isBefore", "HinderedBy", "Causes", "xReason", "isFilledBy"]
    m = {r: "I" for r in PAPER_MAP}
    m.update({r: "P" for r in pe})
    m.update({r: "A" for r in ec})
    return m


def use_in_affordance_map():
    m = dict(PAPER_MAP)
    m["ObjectUse"] = m["CapableOf"] = "A"
    return m


def random_map(seed):
    """Random partition with the group sizes of the paper mapping (6 / 9 / 8)."""
    rng = np.random.default_rng(seed)
    rels = sorted(PAPER_MAP)
    rng.shuffle(rels)
    m, i = {}, 0
    for s in "PAI":
        size = sum(1 for v in PAPER_MAP.values() if v == s)
        m.update({r: s for r in rels[i:i + size]})
        i += size
    return m


# name -> options. Defaults: mode car, anchored update, order PAI, paper map, three stages.
CONDITIONS = {
    "car": {},
    "car_legacy": dict(legacy=True),
    "flat": dict(mode="single_flat"),
    "typed1": dict(mode="single_typed"),
    "rocchio": dict(mode="rocchio"),
    "recur": dict(update="recursive"),
    "car_P": dict(n_stages=1),
    "car_PA": dict(n_stages=2),
    "ord_IAP": dict(order="IAP"),
    "ord_API": dict(order="API"),
    "ord_AIP": dict(order="AIP"),
    "ord_PIA": dict(order="PIA"),
    "ord_IPA": dict(order="IPA"),
    "map_onto": dict(stage_map="onto"),
    "map_useA": dict(stage_map="useA"),
    "map_rand1": dict(stage_map="rand1"),
    "map_rand2": dict(stage_map="rand2"),
    "map_rand3": dict(stage_map="rand3"),
    "a0": dict(alpha=0.0),
    "g0": dict(gamma=0.0),
    "a0g0": dict(alpha=0.0, gamma=0.0),
    "k1": dict(k_final=1), "k5": dict(k_final=5), "k7": dict(k_final=7), "k9": dict(k_final=9),
}
# Stream ablations reuse the retrieval of "car" and only change which streams enter the prompt.
STREAM_VIEWS = {"only_I": ("car", "I"), "only_Q": ("car", "Q"), "only_C": ("car", "C"),
                "no_I": ("car", "QC"), "no_Q": ("car", "IC"), "no_C": ("car", "IQ"),
                # fewer statements: one per stage, from one or two query streams
                "k1_Q": ("k1", "Q"), "k1_C": ("k1", "C"), "k1_I": ("k1", "I"), "k1_QC": ("k1", "QC")}


def stage_map(name):
    if name in (None, "paper"):
        return PAPER_MAP
    if name == "legacy":
        return legacy_map()
    if name == "onto":
        return ontological_map()
    if name == "useA":
        return use_in_affordance_map()
    if name.startswith("rand"):
        return random_map(int(name[4:]))
    raise ValueError(name)


class NumpyIndex:
    """Exact inner-product search on CPU (tests and small indexes)."""

    def __init__(self, emb):
        self.emb = np.asarray(emb, dtype=np.float32)

    def search(self, q, k):
        s = self.emb @ q
        k = min(k, len(s))
        ids = np.argpartition(-s, k - 1)[:k]
        ids = ids[np.argsort(-s[ids], kind="stable")]
        return ids, s[ids]

    def vecs(self, ids):
        return self.emb[ids]


class TorchIndex:
    """Exact inner-product search on GPU, float32. Same ranking as faiss.IndexFlatIP."""

    def __init__(self, emb, device="cuda", chunk=200000):
        import torch
        self.torch = torch
        parts = [torch.from_numpy(np.ascontiguousarray(emb[i:i + chunk])).to(device)
                 for i in range(0, emb.shape[0], chunk)]
        self.emb = torch.cat(parts)

    def search(self, q, k):
        t = self.torch
        s = self.emb @ t.from_numpy(np.asarray(q, dtype=np.float32)).to(self.emb.device)
        val, idx = t.topk(s, min(k, s.numel()))
        return idx.cpu().numpy(), val.cpu().numpy()

    def vecs(self, ids):
        return self.emb[self.torch.from_numpy(np.asarray(ids)).to(self.emb.device)].cpu().numpy()


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0))))


class Retriever:
    def __init__(self, index, relations, texts, k_retrieve=500, k_final=3, tau=0.05, gamma=0.5,
                 alpha=0.6, mode="car", update="anchored", order="PAI", stage_map="paper",
                 n_stages=3, legacy=False):
        self.index, self.texts = index, texts
        smap = globals()["stage_map"]("legacy" if legacy and stage_map == "paper" else stage_map)
        rel = np.asarray(relations)
        self.stage_of = np.array([smap.get(r, "P" if legacy else "?") for r in rel], dtype=object)
        self.k_retrieve, self.k_final, self.tau = k_retrieve, k_final, tau
        self.gamma, self.alpha, self.mode, self.update = gamma, alpha, mode, update
        self.order, self.n_stages, self.legacy = tuple(order), n_stages, legacy

    def _row(self, i, score, chained, block):
        return [block, self.texts[int(i)], round(float(score), 5), round(float(chained), 5)]

    def retrieve(self, q0):
        q0 = _unit(np.asarray(q0, dtype=np.float32).reshape(-1))
        total = self.k_final * len(self.order)
        if self.mode == "single_flat":
            ids, sc = self.index.search(q0, self.k_retrieve)
            keep = sc >= self.tau
            return [self._row(i, s, s, "flat") for i, s in zip(ids[keep][:total], sc[keep][:total])], []
        if self.mode == "single_typed":
            ids, sc = self.index.search(q0, self.k_retrieve)
            rows = []
            for st in self.order:
                m = (self.stage_of[ids] == st) & (sc >= self.tau)
                rows += [self._row(i, s, s, st) for i, s in zip(ids[m][:self.k_final], sc[m][:self.k_final])]
            return rows, []
        if self.mode == "rocchio":
            return self._staged(q0, typed=False, boost=False, update="recursive")
        return self._staged(q0, typed=True, boost=True, update=self.update)

    def _staged(self, q0, typed, boost, update):
        rows, log = [], []
        q, prev, used_ids, used_pos = q0.copy(), None, set(), set()
        for rnd, st in enumerate(self.order[:self.n_stages]):
            ids, sc = self.index.search(q, self.k_retrieve)
            pos = np.arange(len(ids))
            m = np.ones(len(ids), dtype=bool)
            if typed:
                m &= (self.stage_of[ids] == st)
            if self.legacy:
                m &= ~np.isin(pos, list(used_pos))   # earlier implementation: exclusion by rank position
            else:
                m &= ~np.isin(ids, list(used_ids))   # paper: a statement is never selected twice
            ids_c, sc_c, pos_c = ids[m], sc[m], pos[m]
            if len(ids_c) == 0:
                prev = None
                if not self.legacy:
                    q = q0.copy()
                continue
            embs = self.index.vecs(ids_c).astype(np.float32)
            embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
            chained = sc_c.astype(np.float64).copy()
            if boost and prev is not None and len(prev):
                coh = np.clip((embs @ prev.T).max(axis=1), 0.0, None)
                chained = sc_c * (1.0 + self.gamma * coh)
            ok = np.where(chained >= self.tau)[0]
            sel = ok[np.argsort(-chained[ok], kind="stable")[:self.k_final]]
            if len(sel) == 0:
                prev, q = None, q0.copy()
                continue
            block = st if typed else "round%d" % (rnd + 1)
            rows += [self._row(ids_c[j], sc_c[j], chained[j], block) for j in sel]
            used_ids.update(int(ids_c[j]) for j in sel)
            used_pos.update(int(pos_c[j]) for j in sel)
            prev = embs[sel]
            if rnd == min(self.n_stages, len(self.order)) - 1:
                break                                # no query is needed after the last stage
            ctx = _unit(prev.mean(axis=0))
            anchor = q0 if update == "anchored" else q
            q = _unit(self.alpha * anchor + (1.0 - self.alpha) * ctx)
            log.append(dict(round=rnd, rho=round(float(np.dot(ctx, q0)), 5), angle=round(_angle(q, q0), 3)))
        return rows, log


def run(dataset, condition, index=None, meta=None, tag=""):
    opts = dict(CONDITIONS[condition])
    if index is None:
        import torch
        from . import atomic
        meta, emb = atomic.load(tag)
        index = TorchIndex(emb) if torch.cuda.is_available() else NumpyIndex(emb)
    enc = np.load(RUNS / dataset / "enc.npz")
    r = Retriever(index, meta["relation"].to_numpy(), meta["text"].tolist(), **opts)
    out = []
    for k, qid in enumerate(enc["ids"]):
        streams, logs = {}, {}
        for s in "IQC":
            streams[s], logs[s] = r.retrieve(enc[s][k])
        out.append(dict(id=str(qid), streams=streams, log=logs))
        if (k + 1) % 500 == 0:
            print(f"RETRIEVE_PROGRESS {dataset} {condition} {k + 1}/{len(enc['ids'])}", flush=True)
    save_json(RUNS / dataset / "retr" / f"{condition}.json", out)
    unknown = int((r.stage_of == "?").sum())
    n_facts = float(np.mean([sum(len(v) for v in o["streams"].values()) for o in out]))
    save_json(RUNS / dataset / "retr" / f"{condition}.info.json",
              dict(condition=condition, options=opts, n=len(out), mean_statements=n_facts,
                   statements_without_stage=unknown))
    print("RETRIEVE_READY", dataset, condition, "mean statements per question: %.2f" % n_facts, flush=True)
    return index, meta


def load(dataset, condition):
    """Return {id: {"streams": ...}} for a condition, resolving stream ablations."""
    base, keep = STREAM_VIEWS.get(condition, (condition, "IQC"))
    data = read_json(RUNS / dataset / "retr" / f"{base}.json")
    return {o["id"]: {s: o["streams"][s] for s in "IQC" if s in keep} for o in data}


def drift_stats(dataset, condition):
    data = read_json(RUNS / dataset / "retr" / f"{condition}.json")
    last, rho = [], []
    for o in data:
        for s in "IQC":
            if o["log"][s]:
                last.append(o["log"][s][-1]["angle"])
                rho += [e["rho"] for e in o["log"][s]]
    if not last:
        return {}
    last, rho = np.array(last), np.array(rho)
    return dict(condition=condition, n=len(last), mean=float(last.mean()), p95=float(np.percentile(last, 95)),
                max=float(last.max()), share_rho_nonneg=float((rho >= 0).mean()))
