"""Step 1. Verbalise ATOMIC-2020 and embed every statement with the CLIP text encoder.

Output (under data/): atomic_meta.csv (text, relation) and atomic_emb.f32 (N x 768, float32,
unit norm). The verbalisation and the embedder are those of scripts/build_atomic_index.py.
The embeddings are searched exactly (inner product), like faiss.IndexFlatIP.
"""
import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .common import DATA, save_json

# The original S3 link returned 404 in December 2026. The official repository
# (github.com/allenai/comet-atomic-2020) points to a public Google Drive file.
URLS = [
    "https://ai2-atomic.s3-us-west-2.amazonaws.com/data/atomic2020_data-feb2021.zip",
    "https://drive.usercontent.google.com/download?id=1uuY0Y_s8dhxdsoOe8OHRgsqf-9qJIai7&export=download&confirm=t",
]


def fetch(data_dir):
    names = ("train.tsv", "dev.tsv", "test.tsv")
    if all((data_dir / n).is_file() for n in names):
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    last = None
    for url in URLS:
        try:
            print("ATOMIC_DOWNLOAD", url, flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=900).read()
            if raw[:2] != b"PK":
                raise ValueError("not a zip archive (%d bytes, starts with %r)" % (len(raw), raw[:60]))
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for name in z.namelist():
                    base = os.path.basename(name)
                    if base in names:
                        (data_dir / base).write_bytes(z.read(name))
            if all((data_dir / n).is_file() for n in names):
                print("ATOMIC_FILES", {n: (data_dir / n).stat().st_size for n in names}, flush=True)
                return
            raise ValueError("archive does not contain train/dev/test.tsv: %s" % z.namelist()[:10])
        except Exception as err:
            last = err
            print("ATOMIC_DOWNLOAD_FAILED", url, type(err).__name__, err, flush=True)
    raise RuntimeError("could not download ATOMIC-2020: %s" % last)


def build(batch_size=512, rows_per_split=None, tag=""):
    import sys
    import types
    import torch
    try:
        import faiss  # noqa: F401
    except ImportError:                       # only imported by scripts/build_atomic_index.py, never used here
        sys.modules["faiss"] = types.ModuleType("faiss")
    from scripts.build_atomic_index import CLIPTextEmbedder, load_triplets, verbalize

    data_dir = DATA / "atomic2020_data-feb2021"
    fetch(data_dir)
    meta_path, emb_path = DATA / f"atomic_meta{tag}.csv", DATA / f"atomic_emb{tag}.f32"
    df = verbalize(load_triplets(str(data_dir), rows_per_split)).reset_index(drop=True)
    df[["text", "relation"]].to_csv(meta_path, index_label="id")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = CLIPTextEmbedder("openai/clip-vit-large-patch14", device)
    texts = df["text"].tolist()
    n, d = len(texts), embedder.model.config.projection_dim
    out = np.lib.format.open_memmap(str(emb_path) + ".tmp.npy", mode="w+", dtype=np.float32, shape=(n, d))
    for i in range(0, n, batch_size):
        out[i:i + batch_size] = embedder.embed(texts[i:i + batch_size]).astype(np.float32)
        if (i // batch_size) % 100 == 0:
            print(f"ATOMIC_PROGRESS {i}/{n}", flush=True)
    out.flush()
    del out
    os.replace(str(emb_path) + ".tmp.npy", emb_path)
    counts = df["relation"].value_counts().to_dict()
    save_json(DATA / f"atomic_info{tag}.json", dict(n=n, dim=d, relations=counts, device=device))
    print("ATOMIC_READY", n, d, flush=True)


def load(tag=""):
    meta = pd.read_csv(DATA / f"atomic_meta{tag}.csv", keep_default_na=False)
    emb = np.load(DATA / f"atomic_emb{tag}.f32", mmap_mode="r")
    assert emb.shape[0] == len(meta), "embedding / metadata mismatch"
    return meta, emb
