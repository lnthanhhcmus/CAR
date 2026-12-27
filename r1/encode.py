"""Step 2. Encode every question once: CLIP image and question vectors, BLIP-2 caption, CLIP
caption vector. Retrieval variants and prompts are then built without touching the encoders.

Output: runs/<dataset>/enc.npz (ids, I, Q, C) and runs/<dataset>/captions.json.
The first image of a question is used for the image vector and the caption, as in the paper.
"""
import numpy as np

from .common import RUNS, load_rows, read_json, save_json


def run(dataset, limit=None, every=100):
    import torch
    from encoders import EncoderManager

    out = RUNS / dataset
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(dataset, limit)
    part = out / "enc_partial.json"
    done = read_json(part) if part.exists() else {}
    enc = EncoderManager(device="cuda" if torch.cuda.is_available() else "cpu",
                         use_fp16=torch.cuda.is_available())
    for k, row in enumerate(rows):
        if row["id"] in done:
            continue
        image = row["images"][0].convert("RGB")
        caption = enc.generate_caption(image)
        done[row["id"]] = dict(
            caption=caption,
            I=enc.encode_image(image)[0].astype(np.float32).tolist(),
            Q=enc.encode_text(row["question"])[0].astype(np.float32).tolist(),
            C=enc.encode_text(caption or row["question"])[0].astype(np.float32).tolist(),
        )
        if (k + 1) % every == 0:
            save_json(part, done)
            print(f"ENCODE_PROGRESS {dataset} {k + 1}/{len(rows)}", flush=True)
    ids = [r["id"] for r in rows]
    np.savez(out / "enc.npz", ids=np.array(ids),
             I=np.array([done[i]["I"] for i in ids], dtype=np.float32),
             Q=np.array([done[i]["Q"] for i in ids], dtype=np.float32),
             C=np.array([done[i]["C"] for i in ids], dtype=np.float32))
    save_json(out / "captions.json", {i: done[i]["caption"] for i in ids})
    empty = sum(1 for i in ids if not done[i]["caption"].strip())
    save_json(out / "enc_info.json", dict(dataset=dataset, n=len(ids), empty_captions=empty))
    if part.exists():
        part.unlink()
    print("ENCODE_READY", dataset, len(ids), "empty captions:", empty, flush=True)
