"""Paths, IO and dataset loading shared by all steps."""
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("CAR_WORK", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"

DATASETS = {
    "scienceqa": (os.environ.get("CAR_SCIENCEQA", "derek-thomas/ScienceQA"), "test"),
    "aokvqa": (os.environ.get("CAR_AOKVQA", "HuggingFaceM4/A-OKVQA"), "validation"),
    "mmmu": (os.environ.get("CAR_MMMU", "MMMU/MMMU"), "validation"),
    "textvqa": (os.environ.get("CAR_TEXTVQA", "lmms-lab-encoder/textvqa"), "validation"),
    # development splits, used only to choose the prompt and retrieval settings (never reported)
    "scienceqa_dev": (os.environ.get("CAR_SCIENCEQA", "derek-thomas/ScienceQA"), "validation"),
    "aokvqa_dev": (os.environ.get("CAR_AOKVQA", "HuggingFaceM4/A-OKVQA"), "train"),
    "mmmu_dev": (os.environ.get("CAR_MMMU", "MMMU/MMMU"), "dev"),
    "textvqa_dev": ("lmms-lab/textvqa", "train"),
}
DEV_LIMIT = {"aokvqa_dev": 1000, "textvqa_dev": 1000}       # first questions of the training split


def base(dataset):
    """Benchmark family of a dataset name: 'scienceqa_dev' -> 'scienceqa'."""
    return dataset.split("_")[0]
MMMU_SUBJECTS = [
    "Accounting", "Agriculture", "Architecture_and_Engineering", "Art", "Art_Theory",
    "Basic_Medical_Science", "Biology", "Chemistry", "Clinical_Medicine", "Computer_Science",
    "Design", "Diagnostics_and_Laboratory_Medicine", "Economics", "Electronics",
    "Energy_and_Power", "Finance", "Geography", "History", "Literature", "Manage", "Marketing",
    "Materials", "Math", "Mechanical_Engineering", "Music", "Pharmacy", "Physics", "Psychology",
    "Public_Health", "Sociology",
]


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def load_rows(dataset, limit=None):
    """Return the evaluation questions of a benchmark in a fixed order.

    Each row: id, question, choices, answer (index or -1), images (list of PIL),
    kind ('mc' or 'open'), and optional raw_answer, answers, ocr_tokens, group.
    """
    from datasets import load_dataset
    from dataset import get_adapter

    source, split = DATASETS[dataset]
    name, dataset = dataset, base(dataset)
    limit = limit or DEV_LIMIT.get(name)
    stream = dict(streaming=True) if name in DEV_LIMIT else {}
    adapter = get_adapter(dataset)
    rows = []
    subjects = MMMU_SUBJECTS if dataset == "mmmu" else [None]
    for subject in subjects:
        try:
            ds = (load_dataset(source, subject, split=split) if subject
                  else load_dataset(source, split=split, **stream))
        except Exception as err:                      # fall back to the lmms-lab TextVQA mirror
            if dataset != "textvqa" or source == "lmms-lab/textvqa":
                raise
            print("DATASET_FALLBACK", source, "->", "lmms-lab/textvqa", type(err).__name__, flush=True)
            ds = load_dataset("lmms-lab/textvqa", split=split)
        for i, item in enumerate(ds):
            r = adapter(item)
            if r.get("image") is None:
                continue
            images = [im for _, im in r["images"]] if r.get("images") else [r["image"]]
            row = dict(question=r["question"], choices=list(r.get("choices") or []),
                       answer=int(r.get("answer", -1)), images=images, kind="mc")
            if dataset == "scienceqa":
                row["id"] = "scienceqa-%05d" % i
                row["group"] = item.get("subject") or ""
                row["hint"] = (item.get("hint") or "").strip()      # textual context of the question
            elif dataset == "aokvqa":
                row["id"] = str(item.get("question_id", "aokvqa-%05d" % i))
            elif dataset == "mmmu":
                row["id"] = str(item["id"])
                row["group"] = subject
                if r.get("question_type", "multiple-choice") != "multiple-choice":
                    row.update(kind="open", choices=[], answer=-1, raw_answer=str(item["answer"]))
            elif dataset == "textvqa":
                row["id"] = str(item.get("question_id", "textvqa-%05d" % i))
                row.update(kind="vqa", choices=[], answer=-1, answers=list(item["answers"]),
                           ocr_tokens=list(item.get("ocr_tokens") or []))
            rows.append(row)
            if limit and len(rows) >= limit:
                return rows
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids), "duplicate question ids in " + name
    return rows
