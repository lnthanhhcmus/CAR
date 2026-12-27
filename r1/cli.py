"""Command line entry point: python -m r1.cli <step> [options]. See RUNBOOK.md."""
import argparse
import json

from . import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["env", "atomic", "encode", "retrieve", "infer", "show", "compare",
                                     "table", "drift"])
    ap.add_argument("--dataset", "-d")
    ap.add_argument("--condition", "-c", nargs="+", default=["car"])
    ap.add_argument("--model", "-m", default="qwen")
    ap.add_argument("--style", default="default")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-new", type=int)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--rows-per-split", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--a")
    ap.add_argument("--b")
    a = ap.parse_args()

    if a.step == "env":
        import sys, torch, transformers
        print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda,
              "transformers", transformers.__version__)
        print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO_GPU",
              round(torch.cuda.mem_get_info()[1] / 2 ** 30, 1) if torch.cuda.is_available() else 0, "GiB")
        print("work", common.ROOT)
    elif a.step == "atomic":
        from . import atomic
        atomic.build(rows_per_split=a.rows_per_split, tag=a.tag)
    elif a.step == "encode":
        from . import encode
        encode.run(a.dataset, a.limit)
    elif a.step == "retrieve":
        from . import retrieve
        index = meta = None
        for c in a.condition:
            index, meta = retrieve.run(a.dataset, c, index, meta, a.tag)
    elif a.step == "infer":
        from . import infer
        gen = infer.backend(a.model, a.quantize)
        for c in a.condition:
            infer.run(a.dataset, c, a.model, a.style, a.temperature, a.seed, a.limit, a.batch,
                      quantize=a.quantize, generate=gen, max_new=a.max_new, max_side=a.max_side)
    elif a.step == "show":
        from . import infer
        rows = common.load_rows(a.dataset, a.limit or 1)
        for c in a.condition:
            row, text, ims = next(iter(infer.build_inputs(a.dataset, rows, c, a.model, a.style)))
            print(f"===== {a.dataset} / {c} / {a.model} / {len(ims)} image(s) =====\n{text}\n")
    elif a.step == "compare":
        from . import score
        print(json.dumps(score.compare(a.dataset, a.model, a.a, a.b), indent=1))
    elif a.step == "table":
        from . import score
        for r in score.table(a.dataset):
            print("\t".join(str(x) for x in r))
    elif a.step == "drift":
        from . import retrieve
        for c in a.condition:
            print(json.dumps(retrieve.drift_stats(a.dataset, c)))


if __name__ == "__main__":
    main()
