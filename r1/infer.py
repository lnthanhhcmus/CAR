"""Step 4. Run a frozen VLM on one condition, with batching, checkpoints and resume.

Output: runs/<dataset>/pred/<model>/<run name>/part-*.json and summary.json.
Decoding is greedy by default (deterministic). --temperature T --seed S gives a sampled run.
All conditions of a model see the same images: every image for Qwen2-VL, the first one for
LLaVA-1.6 and Phi-3.5-Vision. The `minimal` condition uses the first image, as in the first
submission.
"""
import time

from .common import RUNS, load_rows, read_json, save_json
from . import prompts, retrieve, score

MODELS = {"qwen": "Qwen/Qwen2-VL-7B-Instruct", "llava": "llava-hf/llava-v1.6-mistral-7b-hf",
          "phi": "microsoft/Phi-3.5-vision-instruct"}
MAX_NEW = {"scienceqa": 256, "aokvqa": 256, "mmmu": 256, "textvqa": 256}


def run_name(condition, style="default", temperature=0.0, seed=0, max_new=None):
    name = condition
    if style != "default":
        name += "__" + style
    if max_new:
        name += f"__n{max_new}"
    if temperature > 0:
        name += f"__t{temperature:g}s{seed}"
    return name


def backend(model, quantize=False):
    import torch
    from transformers import AutoProcessor
    opts = {}
    if model == "phi":
        from transformers import AutoModelForCausalLM as M
        opts.update(trust_remote_code=True, _attn_implementation="eager")
    elif model == "llava":
        from transformers import LlavaNextForConditionalGeneration as M
    else:
        from transformers import Qwen2VLForConditionalGeneration as M
    proc = AutoProcessor.from_pretrained(MODELS[model], trust_remote_code=model == "phi")
    dtype = torch.bfloat16 if model == "phi" else torch.float16
    if quantize:
        from transformers import BitsAndBytesConfig
        opts["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                                         bnb_4bit_quant_type="nf4")
    vlm = M.from_pretrained(MODELS[model], torch_dtype=dtype, device_map="auto", **opts).eval()
    if hasattr(proc, "tokenizer"):
        proc.tokenizer.padding_side = "left"
    phi = {"cache": True, "check": True}
    if model == "phi":                        # the remote code of Phi-3.5 predates the current cache API
        try:
            from transformers import DynamicCache
            if not hasattr(DynamicCache, "seen_tokens"):
                DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
            if not hasattr(DynamicCache, "get_max_length"):
                DynamicCache.get_max_length = lambda self: None
            if not hasattr(DynamicCache, "get_usable_length"):
                DynamicCache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length()
        except Exception as err:
            print("PHI_CACHE_SHIM_FAILED", err, flush=True)
        # the turn ends with <|end|>; without it as a stop token the model writes on to the token limit
        phi["eos"] = sorted({t for t in (proc.tokenizer.eos_token_id, proc.tokenizer.convert_tokens_to_ids("<|end|>"))
                             if isinstance(t, int) and t >= 0})
        print("PHI_EOS", phi["eos"], flush=True)

    @torch.inference_mode()
    def generate(texts, image_lists, max_new, temperature):
        gen = dict(max_new_tokens=max_new, do_sample=temperature > 0)
        if temperature > 0:
            gen["temperature"] = temperature
        if model == "phi":
            outs = []
            for text, ims in zip(texts, image_lists):
                msg = [{"role": "user", "content": "<|image_1|>\n" + text}]
                p = proc.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                inp = proc(p, [ims[0].convert("RGB")], return_tensors="pt").to(vlm.device)
                if phi["check"]:              # once: cached decoding must equal uncached decoding
                    phi["check"] = False
                    short = dict(max_new_tokens=min(max_new, 24), do_sample=False, eos_token_id=phi["eos"])
                    try:
                        x = vlm.generate(**inp, **short, use_cache=True)
                    except Exception as err:
                        x = None
                        print("PHI_CACHE_ERROR", type(err).__name__, str(err)[:200], flush=True)
                    y = vlm.generate(**inp, **short, use_cache=False)
                    phi["cache"] = x is not None and x.shape == y.shape and bool((x == y).all())
                    print("PHI_CACHE_CHECK", "cache_ok" if phi["cache"] else "use_cache=False", flush=True)
                o = vlm.generate(**inp, **gen, use_cache=phi["cache"], eos_token_id=phi["eos"])
                outs.append(proc.batch_decode(o[:, inp["input_ids"].shape[-1]:], skip_special_tokens=True)[0].strip())
            return outs
        ps, flat = [], []
        for text, ims in zip(texts, image_lists):
            content = [{"type": "image"} for _ in ims] + [{"type": "text", "text": text}]
            ps.append(proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                               add_generation_prompt=True))
            flat += [im.convert("RGB") for im in ims]
        inp = proc(text=ps, images=flat, return_tensors="pt", padding=True).to(vlm.device)
        o = vlm.generate(**inp, **gen)
        return [t.strip() for t in proc.batch_decode(o[:, inp["input_ids"].shape[-1]:], skip_special_tokens=True)]

    return generate


def shrink(im, max_side):
    if max_side and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side))
    return im


def build_inputs(dataset, rows, condition, model, style="default", max_side=1280):
    """Prompt text and images for every question of a condition."""
    caps = read_json(RUNS / dataset / "captions.json")
    facts = None if condition in ("none", "minimal") else retrieve.load(dataset, condition)
    multi = model == "qwen" and condition != "minimal"
    for row in rows:
        ims = row["images"] if multi else row["images"][:1]
        ims = [shrink(im, max_side) for im in ims]
        if condition == "minimal":
            text = prompts.render_minimal(dataset, row, style)
        else:
            block = prompts.knowledge_block(facts[row["id"]], style) if facts is not None else ""
            text = prompts.render(dataset, row, caps[row["id"]], block, len(ims), style)
        yield row, text, ims


def run(dataset, condition, model="qwen", style="default", temperature=0.0, seed=0, limit=None,
        batch=4, chunk=64, quantize=False, generate=None, max_new=None, max_side=1280):
    name = run_name(condition, style, temperature, seed, max_new)
    out = RUNS / dataset / "pred" / (model + ("-4bit" if quantize else "")) / name
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(dataset, limit)
    items = list(build_inputs(dataset, rows, condition, model, style, max_side))
    n_new = max_new or MAX_NEW[dataset.split("_")[0]]
    if generate is None:
        generate = backend(model, quantize)
    if temperature > 0:
        import torch
        torch.manual_seed(seed)
    t0, done_now = time.time(), 0
    for c in range(0, len(items), chunk):
        path = out / f"part-{c // chunk:05d}.json"
        part = read_json(path) if path.exists() else []
        todo = items[c:c + chunk]
        if len(part) >= len(todo):
            continue
        for b in range(len(part), len(todo), batch):
            grp = todo[b:b + batch]
            try:
                raws = generate([g[1] for g in grp], [g[2] for g in grp], n_new, temperature)
            except RuntimeError as err:                      # out of memory: retry one by one
                if "out of memory" not in str(err).lower():
                    raise
                import torch
                torch.cuda.empty_cache()
                raws = [generate([g[1]], [g[2]], n_new, temperature)[0] for g in grp]
            for (row, text, ims), raw in zip(grp, raws):
                part.append(score.judge(dataset, row, raw))
            save_json(path, part)
            done_now += len(grp)
        el = time.time() - t0
        print(f"INFER_PROGRESS {dataset} {model} {name} {min(c + chunk, len(items))}/{len(items)} "
              f"{el / max(done_now, 1):.2f}s/q", flush=True)
    summary = score.summarise(dataset, out, len(items))
    summary.update(model=MODELS.get(model, model), condition=condition, style=style, temperature=temperature,
                   seed=seed, max_new_tokens=n_new, quantized=quantize, seconds_per_question=
                   round((time.time() - t0) / max(done_now, 1), 3) if done_now else None)
    save_json(out / "summary.json", summary)
    print("INFER_DONE", summary, flush=True)
    return summary
