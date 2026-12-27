"""Prompt templates of the unified protocol.

For a given benchmark, every condition uses the same template, the same caption and the same
images. Conditions differ only in the knowledge block, which is empty for the retrieval-free
baseline. Knowledge-specific instructions are part of the block, so the baseline never sees them.

`minimal` is a short template without caption (question and options only, answer only). It is
kept only to quantify the effect of the template itself.
"""
L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
STAGE_LABEL = {"P": "Observation", "A": "Dynamics", "I": "Inference"}
NOTE = ("(Retrieved automatically. Some facts may be irrelevant. Use a fact only if it is consistent "
        "with the image and helps answer the question.)")


SEL_NOTE = ("(Retrieved automatically from a commonsense knowledge base. It may be irrelevant to this "
            "question. Decide your answer from the image and the question first. Use a fact only if it "
            "clearly applies here. Otherwise ignore this section.)")


def flags(style):
    """Style options joined with '+': direct (MMMU answer only), hint (ScienceQA context), sel."""
    return set((style or "default").split("+"))


def knowledge_block(streams, style="default"):
    """Merge the streams (image, question, caption order), drop duplicates, format the block."""
    if not streams:
        return ""
    sel = "sel" in flags(style)
    merged, order = {}, []
    for s in "IQC":
        for block, text, *_ in streams.get(s, []):
            if block not in merged:
                merged[block] = []
                order.append(block)
            if text not in merged[block]:
                merged[block].append(text)
    if not order:
        return ""
    head = ("Optional Background Knowledge\n" + SEL_NOTE if sel else "Retrieved Commonsense Knowledge\n" + NOTE) + "\n\n"
    if all(b in STAGE_LABEL for b in order):
        lines = [] if sel else ["Observation facts describe visible objects, attributes, or states.",
                                "Dynamics facts describe actions, interactions, or causal relationships.",
                                "Inference facts describe likely conclusions or implications.", ""]
        for b in "PAI":
            if b in merged:
                lines.append(STAGE_LABEL[b] + ":")
                lines += ["- " + t for t in merged[b]]
                lines.append("")
        return head + "\n".join(lines).strip()
    seen = dict.fromkeys(t for b in order for t in merged[b])
    return head + "\n".join("- " + t for t in seen)


def _options(choices):
    return "\n".join(f"{L[i]}. {c}" for i, c in enumerate(choices))


def render(dataset, row, caption, block, n_images=1, style="default"):
    """Prompt of a question. With the option `sel` the knowledge block goes right before the instructions."""
    if "sel" in flags(style) and block:
        parts = _parts(dataset, row, caption, "", n_images, style)
        parts.insert(len(parts) - 1, block)
        return "\n\n".join(parts)
    return "\n\n".join(_parts(dataset, row, caption, block, n_images, style))


def _parts(dataset, row, caption, block, n_images=1, style="default"):
    dataset, style, opt = dataset.split("_")[0], style, flags(style)
    q, ch = row["question"], row.get("choices") or []
    parts = []
    if dataset == "scienceqa":
        parts.append("You are given an image, a science question, and answer choices.")
        parts.append(f"Image Caption (may be incomplete or noisy):\n{caption}")
        hint = row.get("hint") if "hint" in opt else ""
        if hint:                                  # the context field of ScienceQA, same for every condition
            parts.append(f"Context:\n{hint}")
        if block:
            parts.append(block)
        parts.append(f"Question:\n{q}")
        parts.append(f"Answer Choices:\n{_options(ch)}")
        parts.append("Instructions:\n- Use the image as the primary source of evidence.\n"
                     + ("- Use the context as background for the question.\n" if hint else "") +
                     "- Compare all answer choices before selecting the best answer.\n"
                     "- Select exactly one option.\n\nRespond with ONLY:\nAnswer: X")
    elif dataset == "aokvqa":
        parts.append("You are an expert visual question answering assistant specialized in knowledge-based "
                     "reasoning. Answering correctly requires combining careful observation of the image with "
                     "commonsense and world knowledge (facts about objects, people, places, and how things "
                     "work). Exactly one of the listed options is correct.")
        parts.append(f"Question: {q}\nImage caption (auto-generated, may be incomplete or noisy): {caption}\n\n"
                     f"Options (choose exactly one):\n{_options(ch)}")
        if block:
            parts.append(block)
        parts.append("How to answer:\n- Look at the image first; it is your primary source of evidence.\n"
                     "- Decide what outside knowledge the question needs.\n"
                     "- Compare all options and eliminate the implausible ones.\n"
                     "- Reason briefly (at most 3 short sentences), then commit to one option.\n"
                     "Put your final choice on its own last line, in EXACTLY this format and nowhere else: "
                     "\"Answer: X\" where X is the option letter (A, B, C or D).")
    elif dataset == "mmmu":
        if n_images > 1:
            img = (f"You are given {n_images} images, labeled in the order they appear. Examine every image "
                   "carefully and cross-reference them when the question refers to a specific figure or image "
                   "number.")
        else:
            img = "You are given one image. Examine it carefully. It is your primary and most reliable source of evidence."
        parts.append("You are an expert AI assistant taking a rigorous college-level multimodal examination "
                     "spanning science, medicine, engineering, humanities, and more. " + img)
        parts.append(f"Question:\n{q}")
        if ch:
            parts.append(f"Answer Choices:\n{_options(ch)}")
        parts.append(f"Image Description:\n{caption}")
        if block:
            parts.append(block)
        if "direct" in opt:
            parts.append("Respond with ONLY:\nAnswer: X\n(X is a single letter corresponding to one of the provided choices)"
                         if ch else
                         "Respond with ONLY:\nAnswer: <your answer>\n(Be concise: a word, number, or short phrase only)")
        elif ch:
            parts.append("Solve step by step:\n"
                         "1. Describe what you observe in the image(s) that is relevant to this question.\n"
                         "2. Identify the core concept, formula, or principle the question is testing.\n"
                         "3. Apply your observations to evaluate each answer choice; eliminate wrong options with a reason.\n"
                         "4. Confirm the single best answer.\n\n"
                         "End your response with exactly: Answer: X\n"
                         "(X is a single letter corresponding to one of the provided choices)")
        else:
            parts.append("Solve step by step:\n"
                         "1. Describe what you observe in the image(s) that is relevant to this question.\n"
                         "2. Identify the core concept, formula, or principle the question is testing.\n"
                         "3. Derive the answer directly from the image and your knowledge.\n\n"
                         "End your response with exactly: Answer: <your answer>\n"
                         "(Be concise: a word, number, or short phrase only)")
    elif dataset == "textvqa":
        parts.append("You are an advanced Vision-Language Model assistant designed to answer open-ended questions "
                     "based on a given image. Provide a short answer such as a number, date, word or a short phrase.\n"
                     "- The image is the most reliable source of information and must be prioritized over all other inputs.\n"
                     "- The caption may provide additional context but can be incomplete or noisy.")
        info = f"Question: {q}\nCaption: {caption or 'N/A'}"
        if row.get("ocr_tokens"):
            info += "\nReference OCR tokens: " + ", ".join(row["ocr_tokens"])
        parts.append(info)
        if block:
            parts.append(block)
        parts.append("Reply with EXACTLY 'Answer: <your answer>' where <your answer> is a short text "
                     "(a word, number, or short phrase).")
    else:
        raise ValueError(dataset)
    return parts


def render_minimal(dataset, row, style="default"):
    """Minimal template: no caption, no reasoning, answer only."""
    dataset = dataset.split("_")[0]
    q, ch = row["question"], row.get("choices") or []
    if "hint" in flags(style) and row.get("hint"):
        q = "Context: " + row["hint"] + "\n" + q
    opts = "\n".join(f'{L[i]}. "{c}"' for i, c in enumerate(ch))
    if dataset == "textvqa":
        info = f"Question: {q}"
        if row.get("ocr_tokens"):
            info += "\nReference OCR tokens: " + ", ".join(row["ocr_tokens"])
        return ("You are an advanced Vision-Language Model assistant.\nAnswer the question based solely on the "
                "provided image.\n\n" + info + "\n\nReply with EXACTLY 'Answer: <your answer>' where <your answer> "
                "is a short text (a word, number, or short phrase).")
    head = ("You are an advanced Vision-Language Model assistant.\nAnswer the question based solely on the "
            "provided image." + ("\nSelect the single best option from the answer choices." if dataset == "scienceqa" else ""))
    if dataset == "aokvqa":
        head = ("You are an advanced Vision-Language Model assistant.\nAnswer the multiple-choice question based "
                "solely on the provided image and your own knowledge. Select the single best option.")
    info = f"Question: {q}" + (f"\n\nOptions:\n{opts}" if ch else "")
    if ch:
        tail = "Reply with EXACTLY 'Answer: X' where X is the option letter (e.g. A, B, C, or D)."
    else:
        tail = "Reply with EXACTLY 'Answer: <your answer>' where <your answer> is a short text (a word, number, or short phrase)."
    if dataset == "mmmu":
        tail += "\nIf there is not enough information, reply with 'Answer: unanswerable'."
    return "\n\n".join([head, info, tail])


_RANK = {"P": 0, "A": 1, "I": 2}
_STAGE = {"P": "Stage1_Perceptual", "A": "Stage2_Dynamics", "I": "Stage3_Inference"}
