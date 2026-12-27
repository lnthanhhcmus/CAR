# CAR: Cognitive-Aware Retriever for Visual Question Answering

Code, job files, retrieval outputs, and per-question predictions for the paper

> CAR: A cognitive-aware retriever over multimodal commonsense knowledge graphs for visual question answering.
> Huy Le, Hung Nguyen, Ngoc-Thao Nguyen, Nam Le, Trong-Nghia Pham, Thanh Le.
> Vietnam Journal of Science and Technology (under review).

CAR is a training-free retriever that attaches to a frozen Vision-Language Model (VLM). It retrieves
commonsense statements from ATOMIC-2020 through three typed stages (Perception, Affordance, Inference)
and three query streams (image, question, caption), with a similarity-based re-ranker between stages
(Chain Boosting) and an anchored query update (Alpha-Tuning).

The paper evaluates CAR under a matched protocol: the retrieval-free baseline uses the same prompt
template as CAR and differs only by the knowledge block, the settings of the block are selected on
development splits, and every difference is tested on paired predictions. Under this protocol CAR does
not improve accuracy over retrieval-free inference. The repository contains everything needed to check
that result.

## Contents

| Path | Content |
|---|---|
| `r1/` | The pipeline: index construction, encoding, retrieval, prompt templates, inference, scoring, paired tests |
| `scripts/build_atomic_index.py` | Verbalisation templates of the 23 ATOMIC-2020 relations and the CLIP text embedder |
| `dataset/`, `encoders/`, `evaluation/`, `config.py`, `configs/` | Dataset adapters, CLIP and BLIP-2 wrappers, VQA answer normalisation |
| `tools/jobs/*.txt` | The command lines of every batch that was executed |
| `tools/molab.sh`, `tools/run_batch.sh`, `tools/tar_backup.py` | Launcher, batch runner, and backup helper used on the GPU notebook service |
| `tests/test_r1.py` | Unit tests of retrieval, prompts, parsing, and scoring (no GPU needed) |
| `results/` | Accuracy of every released run, per-question predictions, retrieval outputs (see `results/README.md`) |
| `analysis/` | Scripts that compute every number and table of the paper from the predictions |

## Environment

The reported runs used Python 3.13, PyTorch 2.11.0 (CUDA 13.0), Transformers 5.20.1, Datasets 5.1.0, and
Accelerate 1.16.0 on one NVIDIA RTX PRO 6000 (96 GB). Smaller GPUs were not tested.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p test_r1.py
```

All outputs go to the directory named by the environment variable `CAR_WORK` (sub-directories `data`,
`runs`, `logs`).

```bash
export CAR_WORK=/path/to/work
```

## Running the pipeline

```bash
# 1. Build the index: verbalise ATOMIC-2020 (1,162,791 statements) and embed it with CLIP ViT-L/14
python -m r1.cli atomic

# 2. Caption and encode a benchmark (BLIP-2 caption, CLIP image and text vectors)
python -m r1.cli encode -d aokvqa

# 3. Retrieve (here: one statement per stage)
python -m r1.cli retrieve -d aokvqa -c k1

# 4. Inference: matched retrieval-free baseline, then CAR
python -m r1.cli infer -d aokvqa -m qwen -c none --batch 16
python -m r1.cli infer -d aokvqa -m qwen -c k1 --style sel --batch 16

# 5. Paired comparison (exact McNemar test or paired permutation test, bootstrap interval)
python -m r1.cli compare -d aokvqa -m qwen --a none --b k1__sel
python -m r1.cli table

# Print the prompt of a condition without loading a VLM
python -m r1.cli show -d aokvqa -c k1 --style sel
```

Benchmarks (`-d`): `scienceqa`, `aokvqa`, `mmmu`, `textvqa` are the evaluation sets. `scienceqa_dev`,
`aokvqa_dev`, `mmmu_dev`, `textvqa_dev` are the development data used only to select settings.

Backbones (`-m`): `qwen` (Qwen/Qwen2-VL-7B-Instruct), `llava` (llava-hf/llava-v1.6-mistral-7b-hf),
`phi` (microsoft/Phi-3.5-vision-instruct).

## Conditions and run names

A run is stored under `runs/<dataset>/pred/<model>/<run>/` and named
`<condition>[__<style flags>][__n<max new tokens>]`.

| Condition | Meaning |
|---|---|
| `none` | No retrieval, matched template (the baseline of every comparison) |
| `minimal` | No retrieval, short template without caption (used only to measure the effect of the template) |
| `car` | Staged retrieval, three statements per stage (full block, up to 27 statements) |
| `k1`, `k5`, `k7`, `k9` | Staged retrieval with 1, 5, 7, 9 statements per stage |
| `car_P`, `car_PA` | First stage only, first two stages |
| `only_I`, `only_Q`, `only_C` | One query stream of `car` (image, question, caption) |
| `k1_Q`, `k1_QC` | Question stream, or question and caption streams, of `k1` |
| `ord_IAP`, `ord_API` | Alternative stage orders |
| `map_onto`, `map_useA`, `map_rand1..3` | Alternative relation-to-stage mappings (ATOMIC-2020 groups, ObjectUse and CapableOf in Affordance, random partitions) |
| `a0`, `g0`, `a0g0` | Without the anchor (alpha = 0), without re-ranking (gamma = 0), without both |
| `recur` | Staged retrieval with a recursive query update instead of the anchored one |
| `flat` | Single-pass retrieval without relation typing |
| `typed1` | Single-pass retrieval with the stage relation filters |
| `rocchio` | Three untyped rounds with Rocchio feedback |
| `car_legacy` | Earlier implementation of the retriever (isAfter and isBefore fell into Perception through a letter-case mismatch, duplicates removed by rank position), kept for comparison |

| Style flag | Meaning |
|---|---|
| `hint` | ScienceQA: the context field of the dataset is part of the prompt (all conditions) |
| `direct` | MMMU: the model is asked for the answer directly |
| `sel` | The knowledge block is presented as optional background, placed before the answer instructions |
| `n1024` | 1,024 new tokens instead of 256 (step-by-step MMMU template) |

The configuration called CAR in Table 2 of the paper is `k1` with `sel`.

| Benchmark | Baseline run | CAR run |
|---|---|---|
| ScienceQA | `none__hint` | `k1__hint+sel` |
| A-OKVQA | `none` | `k1__sel` |
| MMMU | `none__direct` | `k1__direct+sel` |
| TextVQA | `none` | `k1__sel` |

## Reproducing the numbers of the paper

Every number in the paper, the supplement, and the response letter is computed from the released
predictions.

```bash
mkdir -p work && for f in results/*.tar.gz; do tar xzf "$f" -C work; done
CAR_WORK=work python analysis/collect.py    # writes analysis/numbers.json
CAR_WORK=work python analysis/gen_tex.py    # writes the tables and prompt listings to analysis/tables/
```

| Paper | Runs |
|---|---|
| Table 2, Supplementary Table S6 | baseline and CAR runs of the table above, three backbones |
| Table 3, Supplementary Tables S7 and S8 | `car`, `k1` with and without `sel` |
| Table 4, Supplementary Table S11 | `none`, `flat`, `typed1`, `rocchio`, `recur`, `car` (ScienceQA without `hint`, MMMU with `direct`) |
| Supplementary Table S5 | all runs on the `*_dev` data |
| Supplementary Table S9 | `minimal`, `none__n1024`, `none__direct`, ScienceQA `none` and `none__hint` |
| Supplementary Table S10 | MMMU runs with `n1024` |
| Supplementary Table S12 | component ablations around `car` |
| Supplementary Table S13 | retrieval logs of `car`, `k1`, `recur`, `rocchio`, `a0` |

## Notes

- Decoding is greedy, so a run is deterministic for a fixed batch composition. With half precision,
  changing the batch size changes about 1% of the predictions.
- An answer that cannot be parsed counts as wrong in every condition. `results/accuracy.tsv` lists the
  number of such answers per run.
- The original download link of ATOMIC-2020 returned 404 in December 2026. `r1/atomic.py` falls back to
  the Google Drive file referenced by the official repository (github.com/allenai/comet-atomic-2020).
- The search is an exact inner-product search on the GPU, which gives the same ranking as a flat FAISS
  index. FAISS is not required.
- The remote code of Phi-3.5-Vision is not compatible with the cache classes of Transformers 5.
  `r1/infer.py` detects this and runs the model without the generation cache.
- Some job files contain runs that are not reported: runs with temperature 0.3, which are effectively
  greedy with the default generation settings of Qwen2-VL, and a pilot of the step-by-step MMMU template.

## License

The code is released under the MIT License (see `LICENSE`). ATOMIC-2020 and the benchmarks keep their own
licenses.
