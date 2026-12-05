# LLM Fine-Tuning for Medical Information Extraction

[![ci](https://github.com/delowarcse/llm-finetuning-medical-extraction/actions/workflows/ci.yml/badge.svg)](https://github.com/delowarcse/llm-finetuning-medical-extraction/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

LoRA fine-tuning of an open 0.5B-parameter instruction model (Qwen2.5-0.5B-Instruct) to read a
PubMed abstract and return every **chemical**, every **disease**, and which chemicals **induce**
which diseases, as JSON. The fine-tuned model is compared with the same model prompted zero-shot
and few-shot, on the public **BC5CDR** benchmark, with significance tests.

The question the project answers: *for a narrow, well-defined extraction task, how much does a
cheap LoRA fine-tune of a small open model buy over prompting it, and where does it still fail?*

```text
Input:  "Lidocaine-induced cardiac asystole. Intravenous administration of a single 50-mg bolus
         of lidocaine in a 67-year-old man resulted in profound depression of ..."
Target: {"chemicals": ["Lidocaine"],
         "diseases": ["cardiac asystole", "depression", "bradyarrhythmias"],
         "relations": [["Lidocaine", "cardiac asystole"]]}
```

## Results

Measured on 200 BC5CDR test abstracts, the same documents for every system. F1 with 95%
bootstrap confidence intervals. Base model: Qwen2.5-0.5B-Instruct. Training: LoRA, 2 epochs over
the 498 usable training abstracts, about 4 hours on a 4-core desktop CPU (no GPU).

| System | Chemical F1 | Disease F1 | Relation F1 | Valid JSON | Hallucinated names |
|---|---|---|---|---|---|
| Zero-shot prompting | 0.484 (0.430-0.526) | 0.274 (0.240-0.309) | 0.161 (0.121-0.210) | 99.0% | 6.9% |
| Few-shot prompting (2 examples) | 0.357 (0.299-0.412) | 0.237 (0.210-0.265) | 0.151 (0.112-0.195) | 91.5% | 5.6% |
| **LoRA fine-tuned** | **0.761** (0.725-0.794) | **0.642** (0.610-0.671) | **0.364** (0.313-0.420) | 96.5% | 5.4% |

The fine-tuned model beats both prompting baselines on every field, with paired bootstrap
p < 0.001 in each case (the smallest value 2,000 resamples can show). Full tables, including
precision/recall and the error lists, are in [`results/results.md`](results/results.md); the
training curve is in [`results/training/`](results/training/) (dev loss 0.580 -> 0.236).

| System | Chemical P / R | Disease P / R | Relation P / R | Entities predicted per abstract |
|---|---|---|---|---|
| Zero-shot | 0.727 / 0.362 | 0.598 / 0.178 | 0.190 / 0.140 | 3.1 |
| Few-shot | 0.845 / 0.226 | 0.500 / 0.155 | 0.194 / 0.123 | 2.4 |
| LoRA | 0.853 / 0.686 | 0.656 / 0.629 | 0.538 / 0.275 | 7.5 |

Gold abstracts contain 8.2 entities on average.

**What the numbers say**

- **Prompting fails on recall, not precision.** The prompted model's chemical precision is
  already 0.73-0.85; it simply lists too little (3.1 of 8.2 entities). Fine-tuning mostly teaches
  *coverage* (what counts as an entity in this annotation scheme), raising disease recall from
  0.18 to 0.63 at equal or better precision.
- **Few-shot made things worse here, and the reason is instructive.** The two examples are the
  shortest training abstracts with a relation, chosen to keep the prompt cheap; each has 3
  entities. The model imitates that length and predicts 2.4 entities per abstract. In-context
  examples teach output style as much as the task, so a few-shot baseline is only as good as its
  examples.
- **Relations remain the hard part.** Relation precision rose from 0.19 to 0.54 but recall is
  0.28: when the model names a relation it is usually right, but it still misses most gold
  relations. Relations require document-level reasoning, which is where a 0.5B model trained on
  500 documents is weakest and where a larger base model should help most (not yet measured).
- **The remaining invalid outputs are all repetition loops.** Every invalid fine-tuned output
  repeats one entity until the 512-token limit ("renal damage", "renal damage", ...). This is a
  greedy-decoding failure, not a format failure, and a repetition penalty or de-duplicating
  constrained decoding should remove most of it.
- **Most frequent errors** are annotation-scheme boundaries: generic words the annotators tagged
  ("toxicity", "cancer", "sodium") are missed, and outcome words they did not tag ("death",
  "injury") are predicted.

## What is in the repository

| Module | Responsibility |
|---|---|
| [`data.py`](src/medextract/data.py) | Download with checksum, PubTator parser, conversion of span annotations into JSON targets and scoring gold |
| [`prompts.py`](src/medextract/prompts.py) | One prompt template shared by training, zero-shot and few-shot inference |
| [`train.py`](src/medextract/train.py) | LoRA SFT in a plain PyTorch loop: completion-only loss, length-grouped batching, gradient accumulation, warmup + cosine schedule, dev-loss model selection, JSONL training log |
| [`modeling.py`](src/medextract/modeling.py) | Model loading per device (CUDA bf16 / CPU fp32), optional 4-bit QLoRA, LoRA attachment, adapter merging |
| [`infer.py`](src/medextract/infer.py) | Batched greedy decoding that stops as soon as the JSON object closes |
| [`metrics.py`](src/medextract/metrics.py) | Robust output parsing, entity and relation scoring, hallucination rate, bootstrap CIs, paired significance tests |
| [`evaluate.py`](src/medextract/evaluate.py) | Resumable evaluation runs, comparison report, error analysis |
| [`cli.py`](src/medextract/cli.py) | `prepare`, `train`, `eval`, `report`, `predict`, `merge` |

## Quick start

```bash
git clone https://github.com/delowarcse/llm-finetuning-medical-extraction && cd llm-finetuning-medical-extraction
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

medextract prepare                                    # BC5CDR -> data/processed/{train,dev,test}.jsonl
medextract -v train --config configs/cpu-qwen0.5b.yaml
medextract eval --name lora --adapter runs/qwen0.5b-lora/adapter --limit 200
medextract eval --name zero-shot --limit 200
medextract eval --name few-shot --shots 2 --limit 200
medextract report                                     # -> results/results.md

medextract predict --adapter runs/qwen0.5b-lora/adapter "Cisplatin-induced nephrotoxicity in rats ..."
medextract merge --adapter runs/qwen0.5b-lora/adapter --out runs/merged   # standalone model
```

`scripts/run_cpu_benchmark.sh` runs the whole benchmark. Every evaluation writes predictions one
document at a time and resumes where it stopped, which matters on CPU.

**On a GPU.** `configs/gpu-qwen1.5b-qlora.yaml` trains Qwen2.5-1.5B-Instruct with 4-bit QLoRA,
gradient checkpointing and bf16 (`pip install -e ".[qlora]"`, one 16 GB GPU such as a Colab T4).
The training code path is the same as on CPU; I have only run the CPU configuration, so the GPU
config's hyperparameters are a starting point, not a tuned result.

## Method

**Task framing.** BC5CDR annotates character spans linked to MeSH ids. A generative model
does not see offsets, so each abstract is turned into a JSON target: the distinct chemical and
disease names in order of first appearance (case-insensitive de-duplication, original casing
kept), and relations as `[chemical, disease]` name pairs. The model never has to produce MeSH ids.

**Scoring.** Entities are compared as sets of normalised names per document and micro-averaged.
Relations are scored at the id level, as in the official CID task: each predicted name pair is
mapped to MeSH ids through the document's own annotated mentions, so "CDDP -> nephrotoxicity" and
"cisplatin -> renal toxicity" are the same relation if the annotators linked them to the same ids.
Composite mentions ("renal and hepatic toxicity") map to every id they carry. A test asserts that
the training targets, scored against gold, get F1 = 1.0 on all three fields, so target
construction and scoring cannot silently disagree.

Two generative failure modes are tracked besides F1: the share of outputs that are **valid JSON in
the expected schema**, and the **hallucination rate**, the share of predicted entity names that do
not occur in the input text at all.

**Training.** LoRA on all linear projections (r = 16, alpha = 32, dropout 0.05), 8.8M of the model's 503M
parameters (1.75%) trainable. The loss covers only the answer tokens and the end-of-turn token;
the prompt is masked. Batches are grouped by length to limit padding. The adapter kept is the one
with the lowest loss on held-out dev abstracts, which are never used for testing. Two of the
500 training abstracts exceed the 1,024-token limit and are skipped.

**Baselines.** The same base model, same system prompt and same decoding:
- *zero-shot*: instructions only;
- *few-shot*: instructions plus two worked examples, the two shortest training abstracts that
  contain a relation, chosen deterministically.

**Statistics.** 95% confidence intervals come from 1,000 bootstrap resamples of test documents.
System differences use a paired bootstrap on the same documents (2,000 resamples).

## Design decisions

- **A plain PyTorch training loop instead of a trainer framework.** The loop is about 150 lines and
  every choice in it is visible: masking, batching, schedule, checkpoint selection. It is easy
  to read in a review and has no version coupling to a fast-moving training library.
- **Names, not offsets or ids, as the output format.** Copying names from the text is what
  instruction models already do well; offsets would have to be counted and ids memorised.
  Scoring through the document's own mention table recovers id-level relation evaluation.
- **Early stopping at the closing brace.** Prompted base models often continue after the JSON with
  explanations. A stopping criterion that tracks brace depth outside string literals ends
  generation as soon as the object is complete. It is the same for every system, so latency
  comparisons stay fair.
- **Invalid output counts as an empty answer**, not as a skipped document. A model that cannot
  follow the format is penalised in recall, which is how it would behave in a pipeline.
- **Resumable, append-only evaluation.** Predictions are stored raw, so the report and the error
  analysis can be regenerated and re-scored without running the model again.
- **Offline tests.** The suite builds a byte-level BPE tokenizer and a 2-layer Llama in memory and
  runs real LoRA training and generation on them. CI needs no download and no GPU.

## Limitations

- The committed numbers use 200 of the 500 test abstracts, to keep a CPU run under a working day.
  The confidence intervals reflect that sample size.
- Greedy decoding occasionally loops (3.5% of fine-tuned outputs); no repetition penalty was used,
  so that all three systems decode identically.
- One base model and one LoRA configuration. Rank, learning rate and epochs were not tuned; the
  GPU config is untested.
- Entity matching is exact after normalisation. A prediction of "renal failure" for gold "acute
  renal failure" scores as one miss and one false positive. Published BC5CDR systems that tag
  spans are measured at the mention level, so these numbers are not directly comparable with them.
- Few-shot uses two fixed examples. Retrieving similar examples per document would be a stronger
  baseline.

## Development

```bash
pip install -e ".[dev]"
pytest                      # about 40 tests, a few seconds, no network
ruff check src tests && ruff format --check src tests
```

## Data and attribution

BC5CDR (BioCreative V Chemical Disease Relation corpus) is a U.S. Government work in the public
domain, distributed by NCBI and mirrored on the Hugging Face Hub by BigBIO. Please cite:
Li J, Sun Y, Johnson RJ, et al. *BioCreative V CDR task corpus: a resource for chemical disease
relation extraction.* Database, 2016. doi:10.1093/database/baw068.

The base model is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
(Apache-2.0).

## License

MIT
