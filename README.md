# Fine-tuning Gemma 3 4B for Text-to-SQL with LoRA (QLoRA)

> Teach Google's **Gemma 3 4B** to convert natural-language questions into **SQL** for a banking database,
> using **QLoRA** (4-bit base + LoRA adapters) so it trains on a **free Google Colab T4 GPU**. Evaluated
> the right way — with **execution accuracy** (run the generated SQL and compare results), base vs
> fine-tuned.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chinmayharjai/gemma-lora-text-to-sql/blob/main/notebooks/gemma_lora_finetune.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![LoRA](https://img.shields.io/badge/PEFT-LoRA%2FQLoRA-purple)](https://github.com/huggingface/peft)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

📓 **The star is the Colab notebook:**
[`notebooks/gemma_lora_finetune.ipynb`](notebooks/gemma_lora_finetune.ipynb) — open it in Colab, set the
runtime to a T4 GPU, and run top to bottom.

> **Companion project:** the schema here mirrors
> [customer-spending-risk-analytics](https://github.com/chinmayharjai/customer-spending-risk-analytics), so
> the model writes SQL for that exact database. Together they tell the full story: *analytics by hand* →
> *an LLM that writes the analytics for you*.

---

## Table of contents
1. [What this project demonstrates](#1-what-this-project-demonstrates)
2. [LoRA & QLoRA explained](#2-lora--qlora-explained)
3. [The task & data](#3-the-task--data)
4. [How evaluation works](#4-how-evaluation-works)
5. [Project structure](#5-project-structure)
6. [Quickstart (Colab)](#6-quickstart-colab)
7. [Running locally](#7-running-locally)
8. [Configuration & hyperparameters](#8-configuration--hyperparameters)
9. [FAQ — questions an interviewer might ask](#9-faq--questions-an-interviewer-might-ask)
10. [Limitations & future work](#10-limitations--future-work)
11. [Tech stack](#11-tech-stack)

---

## 1. What this project demonstrates

- Adapting a modern open LLM (**Gemma 3**) to a domain task with **parameter-efficient fine-tuning**.
- The full SFT loop: dataset formatting → chat template → LoRA → training → evaluation → inference → saving.
- A **rigorous, objective metric** (execution accuracy) rather than vibes.
- Practical **single-GPU** engineering (4-bit quantization, gradient checkpointing, prompt masking).

## 2. LoRA & QLoRA explained

- **Full fine-tuning** updates all ~4B weights — far beyond a free GPU's memory.
- **LoRA (Low-Rank Adaptation)** freezes the base model and inserts small trainable low-rank matrices
  (A·B) into the attention/MLP projection layers. Only those (~0.1–1% of parameters) are trained, and they
  save to a tiny **adapter** file (a few MB).
- **QLoRA** loads the frozen base model in **4-bit** precision, then trains LoRA adapters on top. The
  quantized base shrinks the memory footprint enough to fit a 4B model — with training — on a 16 GB T4.

**Why it matters:** cheap, fast, portable. You can ship many task-specific adapters for one base model.

## 3. The task & data

**Task:** prompt = `database schema (CREATE TABLE…) + a natural-language question` → output = `SQL query`.

**Data:** [`src/prepare_data.py`](src/prepare_data.py) synthesizes a diverse banking Text-to-SQL dataset
grounded in the shared schema ([`src/schema.py`](src/schema.py)). It builds 20 **template families**
(counts, filters, aggregations, joins, top-N, monthly trends, `HAVING`, flagged/outlier queries) with
multiple paraphrases and sampled values, then splits into `train/val/test` (`data/*.jsonl`). Every gold
query is valid SQLite that executes against the evaluation database.

> Public alternative: the notebook notes how to mix in
> [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) for broader SQL
> coverage.

## 4. How evaluation works

String-matching SQL is misleading — many correct queries look different. Instead we use **execution
accuracy** ([`src/evaluate.py`](src/evaluate.py)):

1. Run the **predicted** SQL and the **gold** SQL against the same SQLite database.
2. Compare the **result sets** (order-insensitive).
3. Report `execution_accuracy`, `valid_sql_rate`, and `exact_match`.

Crucially, we measure the **base model first**, then the fine-tuned model, so the lift is provable.

## 5. Project structure

```
gemma-lora-text-to-sql/
├── notebooks/
│   └── gemma_lora_finetune.ipynb   # ⭐ the Colab fine-tuning notebook
├── src/
│   ├── schema.py                   # shared banking schema + SQLite builder
│   ├── prepare_data.py             # synthesize the Text-to-SQL dataset
│   ├── prompt.py                   # consistent prompt format + SQL cleanup
│   ├── train.py                    # scriptable QLoRA training (Unsloth)
│   ├── evaluate.py                 # execution-accuracy evaluation
│   └── inference.py                # generate SQL with the trained adapter
├── data/                           # train/val/test .jsonl (banking.db is generated)
├── requirements.txt
├── LICENSE
└── README.md
```

## 6. Quickstart (Colab)

1. Open [`notebooks/gemma_lora_finetune.ipynb`](notebooks/gemma_lora_finetune.ipynb) in Colab (badge above).
2. **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. You will: accept the Gemma license / log in to HF, build the dataset, load Gemma 3 4B in
   4-bit, attach LoRA, **measure the baseline**, fine-tune, **re-measure**, and try your own questions.

> Gemma is a **gated** model: accept the license once at
> https://huggingface.co/google/gemma-3-4b-it and create a token at
> https://huggingface.co/settings/tokens.

## 7. Running locally

The **data and evaluation** layers run on CPU (no GPU needed):

```bash
pip install -r requirements.txt
cd src
python prepare_data.py     # -> data/train|val|test.jsonl
python schema.py           # -> data/banking.db
python evaluate.py         # self-test: gold-vs-gold execution accuracy = 1.000
```

**Training/inference** need a GPU (use Colab, or a CUDA machine):

```bash
pip install unsloth datasets
cd src
python train.py                                  # -> outputs/gemma3-4b-text2sql-lora
python inference.py "How many corporate customers are there?"
```

## 8. Configuration & hyperparameters

| Setting | Value | Why |
|---|---|---|
| Base model | `unsloth/gemma-3-4b-it` | Strong small model; Unsloth handles Gemma 3 cleanly |
| Quantization | 4-bit (NF4) | Fits the frozen base on a T4 |
| LoRA rank `r` | 16 | Good capacity/size trade-off |
| `lora_alpha` | 16 | Scaling of the adapter update |
| Target modules | all attn + MLP projections | Where adaptation helps most |
| Max seq length | 2048 | Schema + question + SQL fit comfortably |
| Batch / grad-accum | 2 × 4 (eff. 8) | Fits T4 memory |
| LR / schedule | 2e-4 / cosine | Standard QLoRA recipe |
| Precision | fp16 | T4 has no bf16 |
| Epochs | 2 | Small dataset |
| Optimizer | `adamw_8bit` | Memory-efficient |

Tune `r`, epochs, and dataset size to trade quality vs. compute.

## 9. FAQ — questions an interviewer might ask

**Q: What's the difference between LoRA and QLoRA?**
LoRA freezes the base model and trains small low-rank adapters. QLoRA does the same but also **quantizes
the frozen base to 4-bit**, cutting memory so larger models fit on one GPU.

**Q: Why does LoRA work — why is a low-rank update enough?**
The weight *update* needed to adapt a pretrained model to a narrow task tends to be low-rank (it lives in a
small subspace). Representing it as A·B (rank `r`) captures most of the benefit with a fraction of the
parameters.

**Q: What do `r` and `lora_alpha` control?**
`r` is the rank (capacity) of the adapter; higher `r` = more expressive but larger/slower. `lora_alpha`
scales the adapter's contribution (effective scale ≈ `alpha/r`).

**Q: Why quantize the base but train in fp16?**
The frozen base dominates memory, so 4-bit it. The few trainable LoRA params keep higher precision for
stable gradient updates. (This mixed setup is the essence of QLoRA.)

**Q: Why evaluate with execution accuracy instead of BLEU/exact match?**
Two different SQL strings can return identical, correct results. Only running the query and comparing
result sets measures correctness; string match under-counts valid answers.

**Q: When would you choose fine-tuning over RAG (or vice versa)?**
RAG injects **knowledge** at inference (easy to update, supports citations) — great for "what does this
document say?". Fine-tuning teaches a **skill or output format/style** — great for "always write SQL in our
schema's dialect". They're complementary; this project is the fine-tuning half.

**Q: How do you avoid the model training on the prompt text?**
`train_on_responses_only` masks the prompt tokens so the loss is computed only on the assistant's SQL —
the model learns to *produce* SQL, not to echo the question.

**Q: What is gradient checkpointing and why use it?**
It trades compute for memory by recomputing activations during the backward pass instead of storing them —
essential to fit training on a 16 GB GPU.

**Q: How would you scale this to Gemma 3 12B?**
Run the same notebook on Colab Pro (L4/A100), keep 4-bit + gradient checkpointing, possibly shorten the
sequence length and reduce batch size. The code is parameterized by `model_name`.

**Q: How do you deploy a LoRA adapter?**
Ship the small adapter alongside the base model; load base + adapter at serve time (or merge the adapter
into the base weights for a single artifact). Multiple task adapters can share one base.

## 10. Limitations & future work

- The synthetic dataset focuses on single-table and simple-join queries; it doesn't yet cover nested
  subqueries, window functions, or multi-join reasoning.
- Small dataset (hundreds of examples) — great for learning, modest for robustness.
- Evaluation DB is small; add a larger, schema-faithful DB and a *harder* held-out split.

**Next steps:** add harder query families and the public `sql-create-context` data; raise LoRA rank; scale
to Gemma 3 12B; add a SQL-syntax validator and self-correction loop; push the adapter to the HF Hub.

## 11. Tech stack

**Gemma 3 4B**, **Unsloth**, **PEFT/LoRA + QLoRA (4-bit)**, **TRL `SFTTrainer`**, **Hugging Face
Transformers/Datasets**, **SQLite** (execution eval), **Google Colab** (free T4).

---

*The dataset is synthetic and grounded in a banking schema so the whole project is reproducible and
shareable. Licensed under [MIT](LICENSE).*
