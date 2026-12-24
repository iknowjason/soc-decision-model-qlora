# Fine-Tune Your Own SOC Decision Model (QLoRA + Unsloth)

> **Bonus / optional demo.** Not required for the course. Self-contained and **GPU-free** — everything runs from a free cloud notebook.

Fine-tune a small open LLM into a **SOC triage decision model** using **QLoRA** with **Unsloth** on a **free Google Colab (or Kaggle) GPU**, then wire it into a **generate-then-decide** pipeline a SOC analyst can actually use:

- A general-purpose LLM **proposes** a disposition for an alert (fluent, but it doesn't know *your* environment).
- Your **fine-tuned adapter** — trained on *your org's* historical dispositions — **scores and gates** that proposal, returning calibrated probabilities over a fixed action set instead of prose.

The payoff: a small, cheap model tuned on your own data **out-judges a big fluent model on your environment**, at a fraction of the cost and latency.

## The durable skills (why it's worth your time)

Tools change weekly; these three ideas don't:

1. **QLoRA / PEFT** — cheaply adapting a base model to a domain, and what a LoRA adapter actually *is*.
2. **Generate-then-decide / LLM-as-judge** — separating fluent generation from calibrated decision-making.
3. **Calibration & evaluation** — the most durable skill: proving a model is good enough for *your* environment, and re-checking it when you swap tools.

> This repo pins library versions on purpose. Unsloth/Colab move fast — the point is the *pattern*, not the exact package.

## The "money shot"

> `svc-globex-backup` performed an **interactive logon** from a new workstation at 02:14.

A general LLM **closes it benign** ("backup service account, off-hours is normal"). But your decision model learned from Globex history that `svc-globex-backup` is **non-interactive by policy** — an interactive logon is a classic sign of credential theft — and returns `P(escalate) ≈ 0.9`, so the gate **flips the call**.

> *"The big model is smarter at almost everything — except your environment. And your environment is the only thing you're paid to defend."*

## Architecture

```
            alert + context (JSON)
                     │
        ┌────────────┴─────────────┐
        │  GENERATOR (swappable)   │  general LLM via LiteLLM proxy
        │  proposes action + why   │  (fluent, environment-blind)
        └────────────┬─────────────┘
                     │ (state, proposed_action)
        ┌────────────┴─────────────┐
        │  DECISION MODEL (yours)  │  small base + your QLoRA adapter
        │  calibrated P(answer)    │  (trained on YOUR dispositions)
        └────────────┬─────────────┘
                     │
            ┌────────┴────────┐
            │  GATE / ROUTER  │  allow · flip · escalate-to-human · defer
            └────────┬────────┘
                     │
         disposition + audit record (why)
```

**Action set:** `escalate` · `contain` · `close_benign` · `need_more_info`

## Prerequisites

- A Google account (Colab) **or** a Kaggle account — both give a free GPU. *If one won't allocate a GPU, switch to the other.*
- Your **SANS LiteLLM key** (from Lab 1.2), stored via the notebook's **Secrets** feature — never hard-coded.
- A browser. **No local GPU, no local setup.**
- Keep to a **small base model** (free tier ≈ 15 GB VRAM): a 1–3B instruct model is ideal.

## Quick start (students)

1. Open `notebooks/soc_decision_model.ipynb` in **Colab** or **Kaggle**; set the runtime to a **T4 GPU**.
2. Add your SANS LiteLLM key to the notebook **Secrets** as `LITELLM_API_KEY`.
3. Run the cells top to bottom (cell 5 sets `MODE`; keep the default `MODE='train'` to fine-tune it yourself — that's the point. `MODE='load'` uses a ready adapter for a live demo or a no-GPU fallback):
   - inspect the data (`data/globex_dispositions.jsonl`),
   - train the QLoRA adapter (~10 min),
   - run the **money-shot** alert and watch it get flipped,
   - read the **calibration** picture and the **economics** table,
   - **swap the generator** model and re-run the eval — the decision layer still holds.

## Repo layout

```
.
├── README.md
├── INSTRUCTOR.md                 # timing, pre-run steps, talking points
├── requirements.txt
├── notebooks/
│   └── soc_decision_model.ipynb  # train -> pipeline -> eval (all-in-notebook)
├── data/
│   ├── generate_dataset.py       # how the synthetic corpus is built
│   ├── globex_dispositions.jsonl # training set
│   └── globex_eval.jsonl         # eval set (includes the money shot)
├── src/
│   ├── pipeline.py               # generate-then-decide + gate
│   └── evaluate.py               # calibration (ECE/reliability), confusion, cost/latency
├── adapter/                      # your trained adapter lands here (git-ignored by default)
└── LICENSE
```

## Responsible use

This is a **defensive** demo: a decision-support model that helps a human analyst triage faster and more consistently. The model **advises; a human owns the verdict** — the gate escalates to a person, it does not act autonomously. Train only on data you're authorized to use, and never deploy a triage model without ongoing evaluation.

## Caveats

- Free cloud GPUs are rate-limited and not guaranteed; Kaggle often allocates more reliably for a class than Colab free.
- Keep the base model small so it fits the free tier.
- The "small-tuned beats big-fluent" result is honest **only** because the task is narrow and the dataset encodes a real, learnable, org-specific pattern. Don't overclaim it as a general law.

---

*Part of the SANS SEC598 bonus material. Synthetic data only — no real customer data.*
