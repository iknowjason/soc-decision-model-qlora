# Instructor Guide

Bonus demo: fine-tune a SOC decision model with QLoRA (Unsloth) on a free GPU, then run it in a generate-then-decide pipeline.

## Timing

### Full cold run (first time, nothing cached)

| Phase | Time |
|---|---|
| Open notebook, start GPU runtime, install Unsloth + deps | 3–5 min |
| Load 4-bit base + dataset | 2–3 min |
| QLoRA train (≈3B base, 3 epochs over 60 rows on a T4) | 8–15 min |
| Save adapter, switch to inference | 1–2 min |
| Generate-then-decide over the 18-alert eval set | 2–4 min |
| Eval plots (calibration, confusion, economics) | 1–2 min |
| **Total (cold)** | **≈ 20–30 min** |

### Live classroom demo (fast path — recommended)

| Phase | Time |
|---|---|
| Load base + **pre-trained adapter** (`MODE='load'`) | 2–3 min |
| Run the pipeline on the eval set + money-shot alert | 2–4 min |
| Walk the calibration picture + economics table | 3–5 min |
| **Total (live)** | **≈ 8–12 min** |

## Pre-run checklist (do this before class)

1. Run the whole notebook once on a T4 (`MODE='train'`) to warm it and shake out any version drift.
2. **Keep the trained `adapter/`** so the live demo can load it instead of training: either attach a zip of `adapter/` to a GitHub **release** (set `ADAPTER_RELEASE_URL` in cell 5) or `git add -f adapter/adapter_config.json adapter/adapter_model.safetensors`.
3. For the live demo, set **`MODE = 'load'`** in cell 5 — the notebook skips the data-format/train/save cells and loads the ready adapter (deterministic, ~8-12 min, no GPU-allocation gamble).
4. Confirm the generator model name in cell 3 (`GENERATOR_MODEL`) matches a model your LiteLLM proxy actually exposes, and that `OPENAI_API_BASE` is correct for your router.
4. Have a **Kaggle** copy ready as a fallback in case Colab won't allocate a free GPU on demo day.

## Talking points

- **Open on the problem, not the tool.** Run the money-shot alert through the *generator alone* first. It will sound confident and reasonable — and be wrong for Globex. Let that land before introducing the decision model.
- **Confidence vs. calibration.** Point at the reliability diagram: the generator has no calibrated probability at all; the decision model does. "Confident" and "correct" are not the same word.
- **The money shot line:** *"The big model is smarter at almost everything — except your environment. And your environment is the only thing you're paid to defend."*
- **The economics.** Tiny local model, no per-call API cost, millisecond inference — and it beats the big model *on Globex's data*. This is why "decision models" (e.g. Cloudflare Clef) are a real pattern, not a toy.
- **The durability payoff.** End on the tool-swap cell: change the generator, re-run the eval in one cell, decision layer unchanged. *This* is the answer to "AI changes weekly" — your data and your eval are the durable assets.

## Honesty notes (say these out loud)

- The dataset is **synthetic** and the org-specific rules are deliberately learnable, so the result is clean. On messy real data you'd need more examples and careful labeling.
- The demo trusts the decision model above a confidence threshold; in production the gate should lean harder toward escalating to a human.
- Unsloth + Colab themselves move fast. The notebook pins versions; the durable content is the *method*.

## Tuning knobs if the demo underperforms

- Bump `num_train_epochs` (3 → 5) or lower `learning_rate` if the model under/overfits.
- Drop to `unsloth/Llama-3.2-1B-Instruct` for a faster train (slightly weaker model).
- Regenerate a larger dataset: edit the counts in `data/generate_dataset.py` and re-run it.
