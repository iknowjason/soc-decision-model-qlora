"""
Generate-then-decide pipeline for SOC alert triage.

  GENERATOR (general LLM via the LiteLLM/OpenAI-compatible proxy)
      proposes a disposition + rationale -- fluent, but environment-blind.
  DECISION MODEL (your small base + QLoRA adapter, run locally)
      scores calibrated probabilities over the fixed action set.
  GATE
      combines the two and decides whether to trust, flip, or defer to a human.

The decision model is scored by "answer scoring": for the same prompt, we measure
the probability the model assigns to each candidate label and softmax over them.
That gives a calibrated distribution over actions instead of free text -- the
Clef-style "decision model" idea, done locally so logprobs are always available.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

ACTIONS = ["escalate", "contain", "close_benign", "need_more_info"]

SYSTEM_PROMPT = (
    "You are Globex Automation's SOC triage decision model. "
    "Given a single security alert, respond with exactly one disposition label "
    f"from this set and nothing else: {', '.join(ACTIONS)}."
)


def alert_to_prompt(alert: dict) -> str:
    """The user-turn content shown to both the generator and the decision model."""
    return "Alert:\n" + json.dumps(alert, indent=2) + "\n\nDisposition:"


# --------------------------------------------------------------------------- #
# Generator: general LLM via the OpenAI-compatible proxy
# --------------------------------------------------------------------------- #
def make_generator_client():
    """Build an OpenAI client pointed at the SANS LiteLLM proxy.

    Expects env vars:
      OPENAI_API_BASE  e.g. https://router.ai.sanslabs.cloud/v1
      OPENAI_API_KEY   your LiteLLM virtual key (starts with sk-)
    """
    from openai import OpenAI

    base = os.environ.get("OPENAI_API_BASE") or os.environ["OPENAI_BASE_URL"]
    key = os.environ["OPENAI_API_KEY"]
    return OpenAI(base_url=base, api_key=key)


def generate_proposal(alert: dict, client, model_name: str) -> dict:
    """Ask the general LLM for a disposition + one-line rationale."""
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT
             + " Then, on a second line after 'Why:', give a one-sentence rationale."},
            {"role": "user", "content": alert_to_prompt(alert)},
        ],
        temperature=0,
        max_tokens=80,
    )
    text = resp.choices[0].message.content.strip()
    first = text.splitlines()[0].strip().lower()
    action = next((a for a in ACTIONS if a in first), "need_more_info")
    why = ""
    for line in text.splitlines():
        if line.lower().startswith("why:"):
            why = line[4:].strip()
    return {"action": action, "rationale": why, "raw": text}


# --------------------------------------------------------------------------- #
# Decision model: local answer-scoring over the fixed action set
# --------------------------------------------------------------------------- #
def score_actions(alert: dict, model, tokenizer) -> dict:
    """Return a calibrated probability for each action via answer scoring."""
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": alert_to_prompt(alert)},
    ]
    prompt_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    logprobs = {}
    for action in ACTIONS:
        cont = tokenizer(" " + action, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        full = torch.cat([prompt_ids, cont], dim=1)
        with torch.no_grad():
            logits = model(full).logits
        # sum log p of the continuation tokens
        total = 0.0
        for i in range(cont.shape[1]):
            pos = prompt_ids.shape[1] + i - 1
            step = torch.log_softmax(logits[0, pos], dim=-1)
            total += step[cont[0, i]].item()
        logprobs[action] = total

    # softmax over the per-action total logprobs -> calibrated distribution
    import math

    mx = max(logprobs.values())
    exps = {a: math.exp(lp - mx) for a, lp in logprobs.items()}
    z = sum(exps.values())
    return {a: v / z for a, v in exps.items()}


# --------------------------------------------------------------------------- #
# Gate
# --------------------------------------------------------------------------- #
@dataclass
class Decision:
    final_action: str
    confidence: float
    proposed_action: str
    scores: dict
    flipped: bool
    reason: str
    audit: dict = field(default_factory=dict)


def gate(alert: dict, proposal: dict, scores: dict, threshold: float = 0.6) -> Decision:
    """Trust the decision model when it is confident; otherwise defer to a human.

    - decision model confident (max prob >= threshold): take its action; if it
      disagrees with the generator, mark it flipped.
    - decision model unsure: escalate to a human (need_more_info).
    """
    top = max(scores, key=scores.get)
    conf = scores[top]
    proposed = proposal["action"]

    if conf < threshold:
        final, reason = "need_more_info", f"decision model unsure (max p={conf:.2f} < {threshold})"
        flipped = proposed != final
    else:
        final = top
        flipped = top != proposed
        reason = ("agrees with generator" if not flipped
                  else f"flipped generator '{proposed}' -> '{top}' (p={conf:.2f})")

    return Decision(
        final_action=final,
        confidence=conf,
        proposed_action=proposed,
        scores=scores,
        flipped=flipped,
        reason=reason,
        audit={
            "alert": alert,
            "generator": proposal,
            "decision_scores": scores,
            "threshold": threshold,
        },
    )


def run_pipeline(alert, model, tokenizer, client, generator_model, threshold=0.6) -> Decision:
    proposal = generate_proposal(alert, client, generator_model)
    scores = score_actions(alert, model, tokenizer)
    return gate(alert, proposal, scores, threshold)
