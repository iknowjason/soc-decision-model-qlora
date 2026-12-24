"""
Evaluation for the SOC decision model: accuracy, calibration (ECE + reliability
diagram), confusion matrix, and a cost/latency comparison vs. the generator.

The durable skill this teaches: how to prove a model is good enough for YOUR
environment -- and how to re-check it in one run after you swap a model.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from pipeline import ACTIONS, generate_proposal, score_actions


def load_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def expected_calibration_error(confidences, correct, n_bins=10):
    """Standard ECE over equal-width confidence bins."""
    import numpy as np

    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc = corr[mask].mean()
        avg_conf = conf[mask].mean()
        ece += (mask.sum() / len(conf)) * abs(acc - avg_conf)
    return float(ece)


def plot_reliability(confidences, correct, title, out_path=None, n_bins=10):
    import matplotlib.pyplot as plt
    import numpy as np

    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        centers.append((lo + hi) / 2)
        accs.append(corr[mask].mean())

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    ax.plot(centers, accs, "o-", label="model")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{title}\nECE={expected_calibration_error(conf, corr, n_bins):.3f}")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if out_path:
        fig.savefig(out_path, bbox_inches="tight", dpi=120)
    return fig


def confusion(y_true, y_pred, labels=ACTIONS):
    import numpy as np

    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[idx.get(t, 0), idx.get(p, 0)] += 1
    return m


# --------------------------------------------------------------------------- #
# Runners
# --------------------------------------------------------------------------- #
def eval_decision_model(eval_rows, model, tokenizer):
    """Decision model: accuracy + calibration + per-example confidence."""
    y_true, y_pred, confs, correct, latencies = [], [], [], [], []
    for row in eval_rows:
        t0 = time.perf_counter()
        scores = score_actions(row["alert"], model, tokenizer)
        latencies.append(time.perf_counter() - t0)
        pred = max(scores, key=scores.get)
        y_true.append(row["disposition"])
        y_pred.append(pred)
        confs.append(scores[pred])
        correct.append(int(pred == row["disposition"]))
    return {
        "accuracy": sum(correct) / len(correct),
        "ece": expected_calibration_error(confs, correct),
        "mean_latency_s": sum(latencies) / len(latencies),
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confs,
        "correct": correct,
    }


def eval_generator(eval_rows, client, generator_model):
    """Generator-only baseline: accuracy + latency (no calibrated confidence)."""
    y_true, y_pred, latencies = [], [], []
    for row in eval_rows:
        t0 = time.perf_counter()
        prop = generate_proposal(row["alert"], client, generator_model)
        latencies.append(time.perf_counter() - t0)
        y_true.append(row["disposition"])
        y_pred.append(prop["action"])
    correct = [int(p == t) for p, t in zip(y_pred, y_true)]
    return {
        "accuracy": sum(correct) / len(correct),
        "mean_latency_s": sum(latencies) / len(latencies),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def summary_table(gen_res, dec_res):
    """A compact comparison -- the 'economics slide'."""
    rows = [
        ("accuracy", f"{gen_res['accuracy']:.2%}", f"{dec_res['accuracy']:.2%}"),
        ("mean latency (s)", f"{gen_res['mean_latency_s']:.3f}", f"{dec_res['mean_latency_s']:.3f}"),
        ("calibrated prob?", "no", "yes"),
        ("ECE", "n/a", f"{dec_res['ece']:.3f}"),
    ]
    width = 22
    out = [f"{'metric':<{width}}{'generator':<16}{'decision model':<16}", "-" * (width + 32)]
    for name, g, d in rows:
        out.append(f"{name:<{width}}{g:<16}{d:<16}")
    return "\n".join(out)
