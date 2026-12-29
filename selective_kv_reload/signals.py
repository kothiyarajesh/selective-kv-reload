"""Ground-truth-free silent-error detection signals for Pass-1 -> Pass-2 gating.

Includes:
  - Per-token logit margin, top-1 probability, and entropy
  - Digit-token-specific uncertainty aggregation
  - Zero-GPU exact-ID copy-verify check against source document tokens
  - AUROC (Mann-Whitney U) helper
"""
from __future__ import annotations

import math
import re
from typing import Sequence

ID_RE = re.compile(r"\b\d{4,}\b|\b\d+\.\d+\.\d+\b")


def extract_id_tokens(text: str) -> set[str]:
    """Extract numeric IDs and semantic version tokens from a document."""
    return set(ID_RE.findall(text or ""))


def has_ungrounded_exact_id(doc_id_set: set[str], answer: str) -> bool:
    """Return True if an answer emits a numeric ID/version absent from the source document."""
    return any(tok not in doc_id_set for tok in ID_RE.findall(answer or ""))


def token_uncertainty_from_logits(logits_row) -> dict[str, float]:
    """Compute top1-top2 margin, entropy, and top1 prob from a 1D tensor/list of logits."""
    if hasattr(logits_row, "float"):
        import torch

        row = logits_row.detach().float()
        probs = torch.softmax(row, dim=-1)
        top2 = torch.topk(row, k=2)
        margin = float(top2.values[0] - top2.values[1])
        top1_prob = float(probs[top2.indices[0]])
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
        return {
            "margin": margin,
            "top1_prob": top1_prob,
            "entropy": entropy,
        }

    vals = [float(x) for x in logits_row]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    z = sum(exps)
    probs = [e / z for e in exps]
    s_vals = sorted(vals, reverse=True)
    margin = s_vals[0] - s_vals[1] if len(s_vals) >= 2 else s_vals[0]
    top1_prob = max(probs)
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    return {
        "margin": margin,
        "top1_prob": top1_prob,
        "entropy": entropy,
    }


def summarize_generation_signals(
    step_signals: list[dict[str, float]],
    step_texts: list[str] | None = None,
) -> dict[str, float]:
    """Aggregate per-step logit signals into question-level silent-error risk scores."""
    if not step_signals:
        return {
            "min_margin": 0.0,
            "mean_margin": 0.0,
            "max_entropy": 0.0,
            "mean_entropy": 0.0,
            "min_top1_prob": 0.0,
            "digit_min_margin": 0.0,
            "digit_max_entropy": 0.0,
        }

    margins = [s["margin"] for s in step_signals]
    entropies = [s["entropy"] for s in step_signals]
    probs = [s["top1_prob"] for s in step_signals]

    digit_margins = []
    digit_entropies = []
    if step_texts and len(step_texts) == len(step_signals):
        for s, txt in zip(step_signals, step_texts):
            if any(ch.isdigit() for ch in txt):
                digit_margins.append(s["margin"])
                digit_entropies.append(s["entropy"])

    return {
        "min_margin": min(margins),
        "mean_margin": sum(margins) / len(margins),
        "max_entropy": max(entropies),
        "mean_entropy": sum(entropies) / len(entropies),
        "min_top1_prob": min(probs),
        "digit_min_margin": min(digit_margins) if digit_margins else min(margins),
        "digit_max_entropy": max(digit_entropies) if digit_entropies else max(entropies),
    }


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Compute AUROC via Mann-Whitney U (higher score = more likely error=1)."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))
