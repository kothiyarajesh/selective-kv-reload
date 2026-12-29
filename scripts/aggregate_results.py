"""Aggregate experiment outputs into a compact summary JSON and optional Markdown report."""
from __future__ import annotations

import argparse
import json
import math
import os


def auroc(labels, scores):
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def summarize_sr(stats_paths: list[str]) -> dict | None:
    recs = []
    for p in stats_paths:
        if os.path.isfile(p):
            recs.extend(json.load(open(p, encoding="utf-8"))["records"])
    if not recs:
        return None
    n = len(recs)
    exact_ok = sum(r["exact_ok"] for r in recs)
    plain_ok = sum(r["plain_ok"] for r in recs)
    labels = [1 if (r["exact_ok"] and not r["plain_ok"]) else 0 for r in recs]

    variants = {}
    for v in ["rand_reload", "attn_reload", "hybrid_reload", "lex_reload", "gold_all"]:
        if not all(v in r["variants"] for r in recs):
            continue
        ok = sum(r["variants"][v]["ok"] for r in recs)
        fixed = sum(1 for r in recs if r["exact_ok"] and not r["plain_ok"] and r["variants"][v]["ok"])
        broken = sum(1 for r in recs if r["exact_ok"] and r["plain_ok"] and not r["variants"][v]["ok"])
        p2r = sum(1 for r in recs if not r["plain_ok"] and r["variants"][v]["ok"])
        r2p = sum(1 for r in recs if r["plain_ok"] and not r["variants"][v]["ok"])
        da = auroc(labels, [1 if r["variants"][v]["disagree_with_p1"] else 0 for r in recs])
        variants[v] = {
            "ok": ok,
            "accuracy": round(ok / n, 4),
            "vs_plain_pts": round(100.0 * (ok - plain_ok) / n, 2),
            "plain_to_right": p2r,
            "right_to_plain": r2p,
            "mcnemar_p": round(mcnemar_p(p2r, r2p), 4),
            "fixed": fixed,
            "broken": broken,
            "disagree_auroc": round(da, 4) if da is not None else None,
        }

    return {
        "n_questions": n,
        "exact_ok": exact_ok,
        "exact_accuracy": round(exact_ok / n, 4),
        "plain_ok": plain_ok,
        "plain_accuracy": round(plain_ok / n, 4),
        "newly_wrong": sum(labels),
        "block_recall": {
            "attn_reload": round(sum(r["attn_hit_all"] for r in recs) / n, 4),
            "lex_reload": round(sum(r["lex_hit_all"] for r in recs) / n, 4),
            "hybrid_reload": round(sum(r["hybrid_hit_all"] for r in recs) / n, 4),
        },
        "signal_auroc": {
            name: round(auroc(labels, [fn(r) for r in recs]), 4)
            for name, fn in [
                ("max_entropy", lambda r: r["signals"]["max_entropy"]),
                ("neg_min_top1_prob", lambda r: -r["signals"]["min_top1_prob"]),
                ("neg_min_margin", lambda r: -r["signals"]["min_margin"]),
                ("digit_max_entropy", lambda r: r["signals"]["digit_max_entropy"]),
            ]
            if auroc(labels, [fn(r) for r in recs]) is not None
        },
        "variants": variants,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="Directory holding completed stage subfolders")
    ap.add_argument("--out", default="results/gpu_summary.json")
    args = ap.parse_args()

    out = {"model": "Qwen/Qwen3.5-4B", "dtype": "bf16", "experiments": {}}
    for tag in [
        "q35_4k_k16",
        "q35_16k_en_log_k8",
        "q35_16k_en_log_k16",
        "q35_16k_en_log_k32",
        "q35_16k_zh_k16",
        "q35_16k_5pct_k16",
    ]:
        p = os.path.join(args.raw_dir, tag, "signals_and_stats.json")
        s = summarize_sr([p])
        if s:
            out["experiments"][tag] = s

    asym_p = os.path.join(args.raw_dir, "innov_asym_kv", "asym_summary.json")
    if os.path.isfile(asym_p):
        out["asym_kv"] = json.load(open(asym_p, encoding="utf-8"))

    sal_p = os.path.join(args.raw_dir, "innov_salience_layer_5pct", "salience_layer_summary.json")
    if os.path.isfile(sal_p):
        sal = json.load(open(sal_p, encoding="utf-8"))
        out["salience_and_layer_reload"] = {
            "cfg": sal["cfg"],
            "pin_share": sal["pin_share"],
            "budget_k": sal["budget_k"],
            "stats": sal["stats"],
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
