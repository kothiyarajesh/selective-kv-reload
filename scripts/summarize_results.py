"""Format signals_and_stats.json from selective_reload_runner into a clean Markdown report."""
from __future__ import annotations

import argparse
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stats_json", help="Path to signals_and_stats.json")
    ap.add_argument("--out", default="", help="Output markdown path (default: <dir>/SUMMARY.md)")
    args = ap.parse_args()

    data = json.load(open(args.stats_json, encoding="utf-8"))
    s = data["summary"]
    n = s["n_questions"]

    lines = [
        f"# Selective Reload Results (`{s['cfg']}`, budget `K={s['budget_k']}` blocks)",
        "",
        f"- **Questions:** {n}",
        f"- **Exact KV baseline:** {s['exact_ok']}/{n} ({100*s['exact_ok']/max(1,n):.1f}%)",
        f"- **Plain compressed (`{s['cfg']}`):** {s['plain_ok']}/{n} ({100*s['plain_ok']/max(1,n):.1f}%) — **{s['plain_newly_wrong']} newly wrong**",
        "",
        "## Variant Comparison (Same Pass-2 Block Budget)",
        "",
        "| Variant | Accuracy | vs Plain (pts) | Newly Wrong Fixed | Right Broken | Disagree AUROC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for v, st in s["variants"].items():
        da = "-" if st["disagree_auroc_for_p1_error"] is None else f"{st['disagree_auroc_for_p1_error']:.3f}"
        lines.append(
            f"| `{v}` | {st['ok']}/{n} ({100*st['accuracy']:.1f}%) | {st['vs_plain_pts']:+.2f} | "
            f"{st['p1_newly_wrong_fixed']} | {st['p1_right_broken']} | {da} |"
        )

    lines += [
        "",
        "## Gold-Block Recall (All Gold Aggregated Blocks Included in Reload Set)",
        "",
        f"- `attn_reload`: **{100*s['block_recall']['attn_all_gold_found']:.1f}%**",
        f"- `lex_reload`: **{100*s['block_recall']['lex_all_gold_found']:.1f}%**",
        f"- `hybrid_reload`: **{100*s['block_recall']['hybrid_all_gold_found']:.1f}%**",
        "",
        "## Ground-Truth-Free Silent-Error Detection (AUROC on `exact_ok & ~plain_ok`)",
        "",
        "| Signal | AUROC |",
        "|---|---:|",
    ]
    for k, v in s["signal_auroc_for_newly_wrong"].items():
        lines.append(f"| `{k}` | {'-' if v is None else f'{v:.3f}'} |")

    out_path = args.out or os.path.join(os.path.dirname(args.stats_json), "SUMMARY.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
