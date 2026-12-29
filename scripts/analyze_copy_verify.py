"""Evaluate the zero-GPU, zero-ground-truth Exact-ID Copy-Verify Gate on exact-recall-kv.

Flags any compressed-cache answer containing a numeric ID/version token that does NOT
appear verbatim as a complete token in the source document. Costs microseconds on CPU,
catches near-miss (NM) digit corruptions and truncated codes with near-zero false positives.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

ID_RE = re.compile(r"\b\d{4,}\b|\b\d+\.\d+\.\d+\b")


def has_ungrounded_exact_id(doc_id_set: set[str], answer: str) -> bool:
    return any(tok not in doc_id_set for tok in ID_RE.findall(answer or ""))


def evaluate_model_cfg(erkv: str, model_key: str, cfg: str, docs_ids: dict[str, set[str]]) -> dict | None:
    prefix = f"probe_{model_key}_test_"
    exact_path = os.path.join(erkv, "results", "eval", f"{prefix}exact.json")
    comp_path = os.path.join(erkv, "results", "eval", f"{prefix}{cfg}.json")
    fc_path = os.path.join(erkv, "results", "score", model_key, "failures_classified.json")
    if not (os.path.exists(exact_path) and os.path.exists(comp_path) and os.path.exists(fc_path)):
        return None
    ed = json.load(open(exact_path, encoding="utf-8"))
    cd = json.load(open(comp_path, encoding="utf-8"))
    fc = json.load(open(fc_path, encoding="utf-8"))
    cat_map = {(x["doc"], x["q"].strip()): x["cat"] for x in fc if x["cfg"] == cfg}

    tot = flagged = tp = fp = 0
    cc, ct = Counter(), Counter()
    for did, cdoc in cd.items():
        if did not in ed:
            continue
        id_set = docs_ids[did]
        for ei, ci in zip(ed[did]["items"], cdoc["items"]):
            tot += 1
            flag = has_ungrounded_exact_id(id_set, ci["out"])
            flagged += int(flag)
            if ei["ok"] and not ci["ok"]:
                cat = cat_map.get((did, ci["q"].strip()), "?")
                ct[cat] += 1
                if flag:
                    cc[cat] += 1
                    tp += 1
            elif ci["ok"] and flag:
                fp += 1
    return {
        "model": model_key,
        "cfg": cfg,
        "n_questions": tot,
        "flagged": flagged,
        "flagged_pct": round(100.0 * flagged / max(1, tot), 2),
        "tp_newly_wrong": tp,
        "total_newly_wrong": sum(ct.values()),
        "fp_still_right": fp,
        "nm_caught": f"{cc['NM']}/{ct['NM']}",
        "fv_caught": f"{cc['FV']}/{ct['FV']}",
        "ds_caught": f"{cc['DS']}/{ct['DS']}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--erkv", default="../exact-recall-kv")
    ap.add_argument("--out", default="results/copy_verify_gate.json")
    args = ap.parse_args()

    docs_path = os.path.join(args.erkv, "data", "test", "documents.jsonl")
    docs_raw = {d["id"]: d["text"] for d in map(json.loads, open(docs_path, encoding="utf-8"))}
    docs_ids = {did: set(ID_RE.findall(txt)) for did, txt in docs_raw.items()}

    targets = [
        ("q35", "B64m4k8W256a1u"),
        ("llama31", "B64m4k8W256a1u"),
        ("q3vl", "B64m4k8W256a1u"),
        ("q35", "quest10+xp"),
        ("q35", "quest22"),
        ("q35", "q4g32"),
        ("q35", "B64m4k8W256a1u+xp"),
        ("q35", "B64m2k4W256a1u"),
    ]
    rows = []
    for mk, cfg in targets:
        res = evaluate_model_cfg(args.erkv, mk, cfg, docs_ids)
        if res:
            rows.append(res)
            print(
                f"{mk:8s} {cfg:18s}: n={res['n_questions']:3d} flagged={res['flagged']:2d} "
                f"({res['flagged_pct']:4.1f}%) | TP={res['tp_newly_wrong']:2d}/{res['total_newly_wrong']:3d} | "
                f"FP={res['fp_still_right']} | NM={res['nm_caught']} | FV={res['fv_caught']} | DS={res['ds_caught']}"
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
