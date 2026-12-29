"""Two-step selective KV block reload experiment runner on top of m2g-ai/exact-recall-kv.

Compares same-budget (K blocks) Pass-2 strategies on the ExactRecall-KV benchmark harness:
  - exact          : full-precision KV baseline
  - plain          : standard compressed KV routing (e.g. B64m4k8W256a1u, keep ~10%)
  - rand_reload    : Pass 2 pins K random non-gold aggregated blocks (control)
  - attn_reload    : Pass 2 pins top-K blocks Pass 1 attended to across all compressed layers
  - lex_reload     : Pass 2 pins top-K blocks matched lexically against question + Pass-1 draft
  - hybrid_reload  : Pass 2 pins merged union of attn_reload + lex_reload (same budget K)
  - gold_all       : oracle upper bound — Pass 2 pins the exact gold record blocks

Also records ground-truth-free Pass-1 uncertainty signals (min_margin, max_entropy,
digit_min_margin, digit_max_entropy) and Pass-1 <-> Pass-2 disagreement to evaluate
silent-error detection AUROC without ground truth.

Usage:
    python -m selective_kv_reload.runner \
        --erkv ../exact-recall-kv \
        --model Qwen/Qwen3.5-4B \
        --docs test-en-16000-2,test-en-16000-4 \
        --budget-k 16 \
        --cfg B64m4k8W256a1u \
        --empty-think \
        --out out/sr_q35
"""
from __future__ import annotations

import argparse
import bisect
import gc
import json
import os
import random
import sys
import time
from collections import defaultdict

from selective_kv_reload.retriever import BlockLexicalIndex
from selective_kv_reload.signals import auroc, summarize_generation_signals, token_uncertainty_from_logits


def _gold_blocks(doc: dict, it: dict, pre_len: int, starts: list[int], block_size: int) -> list[int]:
    tags = [it["tags"][1]] if it["type"] == "D" else it["tags"]
    out = set()
    for t in tags:
        c0 = doc["rec_char"][t]
        c1 = doc["text"].find("\n\n", c0)
        if c1 == -1:
            c1 = len(doc["text"])
        t0 = bisect.bisect_left(starts, pre_len + c0)
        t1 = max(t0 + 1, bisect.bisect_left(starts, pre_len + c1))
        out.update(range(t0 // block_size, (t1 - 1) // block_size + 1))
    return sorted(out)


def _block_texts_from_tokens(tok, ids_1d, block_size: int, nb: int) -> list[str]:
    arr = ids_1d.tolist()
    texts = []
    for b in range(nb):
        chunk = arr[b * block_size : (b + 1) * block_size]
        texts.append(tok.decode(chunk, skip_special_tokens=False))
    return texts


def _merge_ranked(list_a: list[int], list_b: list[int], k: int) -> list[int]:
    """Round-robin merge preserving priority and uniqueness up to budget k."""
    out: list[int] = []
    seen: set[int] = set()
    i = j = 0
    while len(out) < k and (i < len(list_a) or j < len(list_b)):
        if i < len(list_a):
            x = list_a[i]
            i += 1
            if x not in seen:
                seen.add(x)
                out.append(x)
                if len(out) >= k:
                    break
        if j < len(list_b):
            y = list_b[j]
            j += 1
            if y not in seen:
                seen.add(y)
                out.append(y)
    return out


def _generate_with_signals(r, tok, logits, max_new: int, eos_ids: set[int]):
    """Greedy generation matching exact-recall-kv while recording Pass-1 uncertainty signals."""
    import torch

    out_ids: list[int] = []
    step_sigs: list[dict[str, float]] = []
    step_texts: list[str] = []
    cur = logits
    for _ in range(max_new):
        sig = token_uncertainty_from_logits(cur)
        nxt = int(cur.argmax(-1))
        if nxt in eos_ids:
            break
        out_ids.append(nxt)
        step_sigs.append(sig)
        step_texts.append(tok.decode([nxt], skip_special_tokens=False))
        cur = r.prefill(torch.tensor([nxt], dtype=torch.long, device=cur.device), chunk=1)
    text = tok.decode(out_ids, skip_special_tokens=True)
    return text, summarize_generation_signals(step_sigs, step_texts)


def _snapshot_recv(stores) -> list:
    return [s.recv.clone() for s in stores]


def _rank_blocks_from_recv_delta(stores, recv_before, nb0: int, block_size: int, k: int) -> list[int]:
    """Rank aggregated blocks [0..nb0-1] by total received attention mass delta across ALL layers."""
    import torch

    if nb0 <= 0 or not stores:
        return []
    total_block_mass = torch.zeros(nb0, dtype=torch.float32)
    end_tok = nb0 * block_size
    for s, before in zip(stores, recv_before):
        delta = (s.recv[:, :end_tok].float() - before[:, :end_tok].float()).clamp_min(0.0)
        # Sum across KV heads and tokens within each block; normalize per layer so no single layer dominates.
        per_block = delta.sum(dim=0).view(nb0, block_size).sum(dim=1).cpu()
        s_sum = float(per_block.sum())
        if s_sum > 0.0:
            per_block = per_block / s_sum
        total_block_mass += per_block

    top_k = min(k, nb0)
    vals, idxs = torch.topk(total_block_mass, k=top_k)
    return [int(i) for v, i in zip(vals.tolist(), idxs.tolist()) if v > 0.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--erkv", required=True, help="Path to m2g-ai/exact-recall-kv repo")
    ap.add_argument("--model", required=True, help="Model key in exact-recall-kv or HF model id/path")
    ap.add_argument("--data", default="", help="Dataset dir (default: <erkv>/data/test)")
    ap.add_argument("--docs", default="test-en-16000-0,test-en-16000-1", help="Comma-separated doc IDs")
    ap.add_argument("--cfg", default="B64m4k8W256a1u", help="Compressed KV config name")
    ap.add_argument("--budget-k", type=int, default=16, help="Max blocks pinned in Pass 2")
    ap.add_argument("--variants", default="plain,rand_reload,attn_reload,lex_reload,hybrid_reload,gold_all")
    ap.add_argument("--maxq", type=int, default=0, help="Limit questions per doc for quick smoke tests")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/sr_run")
    ap.add_argument("--device", default="", help="cuda | mps | xpu | cpu")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--empty-think", action="store_true", help="Required for Qwen3/3.5 checkpoints passed by path")
    args = ap.parse_args()

    import torch

    erkv_abs = os.path.abspath(args.erkv)
    if erkv_abs not in sys.path:
        sys.path.insert(0, erkv_abs)

    from baselines import device as DV
    from baselines.configs import NO_THINK_SUFFIX_MODELS, get_cfg, model_path
    from baselines.core import Runner, load_model
    from baselines.store import make_store_fn
    from bench import data as D, probes as PB

    dev = DV.resolve(args.device)
    dt = DV.DTYPES[args.dtype]
    data_dir = args.data or os.path.join(erkv_abs, "data", "test")
    think = args.empty_think or args.model in NO_THINK_SUFFIX_MODELS
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)

    mpath = model_path(args.model) if args.model in ("q35", "q3vl", "llama31", "q352") else args.model
    if not os.path.exists(mpath) and "/" in mpath:
        from huggingface_hub import snapshot_download

        local_dir = os.path.join("models", mpath.replace("/", "__"))
        if not os.path.isfile(os.path.join(local_dir, "config.json")):
            log(f"Downloading Hugging Face model {mpath} -> {local_dir} ...")
            os.makedirs(local_dir, exist_ok=True)
            snapshot_download(repo_id=mpath, local_dir=local_dir)
        mpath = local_dir
    tok, model = load_model(mpath, device=dev, dtype=dt)
    r = Runner(model, tok, device=dev, dtype=dt)
    eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)}
    log(f"Loaded model {mpath} on {dev} ({args.dtype})")

    want = [x.strip() for x in args.docs.split(",") if x.strip()]
    lengths = sorted({int(x.split("-")[2]) for x in want})
    flavors = tuple(sorted({x.split("-")[1] for x in want}))
    docs = [d for d in D.get_docs(tok, "test", lengths=lengths, flavors=flavors, data_dir=data_dir) if d["id"] in want]
    assert len(docs) == len(want), f"Expected {want}, found {[d['id'] for d in docs]}"

    cfg = get_cfg(args.cfg)
    assert not cfg.sparse_decode and not cfg.up and cfg.union, "Use dense union cfg (e.g. B64m4k8W256a1u)"
    B, W = cfg.B, cfg.W
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    all_out: dict[str, dict] = {v: {} for v in ["exact"] + variants}
    records: list[dict] = []

    def free():
        r.stores = []
        r.lin = None
        gc.collect()
        DV.empty_cache(dev)

    for doc in docs:
        ids = D.doc_prefix_ids(tok, doc).to(dev)
        n = int(ids.shape[0])
        pre = D._style(PB.prefix_for(doc.get("flavor", "en")))
        enc = tok(pre + doc["text"] + PB.MID, return_offsets_mapping=True, add_special_tokens=False)
        starts = [o[0] for o in enc["offset_mapping"]]
        items = doc["items"][: args.maxq] if args.maxq else doc["items"]
        meta = dict(
            n_tokens=n,
            target=doc["target"],
            flavor=doc.get("flavor", "en"),
            rec_pos=D.record_token_pos(tok, doc),
            rec_char=doc["rec_char"],
            n_chars=doc["n_chars"],
        )

        # ---- 1. Exact baseline ----
        free()
        r.reset(make_store_fn(get_cfg("exact")), n + 700)
        tp0 = time.time()
        r.prefill(ids, chunk=256)
        exact_prefill_s = time.time() - tp0
        snap = r.snapshot()
        exact_items = []
        for it in items:
            r.restore(snap)
            lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=min(256, W))
            txt = tok.decode(r.generate(lg, it["max_new"], eos), skip_special_tokens=True)
            ok, det = PB.score(it, txt)
            exact_items.append(
                dict(type=it["type"], ok=bool(ok), det=det, out=txt, q=it["q"], ans=it.get("ans"), rows=it.get("rows"), tags=it["tags"])
            )
        all_out["exact"][doc["id"]] = dict(meta, prefill_s=exact_prefill_s, items=exact_items)
        log(f"{doc['id']} exact: {sum(x['ok'] for x in exact_items)}/{len(exact_items)}")

        # ---- 2. Compressed read (single prefill shared across all Pass-1/Pass-2 variants) ----
        snap = None
        free()
        r.reset(make_store_fn(cfg), n + 700)
        tp0 = time.time()
        r.prefill(ids, chunk=min(256, W))
        comp_prefill_s = time.time() - tp0
        snap = r.snapshot()
        nb0 = max(0, (n + 1 - W) // B)
        log(f"{doc['id']} compressed read ({cfg.label}): {comp_prefill_s:.1f}s, {nb0} aggregated blocks")

        # Build CPU lexical block index over aggregated blocks
        block_texts = _block_texts_from_tokens(tok, ids, B, nb0)
        lex_index = BlockLexicalIndex(block_texts) if nb0 > 0 else None

        # ---- 3. Pass 1: run plain compressed answer + capture attention delta + uncertainty signals ----
        p1_cache = []
        plain_items = []
        for qi, it in enumerate(items):
            r.restore(snap)
            recv_before = _snapshot_recv(r.stores)
            lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=min(256, W))
            txt, sig = _generate_with_signals(r, tok, lg, it["max_new"], eos)
            ok, det = PB.score(it, txt)
            attn_blocks = _rank_blocks_from_recv_delta(r.stores, recv_before, nb0, B, args.budget_k)
            lex_blocks = (
                lex_index.top_k(it["q"], k=args.budget_k, draft_answer=txt, expand_neighbors=1)
                if lex_index is not None
                else []
            )
            hybrid_blocks = _merge_ranked(attn_blocks, lex_blocks, args.budget_k)
            gb = _gold_blocks(doc, it, len(pre), starts, B)
            gagg = [b for b in gb if b < nb0]
            rng = random.Random(args.seed + qi * 31)
            non_gold = [b for b in range(nb0) if b not in gb]
            rand_blocks = sorted(rng.sample(non_gold, min(args.budget_k, len(non_gold)))) if non_gold else []

            plain_items.append(
                dict(type=it["type"], ok=bool(ok), det=det, out=txt, q=it["q"], ans=it.get("ans"), rows=it.get("rows"), tags=it["tags"])
            )
            p1_cache.append(
                dict(
                    qi=qi,
                    plain_ok=bool(ok),
                    plain_out=txt,
                    sig=sig,
                    gold_agg=gagg,
                    gold_all=gb,
                    attn_blocks=attn_blocks,
                    lex_blocks=lex_blocks,
                    hybrid_blocks=hybrid_blocks,
                    rand_blocks=rand_blocks,
                )
            )
        if "plain" in variants:
            all_out["plain"][doc["id"]] = dict(meta, prefill_s=comp_prefill_s, items=plain_items)
        log(f"{doc['id']} plain (Pass 1): {sum(x['ok'] for x in plain_items)}/{len(plain_items)}")

        # ---- 4. Pass 2: selective reload variants (ALL compressed layers pinned) ----
        variant_results = {"plain": plain_items}
        for v in variants:
            if v == "plain":
                continue
            v_items = []
            for qi, it in enumerate(items):
                pc = p1_cache[qi]
                force = {
                    "rand_reload": pc["rand_blocks"],
                    "attn_reload": pc["attn_blocks"],
                    "lex_reload": pc["lex_blocks"],
                    "hybrid_reload": pc["hybrid_blocks"],
                    "gold_all": pc["gold_all"],
                }[v]
                r.restore(snap)
                ft = torch.tensor(force, dtype=torch.long, device=dev) if force else None
                for s in r.stores:
                    s.fstat = [0, 0]
                    s.force_open = ft
                lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=min(256, W))
                txt = tok.decode(r.generate(lg, it["max_new"], eos), skip_special_tokens=True)
                ok, det = PB.score(it, txt)
                for s in r.stores:
                    s.force_open = None
                v_items.append(
                    dict(type=it["type"], ok=bool(ok), det=det, out=txt, q=it["q"], ans=it.get("ans"), rows=it.get("rows"), tags=it["tags"])
                )
            all_out[v][doc["id"]] = dict(meta, prefill_s=comp_prefill_s, items=v_items)
            variant_results[v] = v_items
            log(f"{doc['id']} {v}: {sum(x['ok'] for x in v_items)}/{len(v_items)}")

        # Record per-question diagnostics for signal & flip analysis
        for qi, it in enumerate(items):
            pc = p1_cache[qi]
            gset = set(pc["gold_agg"])
            rec = {
                "doc": doc["id"],
                "qi": qi,
                "type": it["type"],
                "exact_ok": exact_items[qi]["ok"],
                "plain_ok": pc["plain_ok"],
                "plain_out": pc["plain_out"],
                "signals": pc["sig"],
                "gold_agg_count": len(gset),
                "attn_hit_all": (gset.issubset(set(pc["attn_blocks"])) if gset else True),
                "lex_hit_all": (gset.issubset(set(pc["lex_blocks"])) if gset else True),
                "hybrid_hit_all": (gset.issubset(set(pc["hybrid_blocks"])) if gset else True),
                "variants": {},
            }
            for v in variants:
                if v == "plain":
                    continue
                vi = variant_results[v][qi]
                rec["variants"][v] = {
                    "ok": vi["ok"],
                    "out": vi["out"],
                    "disagree_with_p1": vi["out"].strip() != pc["plain_out"].strip(),
                }
            records.append(rec)

    # Save scorer-compatible files (compatible with exact-recall-kv/bench/score.py)
    for v, data in all_out.items():
        with open(os.path.join(args.out, f"probe_sr_{v}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    # Compute summary & ground-truth-free silent-error detection AUROC
    summary = compute_summary(records, variants, args.budget_k, args.cfg)
    with open(os.path.join(args.out, "signals_and_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "summary": summary, "records": records}, f, indent=2, ensure_ascii=False)

    log("Done. Summary:")
    print(json.dumps(summary, indent=2))


def compute_summary(records: list[dict], variants: list[str], budget_k: int, cfg_name: str) -> dict:
    n = len(records)
    exact_ok = sum(1 for r in records if r["exact_ok"])
    plain_ok = sum(1 for r in records if r["plain_ok"])

    # Silent-error detection AUROC: label=1 iff exact_ok and not plain_ok (newly wrong under compression)
    labels = [1 if (r["exact_ok"] and not r["plain_ok"]) else 0 for r in records]
    sig_auroc = {
        "neg_min_margin": auroc(labels, [-r["signals"]["min_margin"] for r in records]),
        "max_entropy": auroc(labels, [r["signals"]["max_entropy"] for r in records]),
        "neg_digit_min_margin": auroc(labels, [-r["signals"]["digit_min_margin"] for r in records]),
        "digit_max_entropy": auroc(labels, [r["signals"]["digit_max_entropy"] for r in records]),
        "neg_min_top1_prob": auroc(labels, [-r["signals"]["min_top1_prob"] for r in records]),
    }

    block_recall = {
        "attn_all_gold_found": sum(1 for r in records if r["attn_hit_all"]) / max(1, n),
        "lex_all_gold_found": sum(1 for r in records if r["lex_hit_all"]) / max(1, n),
        "hybrid_all_gold_found": sum(1 for r in records if r["hybrid_hit_all"]) / max(1, n),
    }

    var_stats = {}
    for v in variants:
        if v == "plain":
            continue
        ok = sum(1 for r in records if r["variants"][v]["ok"])
        fixed = sum(1 for r in records if r["exact_ok"] and not r["plain_ok"] and r["variants"][v]["ok"])
        broken = sum(1 for r in records if r["exact_ok"] and r["plain_ok"] and not r["variants"][v]["ok"])
        disagree = [1 if r["variants"][v]["disagree_with_p1"] else 0 for r in records]
        var_stats[v] = {
            "ok": ok,
            "accuracy": round(ok / max(1, n), 4),
            "vs_plain_pts": round(100.0 * (ok - plain_ok) / max(1, n), 2),
            "p1_newly_wrong_fixed": fixed,
            "p1_right_broken": broken,
            "disagree_auroc_for_p1_error": auroc(labels, disagree),
        }

    return {
        "n_questions": n,
        "cfg": cfg_name,
        "budget_k": budget_k,
        "exact_ok": exact_ok,
        "plain_ok": plain_ok,
        "plain_newly_wrong": sum(labels),
        "block_recall": {k: round(v, 4) for k, v in block_recall.items()},
        "signal_auroc_for_newly_wrong": {k: (round(v, 4) if v is not None else None) for k, v in sig_auroc.items()},
        "variants": var_stats,
    }


if __name__ == "__main__":
    main()
