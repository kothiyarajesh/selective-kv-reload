"""Scientific innovation experiments on top of m2g-ai/exact-recall-kv.

Tests THREE concrete, low-memory / fast-answer architectural ideas:

1. Asymmetric K/V Precision (`--exp asym_kv`):
   In attention, Q.K^T controls routing/selection (DS errors) while V carries copied
   values (NM errors). Compares:
     - exact     : bf16 K, bf16 V
     - q8g32     : int8 K, int8 V
     - q4g32     : int4 K, int4 V
     - q8k_q4v   : int8 K, int4 V  (higher-precision routing, compressed payload)
     - q4k_q8v   : int4 K, int8 V  (inverse control)
     - fpk_q4v   : bf16 K, int4 V  (exact routing, compressed payload)
     - q4k_fpv   : int4 K, bf16 V  (compressed routing, exact payload)

2. Question-Agnostic Salience-Protected Compression (`--exp salience_pin`):
   Unlike SnapKV (which cheats by seeing the question before evicting), protects a tiny
   fraction (default 5%) of blocks with the highest intrinsic information density (rare
   digits/IDs/capitalized anchors) in FULL precision across ALL layers while compressing
   the rest at ultra-aggressive 5% (`B64m2k4W256a1u`). Works for multi-turn queries in a
   SINGLE pass with 0% Pass-2 latency!

3. Retrieval-Layer Selective Reload (`--exp layer_reload`):
   Compares pinning the selected blocks in:
     - all_layers (8/8 compressed layers — full reload bandwidth)
     - sharp_top4 (4/8 layers with highest Pass-1 attention concentration — 2x less reload!)
     - sharp_top2 (2/8 layers — 4x less reload!)
     - flat_bot4  (4/8 layers with lowest concentration — inverse control)

Usage:
    python -m selective_kv_reload.innovations \
        --erkv ../exact-recall-kv \
        --model Qwen/Qwen3.5-4B \
        --exp both \
        --docs test-en-16000-4,test-en-16000-5 \
        --empty-think --dtype bf16 --out out/innovations
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time

from selective_kv_reload.retriever import BlockLexicalIndex, tokenize
from selective_kv_reload.runner import (
    _block_texts_from_tokens,
    _generate_with_signals,
    _gold_blocks,
    _merge_ranked,
    _rank_blocks_from_recv_delta,
    _snapshot_recv,
)

_ID_RE = re.compile(r"\b\d{4,}\b|\b\d+\.\d+\.\d+\b")
_CAP_ANCHOR_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b")


def score_block_salience(block_texts: list[str]) -> list[float]:
    """Question-agnostic intrinsic salience score per block (for single-pass prefill pinning).

    Rewards rare digits/IDs, version strings, and unique capitalized entity phrases;
    down-weights values that repeat across many blocks (e.g. repetitive log timestamps).
    """
    n = len(block_texts)
    if n == 0:
        return []
    df_id: dict[str, int] = {}
    df_ent: dict[str, int] = {}
    per_ids: list[set[str]] = []
    per_ents: list[set[str]] = []
    for txt in block_texts:
        ids = set(_ID_RE.findall(txt))
        ents = set(_CAP_ANCHOR_RE.findall(txt))
        per_ids.append(ids)
        per_ents.append(ents)
        for x in ids:
            df_id[x] = df_id.get(x, 0) + 1
        for x in ents:
            df_ent[x] = df_ent.get(x, 0) + 1

    scores = []
    for ids, ents in zip(per_ids, per_ents):
        s_id = sum(math.log(1.0 + n / (1.0 + df_id[x])) for x in ids)
        s_ent = sum(0.6 * math.log(1.0 + n / (1.0 + df_ent[x])) for x in ents)
        scores.append(s_id + s_ent)
    return scores


def select_salience_blocks(block_texts: list[str], share: float = 0.05) -> list[int]:
    n = len(block_texts)
    if n == 0 or share <= 0.0:
        return []
    k = max(1, int(round(n * share)))
    scores = score_block_salience(block_texts)
    ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)
    return sorted(i for i in ranked[:k] if scores[i] > 0.0)


def layer_concentration_scores(stores, recv_before, nb0: int, block_size: int) -> list[float]:
    """Measure how peaked/concentrated each layer's Pass-1 attention is (entropy-based).

    Lower normalized entropy => sharper retrieval head => higher concentration score.
    """
    import torch

    end_tok = nb0 * block_size
    conc: list[float] = []
    for s, before in zip(stores, recv_before):
        delta = (s.recv[:, :end_tok].float() - before[:, :end_tok].float()).clamp_min(0.0)
        per_block = delta.sum(dim=0).view(nb0, block_size).sum(dim=1)
        tot = float(per_block.sum())
        if tot <= 1e-12:
            conc.append(0.0)
            continue
        p = per_block / tot
        ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum())
        max_ent = math.log(max(2, nb0))
        conc.append(1.0 - (ent / max_ent))
    return conc


def _make_asym_quant_store_fn(kbits: int, vbits: int):
    """Build a Store factory that quantizes K to `kbits` and V to `vbits` independently.

    bits == 16 keeps full precision (no quantization). bits in (4, 8) uses exact-recall-kv's
    symmetric group-32 quantization (`quant_g32`).
    """
    from baselines.store import KVCfg, Store, quant_g32

    base_cfg = KVCfg(mode="exact", label=f"asym_k{kbits}_v{vbits}")

    def _factory(slot, G, R, hd, nmax, device):
        st = Store(slot, G, R, hd, nmax, device, base_cfg)
        orig_attend = st.attend

        def _asym_attend(q, k, v):
            kq = quant_g32(k, kbits) if kbits in (4, 8) else k
            vq = quant_g32(v, vbits) if vbits in (4, 8) else v
            return orig_attend(q, kq, vq)

        st.attend = _asym_attend
        return st

    return _factory


def run_asym_kv(r, tok, docs, think, eos, dev, out_dir, log):
    from baselines.configs import get_cfg
    from baselines.store import make_store_fn
    from bench import data as D, probes as PB
    import baselines.device as DV

    schemes = [
        ("exact", None),
        ("q8g32", (8, 8)),
        ("q4g32", (4, 4)),
        ("q8k_q4v", (8, 4)),
        ("q4k_q8v", (4, 8)),
        ("fpk_q4v", (16, 4)),
        ("q4k_fpv", (4, 16)),
    ]
    all_res = {name: {} for name, _ in schemes}
    summary = {}
    for name, kv_bits in schemes:
        t0 = time.time()
        ok_tot = n_tot = 0
        for doc in docs:
            ids = D.doc_prefix_ids(tok, doc).to(dev)
            n = int(ids.shape[0])
            r.stores = []
            r.lin = None
            gc.collect()
            DV.empty_cache(dev)
            if kv_bits is None:
                r.reset(make_store_fn(get_cfg("exact")), n + 700)
            else:
                r.reset(_make_asym_quant_store_fn(*kv_bits), n + 700)
            r.prefill(ids, chunk=256)
            snap = r.snapshot()
            items = []
            for it in doc["items"]:
                r.restore(snap)
                lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=256)
                txt = tok.decode(r.generate(lg, it["max_new"], eos), skip_special_tokens=True)
                ok, det = PB.score(it, txt)
                ok_tot += int(ok)
                n_tot += 1
                items.append(dict(type=it["type"], ok=bool(ok), det=det, out=txt, q=it["q"], ans=it.get("ans"), rows=it.get("rows"), tags=it["tags"]))
            all_res[name][doc["id"]] = dict(
                n_tokens=n, target=doc["target"], flavor=doc.get("flavor", "en"),
                rec_pos=D.record_token_pos(tok, doc), rec_char=doc["rec_char"], n_chars=doc["n_chars"],
                prefill_s=time.time() - t0, items=items,
            )
        bits_lbl = "16/16" if kv_bits is None else f"{kv_bits[0]}/{kv_bits[1]}"
        avg_bits = 16.0 if kv_bits is None else (kv_bits[0] + kv_bits[1]) / 2.0
        summary[name] = {
            "k_v_bits": bits_lbl,
            "avg_kv_bits": avg_bits,
            "ok": ok_tot,
            "total": n_tot,
            "accuracy": round(ok_tot / max(1, n_tot), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        log(f"asym_kv {name:10s} (K/V={bits_lbl}, avg={avg_bits:.1f}b): {ok_tot}/{n_tot} ({100*ok_tot/max(1,n_tot):.1f}%) in {time.time()-t0:.1f}s")
        with open(os.path.join(out_dir, f"probe_asym_{name}.json"), "w", encoding="utf-8") as f:
            json.dump(all_res[name], f, ensure_ascii=False)

    with open(os.path.join(out_dir, "asym_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_salience_and_layer(r, tok, docs, think, eos, dev, out_dir, cfg_name, pin_share, budget_k, log):
    import torch
    from baselines.configs import get_cfg
    from baselines.store import make_store_fn
    from bench import data as D, probes as PB
    import baselines.device as DV

    cfg = get_cfg(cfg_name)
    B, W = cfg.B, cfg.W
    variants = ["plain", "salience_single_pass", "hybrid_all_layers", "hybrid_sharp_top4", "hybrid_sharp_top2", "hybrid_flat_bot4"]
    stats = {v: {"ok": 0, "total": 0, "fixed": 0, "broken": 0, "pinned_blocks_sum": 0} for v in variants}
    stats["exact"] = {"ok": 0, "total": 0}
    detail = []

    for doc in docs:
        ids = D.doc_prefix_ids(tok, doc).to(dev)
        n = int(ids.shape[0])
        r.stores = []
        r.lin = None
        gc.collect()
        DV.empty_cache(dev)

        # Exact baseline
        r.reset(make_store_fn(get_cfg("exact")), n + 700)
        r.prefill(ids, chunk=256)
        snap = r.snapshot()
        exact_oks = []
        for it in doc["items"]:
            r.restore(snap)
            lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=256)
            txt = tok.decode(r.generate(lg, it["max_new"], eos), skip_special_tokens=True)
            ok, _ = PB.score(it, txt)
            exact_oks.append(bool(ok))
            stats["exact"]["ok"] += int(ok)
            stats["exact"]["total"] += 1
        log(f"{doc['id']} exact: {sum(exact_oks)}/{len(exact_oks)}")

        # Compressed cache read once
        snap = None
        r.stores = []
        r.lin = None
        gc.collect()
        DV.empty_cache(dev)
        r.reset(make_store_fn(cfg), n + 700)
        r.prefill(ids, chunk=min(256, W))
        snap = r.snapshot()
        nb0 = max(0, (n + 1 - W) // B)
        block_texts = _block_texts_from_tokens(tok, ids, B, nb0)
        sal_blocks = select_salience_blocks(block_texts, share=pin_share)
        sal_ft = torch.tensor(sal_blocks, dtype=torch.long, device=dev) if sal_blocks else None
        lex_index = BlockLexicalIndex(block_texts) if nb0 > 0 else None
        log(f"{doc['id']} ({cfg_name}): nb0={nb0}, salience_pinned={len(sal_blocks)} ({100*len(sal_blocks)/max(1,nb0):.1f}%)")

        for qi, it in enumerate(doc["items"]):
            eok = exact_oks[qi]
            # 1. Plain Pass 1 + capture attention concentration per layer
            r.restore(snap)
            recv_before = _snapshot_recv(r.stores)
            lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=min(256, W))
            p1_txt, _ = _generate_with_signals(r, tok, lg, it["max_new"], eos)
            p1_ok, _ = PB.score(it, p1_txt)
            attn_blocks = _rank_blocks_from_recv_delta(r.stores, recv_before, nb0, B, budget_k)
            conc = layer_concentration_scores(r.stores, recv_before, nb0, B)
            order = sorted(range(len(r.stores)), key=lambda i: conc[i], reverse=True)
            lex_blocks = lex_index.top_k(it["q"], k=budget_k, draft_answer=p1_txt, expand_neighbors=1) if lex_index else []
            hyb_blocks = _merge_ranked(attn_blocks, lex_blocks, budget_k)
            hyb_ft = torch.tensor(hyb_blocks, dtype=torch.long, device=dev) if hyb_blocks else None

            def _record(vname, ok, n_pinned):
                st = stats[vname]
                st["ok"] += int(ok)
                st["total"] += 1
                st["pinned_blocks_sum"] += n_pinned
                if eok and not p1_ok and ok:
                    st["fixed"] += 1
                if eok and p1_ok and not ok:
                    st["broken"] += 1

            _record("plain", bool(p1_ok), 0)
            rec = {"doc": doc["id"], "qi": qi, "type": it["type"], "exact_ok": eok, "plain_ok": bool(p1_ok)}

            # 2. Question-agnostic salience single-pass (0% Pass-2 latency!)
            r.restore(snap)
            for s in r.stores:
                s.force_open = sal_ft
            lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=min(256, W))
            txt = tok.decode(r.generate(lg, it["max_new"], eos), skip_special_tokens=True)
            ok, _ = PB.score(it, txt)
            for s in r.stores:
                s.force_open = None
            _record("salience_single_pass", bool(ok), len(sal_blocks))
            rec["salience_single_pass"] = bool(ok)

            # 3. Selective layer reloads for hybrid_blocks
            layer_sets = {
                "hybrid_all_layers": set(range(len(r.stores))),
                "hybrid_sharp_top4": set(order[:4]),
                "hybrid_sharp_top2": set(order[:2]),
                "hybrid_flat_bot4": set(order[-4:]),
            }
            for vname, slots in layer_sets.items():
                r.restore(snap)
                for s in r.stores:
                    s.force_open = hyb_ft if s.slot in slots else None
                lg = r.prefill(D.question_ids(tok, it, think=think).to(dev), chunk=min(256, W))
                txt = tok.decode(r.generate(lg, it["max_new"], eos), skip_special_tokens=True)
                ok, _ = PB.score(it, txt)
                for s in r.stores:
                    s.force_open = None
                _record(vname, bool(ok), len(hyb_blocks) * len(slots))
                rec[vname] = bool(ok)
            detail.append(rec)

    for v in variants:
        st = stats[v]
        st["accuracy"] = round(st["ok"] / max(1, st["total"]), 4)
        st["avg_pinned_blocks"] = round(st["pinned_blocks_sum"] / max(1, st["total"]), 1)
    stats["exact"]["accuracy"] = round(stats["exact"]["ok"] / max(1, stats["exact"]["total"]), 4)

    out = {"cfg": cfg_name, "pin_share": pin_share, "budget_k": budget_k, "stats": stats, "detail": detail}
    with open(os.path.join(out_dir, "salience_layer_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--erkv", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--exp", choices=["asym_kv", "salience_layer", "both"], default="both")
    ap.add_argument("--docs", default="test-en-16000-4,test-en-16000-5")
    ap.add_argument("--cfg", default="B64m2k4W256a1u")
    ap.add_argument("--pin-share", type=float, default=0.05)
    ap.add_argument("--budget-k", type=int, default=16)
    ap.add_argument("--empty-think", action="store_true")
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--out", default="results/innovations")
    args = ap.parse_args()

    erkv_abs = os.path.abspath(args.erkv)
    if erkv_abs not in sys.path:
        sys.path.insert(0, erkv_abs)
    from baselines import device as DV
    from baselines.core import Runner, load_model
    from bench import data as D

    dev = DV.resolve(args.device)
    dt = DV.DTYPES[args.dtype]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)

    tok, model = load_model(args.model, device=dev, dtype=dt)
    r = Runner(model, tok, device=dev, dtype=dt)
    eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)}
    log(f"Loaded {args.model} on {dev} ({args.dtype})")

    want = [x.strip() for x in args.docs.split(",") if x.strip()]
    lengths = sorted({int(x.split("-")[2]) for x in want})
    flavors = tuple(sorted({x.split("-")[1] for x in want}))
    data_dir = os.path.join(erkv_abs, "data", "test")
    docs = [d for d in D.get_docs(tok, "test", lengths=lengths, flavors=flavors, data_dir=data_dir) if d["id"] in want]

    if args.exp in ("asym_kv", "both"):
        log("=== EXPERIMENT: Asymmetric K/V Precision ===")
        res = run_asym_kv(r, tok, docs, args.empty_think, eos, dev, args.out, log)
        print(json.dumps(res, indent=2), flush=True)

    if args.exp in ("salience_layer", "both"):
        log(f"=== EXPERIMENT: Salience Pinning + Selective Layer Reload ({args.cfg}) ===")
        res = run_salience_and_layer(r, tok, docs, args.empty_think, eos, dev, args.out, args.cfg, args.pin_share, args.budget_k, log)
        print(json.dumps(res["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
