from selective_kv_reload.runner import _merge_ranked
from selective_kv_reload.signals import (
    auroc,
    extract_id_tokens,
    has_ungrounded_exact_id,
    summarize_generation_signals,
    token_uncertainty_from_logits,
)


def test_merge_ranked_preserves_order_and_budget():
    assert _merge_ranked([1, 2, 3], [2, 4, 5], k=4) == [1, 2, 4, 3]


def test_exact_id_copy_verify_gate():
    id_set = extract_id_tokens("Access code 560210 and release 5.4.5 confirmed.")
    assert not has_ungrounded_exact_id(id_set, "560210")
    assert has_ungrounded_exact_id(id_set, "560216")  # near-miss digit flip
    assert has_ungrounded_exact_id(id_set, "56021")   # truncated digit
    assert has_ungrounded_exact_id(id_set, "5.4.11")  # wrong version


def test_signals_and_auroc():
    confident = token_uncertainty_from_logits([10.0, 1.0, 0.0])
    uncertain = token_uncertainty_from_logits([2.0, 1.9, 1.8])
    assert confident["margin"] > uncertain["margin"]
    assert confident["entropy"] < uncertain["entropy"]

    summary = summarize_generation_signals([confident, uncertain], ["5", "6"])
    assert summary["min_margin"] == uncertain["margin"]
    assert summary["digit_max_entropy"] == uncertain["entropy"]

    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 0], [0.1, 0.2]) is None
