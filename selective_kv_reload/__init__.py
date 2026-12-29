"""Selective full-precision KV block reload and silent-error detection."""

from .retriever import BlockLexicalIndex, chunk_text_by_chars, extract_code_prefixes, tokenize
from .signals import auroc, has_ungrounded_exact_id, summarize_generation_signals, token_uncertainty_from_logits

__all__ = [
    "BlockLexicalIndex",
    "auroc",
    "chunk_text_by_chars",
    "extract_code_prefixes",
    "has_ungrounded_exact_id",
    "summarize_generation_signals",
    "token_uncertainty_from_logits",
    "tokenize",
]
