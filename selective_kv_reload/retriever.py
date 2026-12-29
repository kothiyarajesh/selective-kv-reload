"""Block-level lexical & draft-expanded retriever for selective KV block reload.

CPU-side inverted index over fixed-size document blocks (in chars or token offsets).
Designed to complement attention-guided selective reload when compressed KV attention
drifts onto a distractor record (DS-cross) or drops tail digits (NM).
"""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD_RE = re.compile(r"[A-Za-z0-9_.\-]+|[\u4e00-\u9fff]{2,}|[\u4e00-\u9fff]")
_DIGITS_RE = re.compile(r"\d{4,}")

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "at", "by", "from",
    "with", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "that",
    "this", "these", "those", "which", "who", "whom", "what", "when", "where", "how",
    "why", "only", "give", "answer", "document", "following", "list", "one", "per",
    "line", "format", "status", "several", "notices", "different", "values", "value",
    "code", "codes", "name", "city", "budget", "director", "access", "please", "use",
    "using", "exact", "exactly", "same", "order", "mentioned", "given", "found", "based",
    "does", "did", "has", "have", "had", "not", "no", "if", "then", "also", "each",
    "all", "both", "many", "much", "there", "their", "them", "they", "you", "your",
    "final", "confirmed", "most", "recent", "latest", "notice", "report", "brief",
    "write", "return", "output", "just", "number", "numbers", "comma", "separated",
    "newline", "newlines", "corresponding", "associated", "person", "company",
    "headquarters", "located", "work", "works", "worked", "for",
}

_CJK_STOP = {"什麼", "甚麼", "請問", "只回答", "代碼", "代號", "文件", "記錄", "的是", "哪個", "哪些", "列出"}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Extract lowercase Latin/numeric tokens and CJK bigrams/unigrams."""
    out: list[str] = []
    for m in _WORD_RE.finditer(text):
        tok = m.group(0)
        if any("\u4e00" <= ch <= "\u9fff" for ch in tok):
            if drop_stopwords and tok in _CJK_STOP:
                continue
            if len(tok) == 1:
                out.append(tok)
            else:
                # Add overlapping bigrams for CJK substring matching
                for i in range(len(tok) - 1):
                    bg = tok[i : i + 2]
                    if not (drop_stopwords and bg in _CJK_STOP):
                        out.append(bg)
                if len(tok) <= 4:
                    out.append(tok)
        else:
            low = tok.lower().strip("._-")
            if len(low) < 2:
                continue
            if drop_stopwords and low in STOPWORDS:
                continue
            out.append(low)
            # Split compound IDs/versions like 5.4.5 or foo_bar into subtokens
            if any(c in low for c in "._-"):
                for part in re.split(r"[._-]+", low):
                    if len(part) >= 2 and not (drop_stopwords and part in STOPWORDS):
                        out.append(part)
    return out


def extract_code_prefixes(text: str, prefix_len: int = 4) -> list[str]:
    """Extract leading digit prefixes from draft codes to rescue near-miss (NM) errors.

    Example: draft '560216' -> prefix '5602' matches gold '560210' in its block.
    """
    prefixes: list[str] = []
    for m in _DIGITS_RE.finditer(text):
        digits = m.group(0)
        if len(digits) >= prefix_len:
            prefixes.append(digits[:prefix_len])
        if len(digits) >= prefix_len + 1:
            prefixes.append(digits[: prefix_len + 1])
    return prefixes


class BlockLexicalIndex:
    """Lightweight CPU BM25 + rare-term + numeric-prefix index over document blocks."""

    def __init__(self, block_texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.block_texts = block_texts
        self.n_blocks = len(block_texts)
        self.k1 = k1
        self.b = b
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        for txt in block_texts:
            toks = tokenize(txt, drop_stopwords=True)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for t in tf:
                self.df[t] += 1

        self.avg_len = (sum(self.doc_lens) / self.n_blocks) if self.n_blocks else 1.0
        self.idf = {
            t: math.log(1.0 + (self.n_blocks - c + 0.5) / (c + 0.5))
            for t, c in self.df.items()
        }

    def _bm25_scores(self, query_terms: list[str]) -> list[float]:
        scores = [0.0] * self.n_blocks
        if not query_terms:
            return scores
        unique_q = list(dict.fromkeys(query_terms))
        for t in unique_q:
            idf = self.idf.get(t, 0.0)
            if idf <= 0.0:
                continue
            for i in range(self.n_blocks):
                tf = self.doc_tfs[i].get(t, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_lens[i] / self.avg_len)
                scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def score_blocks(
        self,
        question: str,
        draft_answer: str | None = None,
        draft_weight: float = 0.75,
        prefix_bonus: float = 2.0,
        expand_neighbors: int = 1,
    ) -> list[float]:
        """Score every block for a question and optional Pass-1 draft answer."""
        q_terms = tokenize(question, drop_stopwords=True)
        scores = self._bm25_scores(q_terms)

        if draft_answer:
            d_terms = tokenize(draft_answer, drop_stopwords=True)
            d_scores = self._bm25_scores(d_terms)
            for i in range(self.n_blocks):
                scores[i] += draft_weight * d_scores[i]

            prefixes = extract_code_prefixes(draft_answer)
            if prefixes:
                for i, txt in enumerate(self.block_texts):
                    for p in prefixes:
                        if p in txt:
                            scores[i] += prefix_bonus

        if expand_neighbors > 0 and self.n_blocks > 1:
            # Propagate a fraction of a high-scoring block's score to neighbors
            # because planted records can straddle a 64-token block boundary.
            base = list(scores)
            for i, s in enumerate(base):
                if s <= 0.0:
                    continue
                for d in range(1, expand_neighbors + 1):
                    if i - d >= 0:
                        scores[i - d] = max(scores[i - d], 0.45 * s)
                    if i + d < self.n_blocks:
                        scores[i + d] = max(scores[i + d], 0.45 * s)

        return scores

    def top_k(
        self,
        question: str,
        k: int,
        draft_answer: str | None = None,
        draft_weight: float = 0.75,
        prefix_bonus: float = 2.0,
        expand_neighbors: int = 1,
    ) -> list[int]:
        scores = self.score_blocks(
            question,
            draft_answer=draft_answer,
            draft_weight=draft_weight,
            prefix_bonus=prefix_bonus,
            expand_neighbors=expand_neighbors,
        )
        ranked = sorted(range(self.n_blocks), key=lambda i: scores[i], reverse=True)
        return [i for i in ranked[:k] if scores[i] > 0.0]


def chunk_text_by_chars(text: str, chars_per_block: int = 256) -> tuple[list[str], list[tuple[int, int]]]:
    """Approximate 64-token blocks (~256 chars) when a tokenizer is not loaded."""
    blocks = []
    spans = []
    for start in range(0, len(text), chars_per_block):
        end = min(len(text), start + chars_per_block)
        blocks.append(text[start:end])
        spans.append((start, end))
    return blocks, spans
