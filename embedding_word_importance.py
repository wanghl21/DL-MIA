import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


_WORD_BOUNDARY = r"(?<![A-Za-z0-9_]){w}(?![A-Za-z0-9_])"


def find_first_word_span(text: str, word: str, ignore_case: bool = True) -> Optional[Tuple[int, int]]:
    if not word:
        return None
    escaped = re.escape(word)
    pattern = _WORD_BOUNDARY.format(w=escaped)
    flags = re.IGNORECASE if ignore_case else 0
    m = re.search(pattern, text, flags=flags)
    if not m:
        return None
    return (m.start(), m.end())


def compute_token_importance(
    text: str,
    hf_tokenizer,
    hf_model,
    device: str,
) -> Tuple[List[float], List[Tuple[int, int]], List[int]]:
    """Return (token_importance, offsets, input_ids) for a single text.

    token_importance: length seq_len, python floats
    offsets: list of (start,end) char offsets, aligned to tokens
    input_ids: list of token ids, aligned to tokens
    """

    enc = hf_tokenizer(text, return_tensors="pt", return_offsets_mapping=True, truncation=True)
    if "offset_mapping" not in enc:
        raise RuntimeError(
            "Tokenizer did not return offset_mapping. Ensure you are using a fast tokenizer."
        )

    offset_mapping = enc["offset_mapping"][0].tolist()  # (seq, 2)
    input_ids = enc["input_ids"][0].tolist()

    enc = {k: v.to(device) for k, v in enc.items() if k != "offset_mapping"}
    with torch.no_grad():
        out = hf_model(**enc)
    attentions = out.attentions  # list of [batch, heads, seq, seq]
    if attentions is None:
        raise RuntimeError("Model did not return attentions. Ensure output_attentions=True.")

    # Average heads then layers
    attn_per_layer = [attn.mean(dim=1) for attn in attentions]  # [batch, seq, seq]
    attn_mean = torch.stack(attn_per_layer).mean(dim=0)  # [batch, seq, seq]

    # PageRank over the attention graph:
    # Edge i -> j has weight attn[i, j] (token i attends to token j).
    # A token attended by important tokens becomes more important.
    token_importance = pagerank_importance_from_attention(attn_mean[0])  # [seq]
    token_importance = token_importance.float().cpu().tolist()

    return token_importance, [(int(s), int(e)) for s, e in offset_mapping], [int(i) for i in input_ids]


def pagerank_importance_from_attention(
    attn: torch.Tensor,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Compute token importance using PageRank via an existing library (NetworkX).

    We interpret attention as a weighted directed graph: edge i->j has weight
    attn[i,j] (token i attends to token j). PageRank then propagates importance
    so tokens attended by important tokens become more important.
    """

    if attn.dim() != 2 or attn.size(0) != attn.size(1):
        raise ValueError("attn must be a square [seq, seq] matrix")

    n = int(attn.size(0))
    if n == 0:
        return attn.new_zeros((0,), dtype=torch.float32)

    # Move to CPU numpy for NetworkX.
    A = attn.detach().float().clamp(min=0).cpu().numpy()

    # Normalize rows to a stochastic matrix. Handle dangling rows by making them uniform.
    row_sums = A.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.divide(A, row_sums, out=np.zeros_like(A), where=(row_sums != 0))
    dangling = (row_sums.reshape(-1) == 0)
    if np.any(dangling):
        P[dangling, :] = 1.0 / float(n)

    G = nx.from_numpy_array(P, create_using=nx.DiGraph)
    pr = nx.pagerank(G, alpha=float(damping), max_iter=int(max_iter), tol=float(tol), weight="weight")

    scores = np.asarray([pr[i] for i in range(n)], dtype=np.float32)
    return torch.from_numpy(scores).to(attn.device)


def nltk_token_spans(text: str) -> List[Tuple[int, int]]:
    """Return character spans aligned to `nltk.tokenize.word_tokenize` tokens.

    Important: The input `perturb.index` is generated with `word_tokenize` in this
    codebase, so we must use the same tokenization here.

    Since `word_tokenize` doesn't provide offsets, we recover spans by scanning
    the original text from left to right.
    """

    from nltk.tokenize import word_tokenize

    tokens = word_tokenize(text)
    return _align_tokens_to_text_spans(text, tokens)


def _align_tokens_to_text_spans(text: str, tokens: List[str]) -> List[Tuple[int, int]]:
    """Best-effort alignment of tokens back to text as character spans.

    This is a deterministic left-to-right scan. It mainly exists to make
    `word_tokenize` indices usable for span extraction.
    """

    def _candidates(tok: str) -> List[str]:
        # NLTK's Treebank tokenization often yields `` and '' for quotes.
        if tok in ("``", "''"):
            return ["\"", "“", "”", "‘", "’", tok]
        return [tok]

    spans: List[Tuple[int, int]] = []
    pos = 0
    n = len(text)

    for tok in tokens:
        while pos < n and text[pos].isspace():
            pos += 1

        best_start: Optional[int] = None
        best_end: Optional[int] = None

        # Prefer exact match at current position.
        for cand in _candidates(tok):
            if cand and text.startswith(cand, pos):
                best_start = pos
                best_end = pos + len(cand)
                break

        # Otherwise, find the earliest occurrence after current position.
        if best_start is None:
            for cand in _candidates(tok):
                if not cand:
                    continue
                idx = text.find(cand, pos)
                if idx == -1:
                    continue
                if best_start is None or idx < best_start:
                    best_start = idx
                    best_end = idx + len(cand)

        if best_start is None or best_end is None:
            # If we can't align, emit an empty span at current position.
            spans.append((pos, pos))
            continue

        spans.append((int(best_start), int(best_end)))
        pos = best_end

    return spans


def nltk_span_for_item(
    text: str,
    spans: List[Tuple[int, int]],
    item: "PerturbItem",
    fallback_ignore_case: bool,
) -> Optional[Tuple[int, int]]:
    """Resolve a perturb item to a character span using NLTK tokenization.

    Span is derived from [index, index+span_len) over NLTK token spans.
    If the index range is invalid, fall back to first regex match of `orig`.
    """

    if item.span_len <= 0:
        span_len = 1
    else:
        span_len = item.span_len

    start_i = item.index
    end_i = item.index + span_len - 1
    if 0 <= start_i < len(spans) and 0 <= end_i < len(spans) and start_i <= end_i:
        s = spans[start_i][0]
        e = spans[end_i][1]
        if s < e:
            return (s, e)

    return find_first_word_span(text, item.orig, ignore_case=fallback_ignore_case)


def score_perturb_items(
    text: str,
    items: List["PerturbItem"],
    spans: List[Tuple[int, int]],
    token_importance: List[float],
    offsets: List[Tuple[int, int]],
    input_ids: List[int],
    fallback_ignore_case: bool,
) -> List[Dict[str, Any]]:
    scored: List[Dict[str, Any]] = []
    for it in items:
        span = nltk_span_for_item(text=text, spans=spans, item=it, fallback_ignore_case=fallback_ignore_case)

        score = 0.0
        if span is not None:
            score = sum_importance_over_span(
                token_importance=token_importance,
                offsets=offsets,
                input_ids=input_ids,
                span=span,
            )

        scored.append(
            {
                "index": it.index,
                "span_len": it.span_len,
                "orig": it.orig,
                "pos": it.pos,
                "importance": float(score),
            }
        )
    return scored


def sum_importance_over_span(
    token_importance: List[float],
    offsets: List[Tuple[int, int]],
    input_ids: List[int],
    span: Tuple[int, int],
) -> float:
    start, end = span
    if start >= end:
        raise ValueError("Invalid span with start >= end")

    token_indices = _min_covering_token_indices(
        offsets=offsets,
        input_ids=input_ids,
        span=(start, end),
    )
    if not token_indices:
        return 0.0

    kept_scores = [float(token_importance[i]) for i in token_indices]
    if not kept_scores:
        return 0.0
    return float(sum(kept_scores) / len(kept_scores))


def _min_covering_token_indices(
    offsets: List[Tuple[int, int]],
    input_ids: List[int],
    span: Tuple[int, int],
) -> List[int]:
    """Pick a minimal set of token indices whose offset intervals fully cover `span`.

    Uses a greedy minimum-interval-cover strategy over HF fast-tokenizer offsets.
    If full coverage is impossible (e.g. truncation), falls back to all overlapping
    tokens.
    """

    start, end = span
    if start >= end:
        return []

    intervals: List[Tuple[int, int, int]] = []  # (s, e, idx)
    for idx, ((s, e), _tok_id) in enumerate(zip(offsets, input_ids)):
        if e <= s:
            continue
        if s < end and e > start:
            intervals.append((int(s), int(e), int(idx)))

    if not intervals:
        return []

    intervals.sort(key=lambda x: (x[0], -x[1]))

    chosen: List[int] = []
    cur = start
    pos = 0
    best_end = cur
    best_idx: Optional[int] = None

    while cur < end:
        progressed = False
        while pos < len(intervals) and intervals[pos][0] <= cur:
            s, e, idx = intervals[pos]
            if e > best_end:
                best_end = e
                best_idx = idx
            pos += 1
            progressed = True

        if best_idx is None or best_end <= cur:
            # Can't extend coverage.
            chosen = []
            break

        chosen.append(best_idx)
        cur = best_end
        best_idx = None

        # Do not reset pos; continue scanning remaining intervals.

        # If we didn't consume any interval with s <= cur, we still might be stuck.
        if not progressed and cur < end:
            # Try to advance by consuming intervals that start at current point.
            continue

    # If full cover failed, fall back to all overlapping intervals.
    if not chosen or cur < end:
        chosen = [idx for _, _, idx in intervals]

    # Preserve original token order and de-dup.
    chosen = sorted(set(chosen))
    return chosen


@dataclass(frozen=True)
class PerturbItem:
    index: int
    span_len: int
    orig: str
    pos: Optional[str]


def parse_perturb_items(record: Dict[str, Any]) -> List[PerturbItem]:
    perturb = record.get("perturb")
    if not isinstance(perturb, list):
        return []

    items: List[PerturbItem] = []
    for it in perturb:
        if not isinstance(it, dict):
            continue
        idx = it.get("index")
        span_len = it.get("span_len", 1)
        orig = it.get("orig")
        pos = it.get("pos")
        if isinstance(idx, int) and isinstance(orig, str):
            sl = span_len if isinstance(span_len, int) else 1
            items.append(
                PerturbItem(index=idx, span_len=int(sl), orig=orig, pos=pos if isinstance(pos, str) else None)
            )
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input JSONL file path")
    ap.add_argument("--output", required=True, help="Output JSONL file path")
    ap.add_argument("--model", required=True, help="Embedding model name")
    ap.add_argument("--device", default=None, help="e.g. cuda, cpu. Default: SentenceTransformer decides")
    ap.add_argument(
        "--top_k",
        type=int,
        default=-1,
        help="Keep top-k most important perturb items. Default -1 keeps all.",
    )
    ap.add_argument(
        "--fallback_ignore_case",
        action="store_true",
        help="When word index is invalid, locate first orig match ignoring case.",
    )
    ap.add_argument(
        "--write_all_scores",
        action="store_true",
        help="Also write `perturb_importance_all` with scores for every perturb item.",
    )
    args = ap.parse_args()

    if args.top_k == 0 or args.top_k < -1:
        raise SystemExit("--top_k must be -1 or >= 1")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    hf_tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    hf_model = AutoModel.from_pretrained(
        args.model,
        output_attentions=True,
        torch_dtype=(torch.float16 if device.startswith("cuda") else None),
    ).to(device)
    hf_model.eval()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as writer:
        for rec in tqdm(read_jsonl(args.input), desc="rows"):
            text = rec.get("text", "") if isinstance(rec.get("text"), str) else ""
            perturb_raw = rec.get("perturb")
            if not isinstance(perturb_raw, list):
                raise RuntimeError("Input record missing 'perturb' list field.")

            items = parse_perturb_items({"perturb": perturb_raw})

            # Compute per-token importance once for this text
            token_importance, offsets, input_ids = compute_token_importance(
                text=text,
                hf_tokenizer=hf_tokenizer,
                hf_model=hf_model,
                device=device,
            )

            spans = nltk_token_spans(text)

            if not items:
                writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            scored = score_perturb_items(
                text=text,
                items=items,
                spans=spans,
                token_importance=token_importance,
                offsets=offsets,
                input_ids=input_ids,
                fallback_ignore_case=bool(args.fallback_ignore_case),
            )

            # Attach importance back to the original perturb dicts (preserve schema).
            # We map by position: parse_perturb_items keeps the original order.
            updated_perturb: List[Dict[str, Any]] = []
            for raw_it, score_it in zip(perturb_raw, scored):
                if not isinstance(raw_it, dict):
                    continue
                raw_copy = dict(raw_it)
                raw_copy["importance"] = float(score_it["importance"])
                updated_perturb.append(raw_copy)

            # Optionally keep only top-k (by importance), but preserve original relative order.
            if args.top_k != -1 and args.top_k < len(updated_perturb):
                ranked = sorted(
                    range(len(updated_perturb)),
                    key=lambda i: float(updated_perturb[i]["importance"]),
                    reverse=True,
                )
                keep = set(ranked[: args.top_k])
                updated_perturb = [p for i, p in enumerate(updated_perturb) if i in keep]

            out = dict(rec)
            out["perturb"] = updated_perturb
            if args.write_all_scores:
                out["perturb_importance_all"] = sorted(
                    [
                        {
                            "index": d["index"],
                            "span_len": d.get("span_len", 1),
                            "orig": d["orig"],
                            "pos": d["pos"],
                            "importance": d["importance"],
                        }
                        for d in scored
                    ],
                    key=lambda d: float(d['importance']),
                    reverse=True,
                )

            writer.write(json.dumps(out, ensure_ascii=False) + "\n")



if __name__ == "__main__":
    main()
