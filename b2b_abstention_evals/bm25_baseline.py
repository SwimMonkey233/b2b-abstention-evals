"""Reproducible open-source Chinese BM25 baseline using `jieba` + `rank-bm25`.

Uses structured `brand_req` filtering (never searching anonymous Brand-XX tokens as raw text)
and a simple score/margin threshold to decide between `auto_accept`, `needs_human`, and `no_match`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from b2b_abstention_evals.evaluator import load_jsonl

_SPEC_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    text = (text or "").strip().lower()
    if not text:
        return []
    toks = [t.strip() for t in jieba.lcut(text) if t.strip() and not t.isspace()]
    # Also preserve exact alphanumeric spec chunks (e.g. dn110, 1.6mpa)
    toks.extend(_SPEC_TOKEN_RE.findall(text))
    return toks


def run_bm25(
    dataset_dir: Path,
    out_path: Path,
    *,
    min_score_oob: float = 4.5,
    min_score_auto: float = 11.0,
    min_margin_auto: float = 1.35,
) -> None:
    jieba.setLogLevel(20)
    catalog = load_jsonl(dataset_dir / "catalog.jsonl")
    queries = load_jsonl(dataset_dir / "queries.jsonl")

    # Build global BM25 index + per-brand index slices for clean structured brand filtering
    corpus_tokens = [
        tokenize(f"{it['name']} {it['spec']} {it['category']} {it['unit']}")
        for it in catalog
    ]
    bm25_all = BM25Okapi(corpus_tokens)

    by_brand: dict[str, list[int]] = {}
    for idx, it in enumerate(catalog):
        by_brand.setdefault(it["brand_id"], []).append(idx)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for q in queries:
            q_toks = tokenize(f"{q['name']} {q['spec']} {q['unit']}")
            scores = bm25_all.get_scores(q_toks)
            brand_req = set(q.get("brand_req") or ())
            if brand_req:
                pool_idx = [i for b in brand_req for i in by_brand.get(b, ())]
            else:
                pool_idx = list(range(len(catalog)))

            if not pool_idx:
                pred = {"query_id": q["query_id"], "candidates": [], "decision": "no_match", "selected_id": None}
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                continue

            ranked = sorted(pool_idx, key=lambda i: float(scores[i]), reverse=True)[:10]
            top_scores = [float(scores[i]) for i in ranked]
            top_skus = [catalog[i]["sku_id"] for i in ranked if float(scores[i]) > 0.0]

            s1 = top_scores[0] if top_scores else 0.0
            s2 = top_scores[1] if len(top_scores) > 1 else 0.0
            if not top_skus or s1 < min_score_oob:
                decision, selected = "no_match", None
            elif s1 >= min_score_auto and (s2 <= 0.0 or (s1 / max(s2, 1e-6)) >= min_margin_auto):
                decision, selected = "auto_accept", top_skus[0]
            else:
                decision, selected = "needs_human", None

            pred = {
                "query_id": q["query_id"],
                "candidates": top_skus,
                "decision": decision,
                "selected_id": selected,
            }
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run jieba + rank-bm25 baseline on b2b-abstention-evals.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("baselines/bm25_jieba_v1.jsonl"))
    args = parser.parse_args(argv)
    run_bm25(args.dataset, args.out)
    print(f"Wrote BM25 predictions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
