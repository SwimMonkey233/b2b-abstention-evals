"""Reproducible open-source dense embedding baseline using `BAAI/bge-m3`.

Uses the exact same structured `brand_req` filtering and text fields as `bm25_baseline.py`
for apples-to-apples lexical vs. dense comparison, and optionally exports Top-K candidate
pools for downstream LLM reranking / selective-abstention ablation arms.

Requires optional dependencies: `pip install sentence-transformers torch numpy`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

def _load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_bge_m3(
    dataset_dir: Path,
    out_path: Path,
    *,
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 128,
    min_score_oob: float = 0.55,
    min_score_auto: float = 0.85,
    min_margin_auto: float = 0.04,
    save_pools_path: Path | None = None,
    pool_k: int = 20,
) -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_name} on device={device}...", flush=True)
    model = SentenceTransformer(model_name, device=device)

    catalog = _load_jsonl(dataset_dir / "catalog.jsonl")
    queries = _load_jsonl(dataset_dir / "queries.jsonl")

    cat_texts = [f"{it['name']} {it['spec']} {it['category']} {it['unit']}" for it in catalog]
    q_texts = [f"{q['name']} {q['spec']} {q['unit']}" for q in queries]

    print(f"Encoding {len(cat_texts)} catalog SKUs...", flush=True)
    cat_emb = model.encode(
        cat_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    print(f"Encoding {len(q_texts)} queries...", flush=True)
    q_emb = model.encode(
        q_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    by_brand: dict[str, list[int]] = {}
    for idx, it in enumerate(catalog):
        by_brand.setdefault(it["brand_id"], []).append(idx)
    brand_arrays = {b: np.array(idxs, dtype=np.int32) for b, idxs in by_brand.items()}
    all_idx = np.arange(len(catalog), dtype=np.int32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if save_pools_path is not None:
        save_pools_path.parent.mkdir(parents=True, exist_ok=True)

    scores_mat = q_emb @ cat_emb.T  # exact cosine similarity (normalized)

    pool_f = open(save_pools_path, "w", encoding="utf-8") if save_pools_path is not None else None
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            for qi, q in enumerate(queries):
                brand_req = sorted(set(q.get("brand_req") or ()))
                if brand_req:
                    parts = [brand_arrays[b] for b in brand_req if b in brand_arrays]
                    pool_idx = np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)
                else:
                    pool_idx = all_idx

                if len(pool_idx) == 0:
                    pred = {"query_id": q["query_id"], "candidates": [], "decision": "no_match", "selected_id": None}
                    f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                    if pool_f is not None:
                        pool_f.write(json.dumps({"query_id": q["query_id"], "pool": []}, ensure_ascii=False) + "\n")
                    continue

                sub_scores = scores_mat[qi, pool_idx]
                k_take = min(max(10, pool_k), len(pool_idx))
                top_local = np.argpartition(-sub_scores, k_take - 1)[:k_take]
                top_local = top_local[np.argsort(-sub_scores[top_local])]
                ranked_idx = [int(pool_idx[j]) for j in top_local]
                ranked_scores = [float(sub_scores[j]) for j in top_local]

                top10_skus = [catalog[i]["sku_id"] for i in ranked_idx[:10]]
                s1 = ranked_scores[0] if ranked_scores else 0.0
                s2 = ranked_scores[1] if len(ranked_scores) > 1 else 0.0

                if not top10_skus or s1 < min_score_oob:
                    decision, selected = "no_match", None
                elif s1 >= min_score_auto and (s1 - s2) >= min_margin_auto:
                    decision, selected = "auto_accept", top10_skus[0]
                else:
                    decision, selected = "needs_human", None

                pred = {
                    "query_id": q["query_id"],
                    "candidates": top10_skus,
                    "decision": decision,
                    "selected_id": selected,
                }
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")

                if pool_f is not None:
                    pool_rows = [
                        {"sku_id": catalog[i]["sku_id"], "score": round(sc, 4)}
                        for i, sc in zip(ranked_idx[:pool_k], ranked_scores[:pool_k])
                    ]
                    pool_f.write(json.dumps({"query_id": q["query_id"], "pool": pool_rows}, ensure_ascii=False) + "\n")
    finally:
        if pool_f is not None:
            pool_f.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BAAI/bge-m3 dense embedding baseline on b2b-abstention-evals.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("baselines/bge_m3_v1.jsonl"))
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--save-pools", type=Path, default=None, help="Optional JSONL path to export Top-K candidate pools")
    parser.add_argument("--pool-k", type=int, default=20)
    args = parser.parse_args(argv)
    run_bge_m3(
        args.dataset,
        args.out,
        model_name=args.model,
        batch_size=args.batch_size,
        save_pools_path=args.save_pools,
        pool_k=args.pool_k,
    )
    print(f"Wrote bge-m3 predictions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
