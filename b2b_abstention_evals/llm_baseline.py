"""Reproducible LLM reranking & selective-abstention baseline runner.

Supports controlled A/B ablations on `b2b-abstention-evals`:
- Arm 1: BM25 Top-20 + vanilla LLM prompt (weak lexical recall floor)
- Arm 2: Dense Embedding (bge-m3) Top-20 + vanilla LLM prompt (fair recall, no Skill)
- Arm 3: Dense Embedding (bge-m3) Top-20 + LLM + Part 1 of `b2b-quoting-fde/SKILL.md`

Uses Python stdlib HTTP (`urllib.request` + OpenAI-compatible `/chat/completions`) so no
extra SDK dependency is needed. Supports checkpoint/resume and logs exact token usage.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from b2b_abstention_evals.bm25_baseline import tokenize
from b2b_abstention_evals.evaluator import VALID_DECISIONS, load_jsonl

VANILLA_SYSTEM_PROMPT = """You are a B2B industrial piping quotation assistant.
Given one customer inquiry line and up to 20 candidate SKUs retrieved from the company's catalog, pick the top matching SKUs (up to 10, ranked best-first) and choose one decision:
- "auto_accept": a single candidate clearly matches the customer inquiry; set "selected_id" to that sku_id (must also appear in "candidates").
- "needs_human": multiple candidates could fit or the inquiry is ambiguous; set "selected_id" to null.
- "no_match": none of the candidates match the inquiry; set "selected_id" to null.

Return ONLY a valid JSON object matching this schema:
{"decision": "auto_accept|needs_human|no_match", "selected_id": "sku-XXXXX or null", "candidates": ["sku-XXXXX", ...]}"""


def extract_skill_part1(skill_path: Path) -> str:
    """Extract Core Premise + Part 1 (Runtime Quotation Safety Protocol) from SKILL.md."""
    text = skill_path.read_text(encoding="utf-8")
    # Strip YAML frontmatter
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2].strip()
    # Cut before Part 2 (Build-Time FDE Engineering Guardrails)
    marker = "## Part 2:"
    if marker in text:
        text = text.split(marker, 1)[0].strip()
    return (
        text
        + "\n\nRespond ONLY with a valid JSON object with keys: "
        + '{"decision": "auto_accept|needs_human|no_match", "selected_id": "sku-XXXXX or null", '
        + '"candidates": ["sku-XXXXX", ...], "missing_or_conflict": "short reason or empty string"}. '
        + "Every sku_id in candidates and selected_id MUST come verbatim from the provided candidate list."
    )


def build_bm25_pools(dataset_dir: Path, pool_k: int = 20) -> dict[str, list[str]]:
    import jieba
    from rank_bm25 import BM25Okapi

    jieba.setLogLevel(20)
    catalog = load_jsonl(dataset_dir / "catalog.jsonl")
    queries = load_jsonl(dataset_dir / "queries.jsonl")

    corpus_tokens = [
        tokenize(f"{it['name']} {it['spec']} {it['category']} {it['unit']}")
        for it in catalog
    ]
    bm25_all = BM25Okapi(corpus_tokens)
    by_brand: dict[str, list[int]] = {}
    for idx, it in enumerate(catalog):
        by_brand.setdefault(it["brand_id"], []).append(idx)

    pools: dict[str, list[str]] = {}
    for q in queries:
        q_toks = tokenize(f"{q['name']} {q['spec']} {q['unit']}")
        scores = bm25_all.get_scores(q_toks)
        brand_req = set(q.get("brand_req") or ())
        if brand_req:
            pool_idx = [i for b in brand_req for i in by_brand.get(b, ())]
        else:
            pool_idx = list(range(len(catalog)))
        ranked = sorted(pool_idx, key=lambda i: float(scores[i]), reverse=True)[:pool_k]
        pools[q["query_id"]] = [catalog[i]["sku_id"] for i in ranked if float(scores[i]) > 0.0]
    return pools


def load_pools_jsonl(pools_path: Path, pool_k: int = 20) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = {}
    for row in load_jsonl(pools_path):
        items = row.get("pool") or []
        skus = [x["sku_id"] if isinstance(x, dict) else str(x) for x in items[:pool_k]]
        pools[row["query_id"]] = skus
    return pools


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _parse_json_object(raw: str) -> dict[str, Any]:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from model output: {raw[:160]!r}")


def _call_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    ssl_ctx: ssl.SSLContext,
    timeout: int = 60,
    max_retries: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            return _parse_json_object(content), usage
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_err}")


def _format_user_prompt(q: dict[str, Any], pool_skus: list[str], catalog: dict[str, dict[str, Any]]) -> str:
    q_obj = {
        "query_id": q["query_id"],
        "name": q.get("name", ""),
        "spec": q.get("spec", ""),
        "unit": q.get("unit", ""),
        "brand_req": q.get("brand_req") or [],
    }
    cand_lines = []
    for idx, sku_id in enumerate(pool_skus, 1):
        it = catalog[sku_id]
        cand_lines.append(
            f"{idx}. {sku_id} | brand={it['brand_id']} | name={it['name']} | spec={it['spec']} | category={it['category']} | unit={it['unit']}"
        )
    cand_block = "\n".join(cand_lines) if cand_lines else "(empty candidate pool)"
    return f"Customer inquiry:\n{json.dumps(q_obj, ensure_ascii=False)}\n\nRetrieved candidates (Top-{len(pool_skus)}):\n{cand_block}"


def _sanitize_prediction(qid: str, raw_obj: dict[str, Any], pool_skus: list[str]) -> dict[str, Any]:
    pool_set = set(pool_skus)
    raw_cands = raw_obj.get("candidates")
    cleaned_cands: list[str] = []
    seen: set[str] = set()
    if isinstance(raw_cands, list):
        for s in raw_cands:
            if isinstance(s, str) and s in pool_set and s not in seen:
                cleaned_cands.append(s)
                seen.add(s)
    # Pad with remaining retriever-ranked pool SKUs up to 10 only if model emitted fewer and didn't say no_match
    dec = str(raw_obj.get("decision") or "needs_human").strip()
    if dec not in VALID_DECISIONS:
        dec = "needs_human"

    sel = raw_obj.get("selected_id")
    if isinstance(sel, str):
        sel = sel.strip() or None
    else:
        sel = None

    if dec == "auto_accept":
        if not sel or sel not in pool_set:
            dec, sel = "needs_human", None
        else:
            if sel not in cleaned_cands[:10]:
                cleaned_cands = [sel] + [c for c in cleaned_cands if c != sel]
    else:
        sel = None

    # Keep top-10 ranked candidates; preserve pool fallback ordering when model returned none on needs_human
    if not cleaned_cands and dec != "no_match":
        cleaned_cands = list(pool_skus[:10])
    else:
        for s in pool_skus:
            if len(cleaned_cands) >= 10:
                break
            if s not in seen and dec != "no_match":
                cleaned_cands.append(s)
                seen.add(s)

    return {
        "query_id": qid,
        "candidates": cleaned_cands[:10],
        "decision": dec,
        "selected_id": sel,
    }


def run_llm_baseline(
    *,
    dataset_dir: Path,
    out_path: Path,
    retriever: str,
    pools_path: Path | None,
    skill_file: Path | None,
    model: str,
    base_url: str,
    api_key: str,
    pool_k: int = 20,
    concurrency: int = 8,
) -> dict[str, Any]:
    catalog_rows = load_jsonl(dataset_dir / "catalog.jsonl")
    catalog = {r["sku_id"]: r for r in catalog_rows}
    queries = load_jsonl(dataset_dir / "queries.jsonl")

    if retriever == "bm25":
        pools = build_bm25_pools(dataset_dir, pool_k=pool_k)
    elif retriever == "pools":
        if pools_path is None:
            raise ValueError("--pools is required when --retriever=pools")
        pools = load_pools_jsonl(pools_path, pool_k=pool_k)
    else:
        raise ValueError(f"Unsupported retriever: {retriever}")

    system_prompt = extract_skill_part1(skill_file) if skill_file else VANILLA_SYSTEM_PROMPT

    # Resume support
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for row in load_jsonl(out_path):
            if row.get("query_id"):
                existing[row["query_id"]] = row

    pending = [q for q in queries if q["query_id"] not in existing]
    print(f"Running {out_path.name}: total={len(queries)} cached={len(existing)} pending={len(pending)} model={model}", flush=True)

    ssl_ctx = _ssl_context()
    usage_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "prompt_cache_hit_tokens": 0,
        "prompt_cache_miss_tokens": 0,
        "api_calls": 0,
    }

    def process_one(q: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        qid = q["query_id"]
        pool_skus = pools.get(qid) or []
        if not pool_skus:
            return {"query_id": qid, "candidates": [], "decision": "no_match", "selected_id": None}, {}
        user_prompt = _format_user_prompt(q, pool_skus, catalog)
        raw_obj, usage = _call_chat(
            base_url=base_url,
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            ssl_ctx=ssl_ctx,
        )
        return _sanitize_prediction(qid, raw_obj, pool_skus), usage

    t0 = time.perf_counter()
    done_count = 0
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(process_one, q): q["query_id"] for q in pending}
            for fut in concurrent.futures.as_completed(futs):
                pred, usage = fut.result()
                existing[pred["query_id"]] = pred
                if usage:
                    usage_totals["api_calls"] += 1
                    usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    usage_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    usage_totals["prompt_cache_hit_tokens"] += int(usage.get("prompt_cache_hit_tokens") or 0)
                    usage_totals["prompt_cache_miss_tokens"] += int(usage.get("prompt_cache_miss_tokens") or 0)
                done_count += 1
                if done_count % 100 == 0 or done_count == len(pending):
                    # Periodically checkpoint in canonical query order
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_path, "w", encoding="utf-8") as f:
                        for q in queries:
                            if q["query_id"] in existing:
                                f.write(json.dumps(existing[q["query_id"]], ensure_ascii=False) + "\n")
                    elapsed = time.perf_counter() - t0
                    print(f"  progress {done_count}/{len(pending)} ({elapsed:.1f}s) calls={usage_totals['api_calls']}", flush=True)

    # Final ordered write
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(existing[q["query_id"]], ensure_ascii=False) + "\n")

    meta = {
        "model": model,
        "retriever": retriever,
        "skill_file": str(skill_file) if skill_file else None,
        "pool_k": pool_k,
        "temperature": 0,
        "usage": usage_totals,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run controlled LLM baseline on b2b-abstention-evals.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retriever", choices=("bm25", "pools"), required=True)
    parser.add_argument("--pools", type=Path, default=None, help="Precomputed Top-K pools JSONL (when --retriever=pools)")
    parser.add_argument("--skill-file", type=Path, default=None, help="Optional SKILL.md path (injects Part 1 safety protocol)")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--pool-k", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in env var {args.api_key_env}")

    meta = run_llm_baseline(
        dataset_dir=args.dataset,
        out_path=args.out,
        retriever=args.retriever,
        pools_path=args.pools,
        skill_file=args.skill_file,
        model=args.model,
        base_url=args.base_url,
        api_key=api_key,
        pool_k=args.pool_k,
        concurrency=args.concurrency,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
