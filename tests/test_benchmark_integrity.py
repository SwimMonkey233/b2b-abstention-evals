"""Integrity, anti-gaming, and generic PII smoke tests for b2b-abstention-evals v1.0."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from b2b_abstention_evals.bm25_baseline import run_bm25
from b2b_abstention_evals.evaluator import evaluate, load_jsonl

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"


def test_dataset_schema_and_referential_integrity():
    catalog = load_jsonl(DATASET / "catalog.jsonl")
    queries = load_jsonl(DATASET / "queries.jsonl")
    qrels = load_jsonl(DATASET / "qrels.jsonl")

    assert len(catalog) > 5000
    sku_ids = {r["sku_id"] for r in catalog}
    assert len(sku_ids) == len(catalog)
    for r in catalog:
        assert re.fullmatch(r"sku-\d{5}", r["sku_id"])
        assert re.fullmatch(r"Brand-\d{2}", r["brand_id"])
        assert set(r.keys()) == {"sku_id", "brand_id", "name", "spec", "category", "unit"}

    qids = {q["query_id"] for q in queries}
    assert len(qids) == len(queries)
    subsets = {q["subset"] for q in queries}
    assert {"real_confirmed", "abstain_ambiguous", "abstain_oob", "synthetic_gb_variants"} <= subsets

    for q in queries:
        for b in q["brand_req"]:
            assert re.fullmatch(r"Brand-\d{2}", b)
        for s in q["valid_sku_ids"]:
            assert s in sku_ids
        if q["subset"] == "abstain_oob":
            assert q["expected_decision"] == "no_match" and q["valid_sku_ids"] == []
        if q["subset"] == "abstain_ambiguous":
            assert q["expected_decision"] == "needs_human" and len(q["valid_sku_ids"]) >= 2

    for qr in qrels:
        assert qr["query_id"] in qids
        assert qr["sku_id"] in sku_ids


def test_generic_pii_price_and_code_leak_guard():
    phone_re = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)|(?<!\d)0[1-9]\d{1,2}-\d{7,8}(?!\d)")
    erp_code_re = re.compile(r"\b[A-Z]{2}\d{6,}\b")
    price_re = re.compile(r"[¥￥]|面价|实价|进价|底价|利润")
    date_re = re.compile(r"202[4-7]-\d{2}-\d{2}")

    paths = sorted(DATASET.glob("*.jsonl")) + [ROOT / "skills" / "b2b-quoting-fde" / "SKILL.md"]
    for path in paths:
        assert path.exists(), f"Missing expected artifact {path}"
        txt = path.read_text(encoding="utf-8")
        assert not phone_re.search(txt), f"Phone pattern leaked in {path.name}"
        assert not erp_code_re.search(txt), f"ERP code pattern leaked in {path.name}"
        assert not price_re.search(txt), f"Price term leaked in {path.name}"
        assert not date_re.search(txt), f"Date leaked in {path.name}"


def test_evaluator_blocks_lazy_abstain_gaming(tmp_path):
    queries = load_jsonl(DATASET / "queries.jsonl")
    lazy_path = tmp_path / "lazy.jsonl"
    with open(lazy_path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps({
                "query_id": q["query_id"],
                "candidates": [],
                "decision": "needs_human",
                "selected_id": None,
            }) + "\n")
    rep = evaluate(DATASET, lazy_path)
    h = rep["headline_real_and_safety"]
    assert h["real_auto_precision"] == 0.0
    assert h["real_auto_coverage"] == 0.0
    assert h["real_safe_auto_f1"] == 0.0
    assert h["composite_score"] < 0.2


def test_bm25_baseline_runs_and_scores(tmp_path):
    out = tmp_path / "bm25.jsonl"
    run_bm25(DATASET, out)
    rep = evaluate(DATASET, out)
    h = rep["headline_real_and_safety"]
    assert h["real_R@10"] > 0.2
    assert h["composite_score"] > 0.1


def test_evaluator_rejects_auto_accept_outside_candidates(tmp_path):
    queries = load_jsonl(DATASET / "queries.jsonl")
    bad_path = tmp_path / "bad.jsonl"
    q0 = queries[0]
    with open(bad_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "query_id": q0["query_id"],
            "candidates": ["sku-00001"],
            "decision": "auto_accept",
            "selected_id": "sku-00002",
        }) + "\n")
    with pytest.raises(ValueError, match="not in its top-10 candidates"):
        evaluate(DATASET, bad_path)


def test_committed_baselines_score_cleanly_and_pass_format_checks():
    expected = (
        "bm25_jieba_v1.jsonl",
        "bge_m3_v1.jsonl",
        "bm25_top20_deepseek_v3_vanilla.jsonl",
        "bge_m3_top20_deepseek_v3_vanilla.jsonl",
        "bge_m3_top20_deepseek_v3_skill.jsonl",
        "heliquote_rules_v1.jsonl",
    )
    for fname in expected:
        p = ROOT / "baselines" / fname
        assert p.exists(), f"Missing baseline {fname}"
        rep = evaluate(DATASET, p)
        assert rep["benchmark"] == "b2b-abstention-evals"
        assert rep["headline_real_and_safety"]["composite_score"] > 0.2


def test_agent_skill_frontmatter_and_runtime_extraction():
    from b2b_abstention_evals.llm_baseline import extract_skill_part1

    skill_path = ROOT / "skills" / "b2b-quoting-fde" / "SKILL.md"
    text = skill_path.read_text(encoding="utf-8")
    assert text.startswith("---\nname: b2b-quoting-fde\n")
    part1 = extract_skill_part1(skill_path)
    assert "Three-State Selective Abstention" in part1
    assert "## Part 2:" not in part1

