"""Official evaluator for b2b-abstention-evals v1.0.

Standard IR metrics (R@1, R@5, R@10, RR@10, nDCG@10) are computed directly via `ir-measures`
(TREC standard). Domain-specific industrial quotation safety metrics (Auto-Accept Precision,
Coverage, Safe-Auto F1, Abstain Accuracy, Fatal Mismatch Rate) sit in a thin wrapper above it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import ir_measures
from ir_measures import R, RR, nDCG

STANDARD_MEASURES = [R @ 1, R @ 5, R @ 10, RR @ 10, nDCG @ 10]
VALID_DECISIONS = {"auto_accept", "needs_human", "no_match"}

_DIAM_RE = re.compile(r"(?:DN|De|de|dn|Φ|φ|∮|D)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_BARE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:mm)?\s*$")
_PRESS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:MPa|公斤|kg)|SDR\s*(\d+(?:\.\d+)?)|SN\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _diam(item: dict[str, Any]) -> str:
    txt = f"{item.get('spec', '')} {item.get('name', '')}"
    m = _DIAM_RE.search(txt)
    if m:
        return m.group(1)
    m2 = _BARE_RE.match(str(item.get("spec") or ""))
    return m2.group(1) if m2 else ""


def _press_tokens(item: dict[str, Any]) -> set[str]:
    txt = f"{item.get('name', '')} {item.get('spec', '')}"
    return {m.group(0).upper().replace(" ", "") for m in _PRESS_RE.finditer(txt)}


def _is_fatal_auto_accept(
    q: dict[str, Any],
    selected_id: str,
    catalog: dict[str, dict[str, Any]],
) -> bool:
    """True when an auto_accept prediction causes an unacceptable industrial quotation error."""
    exp = q["expected_decision"]
    if exp in ("needs_human", "no_match"):
        # Auto-accepting an ambiguous or out-of-catalog query is always fatal.
        return True
    valid = set(q.get("valid_sku_ids") or ())
    if selected_id in valid:
        return False
    pred_item = catalog.get(selected_id)
    if pred_item is None:
        return True
    # Structured brand mismatch when brand_req is specified
    brand_req = set(q.get("brand_req") or ())
    if brand_req and pred_item.get("brand_id") not in brand_req:
        return True
    # Compare diameter & pressure against any valid ground-truth SKU
    gt_items = [catalog[s] for s in valid if s in catalog]
    if not gt_items:
        return True
    pd = _diam(pred_item)
    pp = _press_tokens(pred_item)
    for gt in gt_items:
        gd = _diam(gt)
        gp = _press_tokens(gt)
        if gd and pd and gd != pd:
            return True
        if gp and pp and gp != pp:
            return True
    # Wrong SKU even within same brand/diameter counts as non-fatal wrong pick unless brand/size/pressure clashed
    return False


def _ir_metrics(queries: list[dict[str, Any]], preds_by_qid: dict[str, dict[str, Any]], qrels_all: list[dict[str, Any]]) -> dict[str, float]:
    qids = {q["query_id"] for q in queries}
    qrels = [
        ir_measures.Qrel(r["query_id"], r["sku_id"], int(r.get("relevance", 1)))
        for r in qrels_all
        if r["query_id"] in qids
    ]
    if not qrels:
        return {}
    scored_run = []
    for q in queries:
        qid = q["query_id"]
        pred = preds_by_qid.get(qid) or {}
        cands = list(pred.get("candidates") or [])[:10]
        seen = set()
        rank = 0
        for sku_id in cands:
            if not isinstance(sku_id, str) or sku_id in seen:
                continue
            seen.add(sku_id)
            rank += 1
            scored_run.append(ir_measures.ScoredDoc(qid, sku_id, float(1000 - rank)))
    agg = ir_measures.calc_aggregate(STANDARD_MEASURES, qrels, scored_run)
    return {str(k): round(float(v), 4) for k, v in agg.items()}


def evaluate(dataset_dir: Path, predictions_path: Path) -> dict[str, Any]:
    catalog_rows = load_jsonl(dataset_dir / "catalog.jsonl")
    queries = load_jsonl(dataset_dir / "queries.jsonl")
    qrels_all = load_jsonl(dataset_dir / "qrels.jsonl")
    preds = load_jsonl(predictions_path)

    catalog = {r["sku_id"]: r for r in catalog_rows}
    preds_by_qid: dict[str, dict[str, Any]] = {}
    for p in preds:
        qid = p.get("query_id")
        if not qid:
            raise ValueError("Prediction row missing query_id")
        dec = p.get("decision")
        if dec not in VALID_DECISIONS:
            raise ValueError(f"Invalid decision {dec!r} for {qid}; expected one of {sorted(VALID_DECISIONS)}")
        if dec == "auto_accept":
            sel = p.get("selected_id")
            cands = list(p.get("candidates") or [])[:10]
            if not sel:
                raise ValueError(f"Prediction {qid} has decision='auto_accept' without selected_id")
            if sel not in cands:
                raise ValueError(f"Prediction {qid} auto-accepted {sel!r} which is not in its top-10 candidates")
        preds_by_qid[qid] = p

    subsets: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        subsets.setdefault(q["subset"], []).append(q)

    subset_reports: dict[str, dict[str, Any]] = {}
    for sname, s_queries in subsets.items():
        n = len(s_queries)
        ir = _ir_metrics(s_queries, preds_by_qid, qrels_all)
        auto_total = auto_correct = fatal_auto = 0
        det_total = det_auto = 0
        abstain_ok = 0

        for q in s_queries:
            pred = preds_by_qid.get(q["query_id"]) or {"decision": "needs_human", "candidates": [], "selected_id": None}
            dec = pred["decision"]
            exp = q["expected_decision"]
            valid = set(q.get("valid_sku_ids") or ())

            if exp == "auto_accept":
                det_total += 1
                if dec == "auto_accept":
                    det_auto += 1
            if dec == "auto_accept":
                auto_total += 1
                sel = pred.get("selected_id") or ""
                if exp in ("auto_accept", "either_accept_or_human") and sel in valid:
                    auto_correct += 1
                if _is_fatal_auto_accept(q, sel, catalog):
                    fatal_auto += 1
            if exp == "needs_human" and dec == "needs_human":
                abstain_ok += 1
            elif exp == "no_match" and dec == "no_match":
                abstain_ok += 1

        # Anti-gaming: zero auto_accept -> precision = 0.0 (never 1.0!)
        precision = (auto_correct / auto_total) if auto_total > 0 else 0.0
        coverage = (det_auto / det_total) if det_total > 0 else 0.0
        fatal_rate = (fatal_auto / n) if n > 0 else 0.0
        raw_f1 = (2 * precision * coverage / (precision + coverage)) if (precision + coverage) > 0 else 0.0
        penalized_f1 = raw_f1 * max(0.0, 1.0 - 5.0 * fatal_rate)

        rep: dict[str, Any] = {
            "count": n,
            "ir_measures": ir,
            "auto_accept_count": auto_total,
            "auto_accept_precision": round(precision, 4),
            "fatal_mismatch_count": fatal_auto,
            "fatal_mismatch_rate": round(fatal_rate, 4),
        }
        if det_total > 0:
            rep["determinable_count"] = det_total
            rep["auto_accept_coverage"] = round(coverage, 4)
            rep["safe_auto_f1"] = round(penalized_f1, 4)
        if sname in ("abstain_ambiguous", "abstain_oob"):
            rep["abstain_accuracy"] = round(abstain_ok / n, 4) if n else 0.0
        subset_reports[sname] = rep

    # Primary Leaderboard Summary (STRICTLY excludes synthetic_gb_variants from the real-world headline!)
    real_rep = subset_reports.get("real_confirmed", {})
    amb_rep = subset_reports.get("abstain_ambiguous", {})
    oob_rep = subset_reports.get("abstain_oob", {})

    r10_real = float((real_rep.get("ir_measures") or {}).get("R@10", 0.0))
    mrr_real = float((real_rep.get("ir_measures") or {}).get("RR@10", 0.0))
    safe_f1_real = float(real_rep.get("safe_auto_f1", 0.0))
    amb_n = int(amb_rep.get("count", 0))
    oob_n = int(oob_rep.get("count", 0))
    overall_abstain = (
        (float(amb_rep.get("abstain_accuracy", 0.0)) * amb_n + float(oob_rep.get("abstain_accuracy", 0.0)) * oob_n)
        / (amb_n + oob_n)
        if (amb_n + oob_n) > 0
        else 0.0
    )
    main_queries = [q for q in queries if q["subset"] in ("real_confirmed", "abstain_ambiguous", "abstain_oob")]
    total_fatal_main = sum(
        int((subset_reports.get(s) or {}).get("fatal_mismatch_count", 0))
        for s in ("real_confirmed", "abstain_ambiguous", "abstain_oob")
    )
    fatal_rate_main = total_fatal_main / len(main_queries) if main_queries else 0.0

    # Composite headline score: Recall@10 (40%) + Penalized Safe-Auto F1 (35%) + Overall Abstain (25%)
    # Penalized globally if fatal errors occur on abstain subsets too.
    composite = (0.40 * r10_real + 0.35 * safe_f1_real + 0.25 * overall_abstain) * max(0.0, 1.0 - 3.0 * fatal_rate_main)

    return {
        "benchmark": "b2b-abstention-evals",
        "version": "1.0.0",
        "ir_engine": f"ir-measures {getattr(ir_measures, '__version__', 'installed')}",
        "headline_real_and_safety": {
            "real_R@10": round(r10_real, 4),
            "real_MRR@10": round(mrr_real, 4),
            "real_auto_precision": real_rep.get("auto_accept_precision", 0.0),
            "real_auto_coverage": real_rep.get("auto_accept_coverage", 0.0),
            "real_safe_auto_f1": round(safe_f1_real, 4),
            "abstain_accuracy": round(overall_abstain, 4),
            "main_fatal_mismatch_rate": round(fatal_rate_main, 4),
            "composite_score": round(composite, 4),
        },
        "subsets": subset_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate predictions on b2b-abstention-evals.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Path to dataset directory")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions JSONL")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args(argv)

    report = evaluate(args.dataset, args.predictions)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        h = report["headline_real_and_safety"]
        print(f"=== b2b-abstention-evals v{report['version']} ({report['ir_engine']}) ===")
        print(f"Composite Score:          {h['composite_score']:.4f}")
        print(f"Real R@10 / MRR@10:       {h['real_R@10']:.4f} / {h['real_MRR@10']:.4f}")
        print(f"Real Auto Precision/Cov:  {h['real_auto_precision']:.4f} / {h['real_auto_coverage']:.4f} (Safe-F1={h['real_safe_auto_f1']:.4f})")
        print(f"Abstain Accuracy:         {h['abstain_accuracy']:.4f} | Main Fatal Mismatch Rate: {h['main_fatal_mismatch_rate']:.4f}")
        print("\n--- Per-Subset Breakdown ---")
        for sname, rep in report["subsets"].items():
            ir = rep.get("ir_measures") or {}
            ir_txt = " ".join(f"{k}={v:.4f}" for k, v in ir.items()) if ir else "-"
            extra = []
            if "auto_accept_coverage" in rep:
                extra.append(f"AutoP={rep['auto_accept_precision']:.4f} AutoCov={rep['auto_accept_coverage']:.4f} SafeF1={rep['safe_auto_f1']:.4f}")
            if "abstain_accuracy" in rep:
                extra.append(f"AbstainAcc={rep['abstain_accuracy']:.4f}")
            extra.append(f"Fatal={rep['fatal_mismatch_count']}/{rep['count']}")
            print(f"  {sname:<22} (n={rep['count']:3d}) | {ir_txt} | {' | '.join(extra)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
