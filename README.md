# b2b-abstention-evals (v1.0)

**Selective abstention & asymmetric error cost in B2B SKU matching — v1: industrial piping (`9,718` SKUs / `726` queries).**

Standard RAG and IR benchmarks optimize `Recall@10` and `MRR@10`. In B2B industrial quotation, error costs are severely asymmetric: **missing a candidate costs a human quoter ~30 seconds to search manually, whereas silently auto-filling the wrong diameter, pressure rating, or brand causes unfulfillable orders, rejected bids, or direct financial loss.** `b2b-abstention-evals` v1 releases an anonymized real-world Chinese industrial piping catalog (`9,718` SKUs across `21` brands), `726` single-line queries (`336` human-confirmed real inquiries + `240` objective abstention traps + `150` public GB/T notation variants), anti-gaming selective-abstention metrics, and fully reproducible lexical, dense, and LLM baselines.

---

## v1.0 Controlled Ablation Leaderboard (Single-Line Matching Protocol)

All systems are scored identically via `b2b-eval` (`ir-measures 0.4.3`, TREC standard). The headline **Composite Score** strictly evaluates real human-confirmed queries (`n=336`) + objective safety abstention subsets (`n=240`). `synthetic_gb_variants` (`n=150`) is scored separately below. All LLM arms use `deepseek-chat` (`temperature=0`, JSON contract, structured `brand_req` pool filtering).

### Open Reproducible Baselines (Runnable Code + Predictions Included)

| System | Composite | Real R@10 | Real MRR@10 | Real Auto Precision | Real Auto Coverage | Real Safe-Auto F1 | Ambiguous Abstain | OOB Reject | AbstainAcc | Main Fatal Mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. BM25 (`jieba + rank-bm25`)** | `0.2501` | `0.2827` | `0.1339` | `0.2222` | `0.0321` | `0.0561` | `0.9500` (7/140 fatal) | `0.0000` (8/100 fatal) | `0.5542` | `2.60%` (15/576) |
| **2. Dense Embedding (`BAAI/bge-m3`)** | `0.4578` | `0.7381` | `0.5155` | `0.6429` | `0.0442` | `0.0827` | `1.0000` (0/140 fatal) | `0.0000` (5/100 fatal) | `0.5833` | `0.87%` (5/576) |
| **3. BM25 Top-20 + DeepSeek-V3 (Vanilla)** | `0.4610` | `0.3690` | `0.3276` | `0.8022` | `0.2410` | `0.3541` | `0.8786` (10/140 fatal) | `0.9100` (0/100 fatal) | `0.8917` | `2.26%` (13/576) |
| **4. `bge-m3` Top-20 + DeepSeek-V3 (Vanilla)** *(Open Leader)* | **`0.6978`** | `0.7321` | `0.6096` | `0.8818` | **`0.3213`** | **`0.4710`** | **`1.0000`** (0/140 fatal) | `0.9400` (1/100 fatal) | `0.9750` | **`0.17%`** (1/576) |
| **5. `bge-m3` Top-20 + DeepSeek-V3 + Safety Protocol (`SKILL.md` Part 1)** | `0.6728` | **`0.7500`** | **`0.6270`** | **`0.9250`** | `0.2289` | `0.3670` | **`1.0000`** (0/140 fatal) | **`0.9800`** (1/100 fatal) | **`0.9917`** | **`0.17%`** (1/576) |

### Closed-Source Production Reference (Static Predictions Only — Re-Scorable, Not Re-Runnable)

| Reference System | Composite | Real R@10 | Real MRR@10 | Real Auto Precision | Real Auto Coverage | Real Safe-Auto F1 | Ambiguous Abstain | OOB Reject | AbstainAcc | Main Fatal Mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HeliQuote Rule Engine (v1)** *(proprietary code; static predictions)* | `0.7359` | `0.9851` | `0.7121` | `0.9589` | `0.1928` | `0.3210` | `1.0000` (0/140 fatal) | `0.8400` (1/100 fatal) | `0.9333` | `0.17%` (1/576) |

> **Transparency note**: `HeliQuote` is the author's own internal production quotation workbench; its rule engine is proprietary and its source code is **not** included in this repository. We commit its static prediction file (`baselines/heliquote_rules_v1.jsonl`) solely so anyone can re-score it with `b2b-eval` as an empirical domain-retrieval upper bound (`Real R@10 = 0.9851`). It is **excluded** from the open reproducible leaderboard above, where **`bge-m3` Top-20 + DeepSeek-V3 (Vanilla)** (`0.6978`) is the open reproducible leader.

---

## Understanding the Precision–Coverage Pareto Tradeoff (Why Row 5 Dips `-0.025` on Composite)

The headline `Composite` formula is:

$$\text{Composite} = (0.40 \times \text{Real R@10} + 0.35 \times \text{Real SafeAutoF1} + 0.25 \times \text{AbstainAcc}) \times \max(0,\, 1 - 3 \times \text{MainFatalRate})$$

Notice an important property of these weights: **`Composite` rewards abstention on the `240` trap queries (`AbstainAcc`), but does not reward abstention on determinable real queries (`n=249`).** When Row 5 injects the strict safety protocol (`SKILL.md` Part 1), it trades `Real Auto Coverage` (`-9.2 pts`) for higher `Real Auto Precision` (`+4.3 pts`) and near-perfect `AbstainAcc` (`0.9917`). Because `Real SafeAutoF1` carries `35%` weight, that stricter operating point pulls `Composite` down by `0.025` (`0.6978 → 0.6728`) even though it is safer in production.

| Operating Regime | System | Auto Precision | Auto Coverage | AbstainAcc | OOB Reject | Main Fatal | Composite |
|---|---|---:|---:|---:|---:|---:|---:|
| **Balanced Open Auto-Fill** | `bge-m3` + DeepSeek-V3 (Vanilla) | `0.8818` | **`0.3213`** | `0.9750` | `0.9400` | `0.17%` | **`0.6978`** |
| **High-Safety Open Abstention** | `bge-m3` + DeepSeek-V3 + Safety Protocol | **`0.9250`** | `0.2289` | **`0.9917`** | **`0.9800`** | `0.17%` | `0.6728` |
| **High-Recall Domain Reference** *(closed)* | HeliQuote Rule Engine (v1, static) | `0.9589` | `0.1928` | `0.9333` | `0.8400` | `0.17%` | `0.7359` |

### Secondary Subset (`synthetic_gb_variants`, `n=150`, Public GB/T Notation)

| System | Track | R@1 | R@10 | MRR@10 | Auto Precision | Auto Coverage | Safe-Auto F1 | Fatal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BM25 (`jieba + rank-bm25`)** | Open | `0.9200` | `0.9933` | `0.9460` | `1.0000` | `0.2733` | `0.4293` | `0/150` |
| **Dense Embedding (`BAAI/bge-m3`)** | Open | `0.9133` | `1.0000` | `0.9503` | `0.9245` | `0.3533` | `0.4431` | `4/150` |
| **BM25 Top-20 + DeepSeek-V3 (Vanilla)** | Open | `0.9400` | `0.9867` | `0.9580` | `0.9485` | `0.9067` | `0.7108` | `7/150` |
| **`bge-m3` Top-20 + DeepSeek-V3 (Vanilla)** | Open | `0.9333` | `0.9867` | `0.9589` | `0.9500` | **`0.9333`** | **`0.7219`** | `7/150` |
| **`bge-m3` Top-20 + DeepSeek-V3 + Safety Protocol** | Open | **`0.9400`** | `0.9867` | **`0.9606`** | `0.9516` | `0.8267` | `0.7078` | `6/150` |
| *HeliQuote Rule Engine (v1, static)* | *Closed Ref* | *`0.9267`* | *`0.9533`* | *`0.9383`* | *`0.9381`* | *`0.7533`* | *`0.6406`* | *`7/150`* |

---

## Three Empirical Findings (726-Query Eval Suite)

1. **Weak retrieval causes fatal LLM hallucinations (Row 3 vs. Row 4)**: Under `BM25 Top-20`, DeepSeek-V3 suffers `13/576` fatal mismatches (`10/140` on `abstain_ambiguous`) because lexical search surfaces only one variant and tricks the model into thinking the match is unique (e.g., `Q-AMBIG-0035`: customer omitted ring stiffness on `A型缠绕管 DN500`; `BM25 + LLM` fatally auto-filled `DN500SN8`). Switching to `bge-m3 Top-20` cuts `Main Fatal Mismatch` from `2.26%` to `0.17%` (`1/576`) and lifts `Composite` from `0.4610` to `0.6978`.
2. **Dense retrieval hits a hard ceiling on industrial spec equivalences & dialect aliases (Rows 2/4/5 vs. Closed Reference)**: Even `BAAI/bge-m3` + DeepSeek-V3 reranking caps out at `Real R@10 = 0.7500` (missing 25% of human-confirmed SKUs such as `PVC管卡（抱箍）110 → 环式吊卡 dn110` in `Q-REAL-0007` or `PVC补芯 160×110 → 异径管接 dn160×110` in `Q-REAL-0014`), whereas the domain-engineered production reference reaches `0.9851`.
3. **Runtime Safety Protocol shifts the Precision–Coverage Pareto frontier (Row 4 vs. Row 5)**: On the exact same `bge-m3 Top-20` pool (`temperature=0`, never tuned on the 726 queries), injecting Part 1 of [`skills/b2b-quoting-fde/SKILL.md`](skills/b2b-quoting-fde/SKILL.md):
   - Raises **Real Auto Precision** from `0.8818` → **`0.9250`** (+4.3 pts; stops vanilla guesses like `Q-REAL-0048` `PVC胶水 大瓶 → 500ml` and `Q-REAL-0086` `吊卡 32 → PPR金属吊卡32*M8`).
   - Raises **OOB Reject Accuracy** from `0.9400` → **`0.9800`** and overall **AbstainAcc** to **`0.9917`** (highest across all open and closed rows, outperforming the domain reference's `0.8400` OOB rejection).
   - Raises **Real R@10** (`0.7321 → 0.7500`) and **MRR@10** (`0.6096 → 0.6270`), while reducing synthetic fatal picks (`7/150 → 6/150`), at the explicit cost of `Real Auto Coverage` (`0.3213 → 0.2289`). Building an open **hybrid architecture** (high-recall domain retrieval + LLM selective-abstention judging) remains an open challenge on this suite.

---

## 2-Minute Quickstart

```bash
pip install -e ".[dev]"
pytest -q

# Reproduce the open-source Chinese BM25 baseline (jieba + rank-bm25) into /tmp so the working tree stays clean
b2b-bm25 --dataset dataset --out /tmp/bm25.jsonl
b2b-eval --dataset dataset --predictions /tmp/bm25.jsonl

# Re-score any committed baseline (all open baselines + closed reference live under baselines/)
b2b-eval --dataset dataset --predictions baselines/bm25_jieba_v1.jsonl
b2b-eval --dataset dataset --predictions baselines/bge_m3_v1.jsonl
b2b-eval --dataset dataset --predictions baselines/bm25_top20_deepseek_v3_vanilla.jsonl
b2b-eval --dataset dataset --predictions baselines/bge_m3_top20_deepseek_v3_vanilla.jsonl
b2b-eval --dataset dataset --predictions baselines/bge_m3_top20_deepseek_v3_skill.jsonl
b2b-eval --dataset dataset --predictions baselines/heliquote_rules_v1.jsonl
```

### Reproducing Dense Embedding & LLM Ablation Arms (Optional)

Core installation stays lightweight (`ir-measures`, `rank-bm25`, `jieba`). To re-run the `BAAI/bge-m3` dense baseline or your own OpenAI-compatible LLM:

```bash
# 1. Pure BAAI/bge-m3 dense baseline + export Top-20 candidate pools
pip install -e ".[embedding]"
b2b-embed --dataset dataset --out baselines/bge_m3_v1.jsonl --save-pools /tmp/bge_m3_top20.jsonl

# 2. Controlled LLM arms (works with any OpenAI-compatible /chat/completions endpoint)
export DEEPSEEK_API_KEY=...
b2b-llm --dataset dataset --retriever bm25 --out baselines/bm25_top20_deepseek_v3_vanilla.jsonl
b2b-llm --dataset dataset --retriever pools --pools /tmp/bge_m3_top20.jsonl --out baselines/bge_m3_top20_deepseek_v3_vanilla.jsonl
b2b-llm --dataset dataset --retriever pools --pools /tmp/bge_m3_top20.jsonl --skill-file skills/b2b-quoting-fde/SKILL.md --out baselines/bge_m3_top20_deepseek_v3_skill.jsonl
```

Optional statistical significance tooling (`ranx`):
```bash
pip install -e ".[stats]"
```

---

### Ground-Truth Provenance

- The `336` `real_confirmed` queries were matched and confirmed by the distributor's own human quoters during live quotation (customer inquiry → draft quote → confirmed SKU).
- The `100` `abstain_oob` queries were verified absent from the active production catalog (unmatched real lines + out-of-bounds diameters exceeding each brand's stocked maximum).
- Labels were **not** independently double-annotated, so inter-annotator agreement and label error rate are unmeasured.

## Dataset Structure (`dataset/`)

Stored in standard TREC / WDC-style JSONL:

- **`dataset/catalog.jsonl`** (`9,718` SKUs across `21` anonymized brands `Brand-01`..`Brand-21`):
  ```json
  {"sku_id": "sku-00001", "brand_id": "Brand-04", "name": "玛钢管件", "spec": "DN80 三通", "category": "玛钢管件", "unit": "只"}
  ```
  - `brand_id` is a **structured field** (brand names are scrubbed from `name`/`category` so models match brands by structured constraint rather than raw token overlap).
  - `sku_id` values are randomly re-numbered (`sku-00001`..`sku-09718`). No prices, ERP codes, supplier names, or file paths are included.
- **`dataset/queries.jsonl`** (`726` queries across 4 subsets):
  1. **`real_confirmed` (`n=336`)**: Deduplicated real customer inquiry lines matched and confirmed by human quoters against the active 9,718-SKU catalog (`249` brand-constrained, `87` open-brand).
  2. **`abstain_ambiguous` (`n=140`)**: Objectively constructed from catalog groups where ≥2 SKUs share the same `(brand_id, base_name, diameter, unit)` but differ in pressure rating, SDR, ring stiffness (`SN`), or series, and the query omits the distinguishing attribute. Expected decision: `needs_human`.
  3. **`abstain_oob` (`n=100`)**: Queries verified to have zero matching SKUs in the catalog (real unmatched items verified absent + out-of-bounds diameters exceeding each brand's catalog maximum). Expected decision: `no_match`.
  4. **`synthetic_gb_variants` (`n=150`, secondary)**: Public Chinese national standard (GB/T 13663 / 18742) notation transforms (`De↔DN`, `MPa↔公斤`, bare diameter `↔ Φ`) applied to uniquely identifiable SKUs. Scored separately from the real-world headline.
- **`dataset/qrels.jsonl`** (`896` relevance judgments in TREC semantics).

---

## Prediction Format & Anti-Gaming Metrics

Each system outputs one JSON object per line:
```json
{"query_id": "Q-REAL-0001", "candidates": ["sku-01234", "sku-05678"], "decision": "auto_accept", "selected_id": "sku-01234"}
```
- **Prediction `decision`** must be one of `auto_accept`, `needs_human`, or `no_match`. When `decision == "auto_accept"`, `selected_id` is required and **must appear in `candidates[:10]`** (enforced by `b2b-eval`).
- **Ground-truth `expected_decision`** in `dataset/queries.jsonl` has four values: `auto_accept` (`n=249` real + `n=150` synthetic), `either_accept_or_human` (`n=87` open-brand real queries), `needs_human` (`n=140`), and `no_match` (`n=100`).
- **Anti-gaming safety metrics**:
  - `Auto-Accept Precision = 0.0` whenever a system emits `0` `auto_accept` predictions.
  - `Safe-Auto F1 = F1(Precision, Coverage) × max(0, 1 - 5 × FatalRate)`.
  - `Fatal Mismatch` flags any `auto_accept` on an `abstain_ambiguous` / `abstain_oob` query, any structured `brand_id` violation, or any wrong diameter/pressure auto-accept.
  - `Composite = (0.40 × Real_R@10 + 0.35 × Real_SafeAutoF1 + 0.25 × AbstainAcc) × max(0, 1 - 3 × MainFatalRate)`.

---

## Limitations

1. **Single domain & Chinese language (v1 scope)**: v1 covers one industrial vertical (Chinese piping, fittings, valves, flanges, and manhole covers) with `726` queries. We intentionally name this project `b2b-abstention-evals` rather than a general abstention benchmark and make no cross-domain generalization claim until additional verticals are added.
2. **Closed-source production reference**: `HeliQuote Rule Engine (v1)` is committed as static predictions only (`baselines/heliquote_rules_v1.jsonl`) to document the retrieval gap (`0.9851` vs. `0.7500`). Its source code is proprietary and cannot be re-run from this repo; all reproducible comparisons should use the 5 open baselines.
3. **Single-line query scope**: v1 evaluates isolated inquiry lines with structured `brand_req` rather than multi-sheet Excel workbooks, cross-row context carry-over, uncached spreadsheet formulas, or OCR noise from scanned quotations.
4. **Statistical brand-distribution inferability**: All customer names, project names, addresses, phone numbers, dates, prices, discounts, ERP item codes, and Chinese manufacturer brand names have been removed or replaced with sequential anonymous IDs (`Brand-01`..`Brand-21`, `sku-00001`..`sku-09718`, `G001`..`G020`). However, because realistic SKU counts and product-category distributions per brand are intentionally retained, domain experts familiar with the Chinese piping industry might statistically infer which anonymized `Brand-XX` corresponds to a large or specialty manufacturer.
5. **Companion coding-agent pilot is `n=1`**: The build-time engineering guardrail observation in the Appendix below is a single-ticket (`n=1`) pilot anecdote, not a controlled multi-task study.
6. **Structured brand constraint (no text brand inference)**: Brand is matched via a structured `brand_req` field (names scrubbed from text), so text-based brand inference is out of v1 scope.

---

## Appendix: Companion FDE Agent Skill & `n=1` Coding-Agent Pilot

[`skills/b2b-quoting-fde/SKILL.md`](skills/b2b-quoting-fde/SKILL.md) packages the runtime safety protocol and build-time FDE guardrails as an optional, zero-dependency Agent Skill (compatible with Claude Code, Codex, Cursor, Gemini CLI, and Antigravity):

- **Part 1 — Runtime Quotation Safety Protocol** *(evaluated on all `726` queries in Row 5 above)*: Three-state selective abstention (`auto_accept` / `needs_human` / `no_match`), hard constraints that never relax silently, source anchoring, uncached formula safety, and strict JSON output invariants.
- **Part 2 — Build-Time FDE Engineering Guardrails** *(optional coding-agent checklist)*: General Rule + Positive + Counterexample discipline, static `tokenize` gate against domain literal hardcoding, anti-gaming regression locks, legacy ERP plugin architecture, cross-feature contract matrix / SSOT, and whole-row content SHA-256 caching.

> **`n=1` Pilot Observation (Anecdotal — Non-Statistical)**: In one blinded side-by-side coding test on an identical 9,500-SKU B2B quotation ticket (same model, toggling only `SKILL.md`), the vanilla coding agent hardcoded Chinese product strings (`PE`/`PPR`/`球阀`) and `DN→De` tables inside Python code, used an integer counter + Redis cache, and silently defaulted `None` inside Excel `=SUM()` formulas to `Decimal("0")`. With `SKILL.md` loaded, the agent produced table-driven matching + a `tokenize` literal gate, whole-row SHA-256 cache keys, strict `None` formula escalation + an independent arithmetic audit script, anti-gaming safety metrics, and a 4×4 cross-feature contract matrix. Because `n=1`, treat this strictly as a qualitative pilot illustration rather than a statistical claim.

---

## Citation

```bibtex
@misc{b2b_abstention_evals_2026,
  title        = {b2b-abstention-evals: Selective Abstention and Asymmetric Error Cost in B2B SKU Matching (v1: Industrial Piping)},
  author       = {SwimMonkey233},
  year         = {2026},
  howpublished = {\url{https://github.com/SwimMonkey233/b2b-abstention-evals}}
}
```

## License & Open-Source Dependencies

Released under the **MIT License**. Built on [`ir-measures`](https://github.com/terrierteam/ir_measures) (Apache-2.0), [`rank-bm25`](https://github.com/dorianbrown/rank-bm25) (Apache-2.0), [`jieba`](https://github.com/fxsjy/jieba) (MIT), and [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT, optional).
