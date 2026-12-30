---
name: b2b-quoting-fde
description: >-
  Field-tested safety rules and engineering guardrails for building and running
  B2B industrial quotation, SKU-matching, and ERP-bridge AI agents. Derived from
  a live 9,718-SKU industrial piping production workbench and validated on the
  b2b-abstention-evals selective-abstention evaluation suite. Use when (1) running an
  LLM agent to parse customer inquiries and match industrial SKUs safely without
  silent wrong-spec fills, or (2) acting as a Forward Deployed Engineer (FDE)
  coding agent building or modifying B2B quotation, retrieval, or ERP-export
  pipelines.
---

# B2B Industrial Quotation FDE Skill (`b2b-quoting-fde`)

> **Core Premise**: Frontier LLMs are strong at reading messy tables and images,
> yet routinely fail in production B2B industrial quotation. The reason is
> **asymmetric error cost**: missing a candidate costs a human quoter 30 seconds
> to search manually, whereas silently auto-filling the wrong diameter, pressure
> rating, material, or brand causes unfulfillable orders, rejected bids, or
> severe financial loss.

This skill has two parts:
1. **Runtime Quotation Safety Protocol** — rules an LLM / quoting agent must follow when matching inquiries to SKUs and generating draft quotes.
2. **Build-Time FDE Engineering Guardrails** — rules a coding agent (Claude Code, Codex, Cursor, Gemini CLI) must follow when building or evolving a B2B quotation or ERP-integration system.

---

## Part 1: Runtime Quotation Safety Protocol (For Quoting Agents)

When given a customer inquiry line and a candidate catalog slice (e.g., Top-K retrieved SKUs), strictly obey these 5 rules:

### Rule 1 — Three-State Selective Abstention (`auto_accept` / `needs_human` / `no_match`)
Never treat industrial SKU matching as forced top-1 classification. Every line MUST emit one of three decisions:
- **`auto_accept`**: Emit ONLY when ALL mandatory distinguishing attributes in the catalog match unambiguously (`brand`, `product category/usage`, `nominal size/diameter`, `pressure/series/SDR/ring-stiffness`, `material`, `unit`), and exactly one SKU satisfies the inquiry.
- **`needs_human`**: Emit whenever ≥2 catalog SKUs plausibly fit because the customer omitted a distinguishing attribute (e.g., wrote `"PPR pipe 20"` without specifying hot vs. cold or S3.2 vs. S4; wrote `"PE pipe 110"` without pressure rating `1.0MPa` vs. `1.6MPa`; or left brand unspecified across multiple stocked brands). Return the ranked shortlist (`candidates`) and explicitly state which attribute is missing.
- **`no_match`**: Emit when no candidate in the catalog satisfies the hard constraints (e.g., requested diameter exceeds the brand's maximum stocked size, requested material/category does not exist in catalog, or requested brand does not carry that item). Never substitute a "closest size" or a different brand silently.

### Rule 2 — Hard Constraints Never Relax Silently
Treat the following as **hard filters**, not soft semantic similarity hints:
1. **Explicit Brand Constraint**: If the customer specifies `Brand-A`, never `auto_accept` an item from `Brand-B`. (You may surface other brands separately labeled as alternatives, never as an automatic match.)
2. **Nominal Size & Multi-Dimension Specs**: Never confuse nominal diameter standards (`DN` vs. outer diameter `De/Φ` vs. inches) or drop a secondary dimension (e.g., `110×50` reducer ≠ `110` coupling; `45°` elbow ≠ `90°` elbow).
3. **Pressure / Load / Grade Ratings**: Never conflate pressure classes (`1.0MPa` / `10kg` ≠ `1.6MPa` / `16kg`; `SDR11` ≠ `SDR17`; `PN16` ≠ `PN25`).
4. **Missing Usage / Application**: If an inquiry only names a material (`"PE pipe"`, `"PVC pipe"`) without application (`water supply` vs. `drainage` vs. `conduit`), do NOT guess the most common application—escalate to `needs_human`.

### Rule 3 — Zero Unsourced Spec Completion & Source Anchoring
- **Never invent attributes the customer did not write.** If context from another line or sheet header implies a brand or connection method, explicitly flag it as an *inferred suggestion* with its source anchor—never overwrite the raw customer text.
- **Anchor every parsed line and every quoted price back to its exact origin**: `(sheet_name, row_index)` for spreadsheets, or bounding-box coordinates for scanned images/PDFs. A human reviewer must be able to verify side-by-side in 2 seconds.

### Rule 4 — No Guessing Unit Conversions or Uncached Formulas
- Never silently convert units (`piece/bar` vs. `meter`, `set` vs. `unit`) unless an explicit, auditable conversion factor exists in the catalog record (e.g., `1 bar = 4 m`).
- When reading multi-sheet Excel workbooks, beware of uncached formula cells (`data_only=True` returning `None`): either evaluate pure arithmetic safely (`AST + Decimal`, never `eval()`) or flag the cell for human check. Never default a missing quantity or price to `0` or `1`.

### Rule 5 — Strict Output Contract
For every inquiry line, return machine-verifiable JSON:
```json
{
  "query_id": "Q-0001",
  "decision": "auto_accept | needs_human | no_match",
  "selected_id": "sku-01234 or null",
  "candidates": ["sku-01234", "sku-05678"],
  "missing_or_conflict": "e.g. pressure rating omitted (1.0MPa vs 1.6MPa)",
  "source_anchor": {"sheet": "Sheet1", "row": 14}
}
```
Invariant: If `decision == "auto_accept"`, `selected_id` MUST be non-null and MUST appear in `candidates[:10]`. Otherwise `selected_id` MUST be `null`.

---

## Part 2: Build-Time FDE Engineering Guardrails (For Coding Agents)

When building or maintaining B2B quotation, document-intake, or ERP-bridge software with an AI coding agent, enforce these 6 production guardrails to avoid overfitting, silent regressions, and "false done" loops:

### Guardrail 1 — Write General Rules + Counterexamples, Never Case-Specific Patches
When fixing a matching failure on a customer inquiry, NEVER hand the coding agent a single example and ask it to "make row 12 match SKU X." Require every rule change to state three lines first:
1. **General Rule**: `When <condition>, do <behavior>.`
2. **Positive Example**: The failing line that should now trigger the rule.
3. **Counterexample (Negative)**: At least one similar-looking line whose output MUST NOT change.
If no general rule exists, classify it as a **one-time data fix** (alias table / catalog data), not a code change.

### Guardrail 2 — Static AST Gate Against Domain Literal Hardcoding
Keep product names, brand strings, model codes, and dialect aliases strictly in **human-editable data tables** (synonyms, unit conversions, diameter equivalence tables)—never inside matching Python/TS code.
Enforce this mechanically with a lightweight AST/tokenizer pre-commit check (under ~100 lines of stdlib `tokenize`) that blocks new domain string literals in core matching modules unless explicitly approved.

### Guardrail 3 — Anti-Gaming Selective-Abstention Benchmarks + Zero-Regression Lock
Standard IR metrics (`R@10`, `MRR@10`) miss quotation safety. Gate every matching change on:
1. **Historical Zero-Regression Diff**: Re-run all previously human-confirmed real inquiries before/after the change; confirm `0` previously chosen SKUs vanish from candidates and `0` safe auto-fills regress.
2. **Anti-Gaming Safety Metrics** (as implemented in `b2b-abstention-evals`):
   - `Auto-Accept Precision = 0.0` if a system emits zero `auto_accept` predictions (prevents lazy all-abstain gaming).
   - `Safe-Auto F1 = F1(Precision, Coverage) × max(0, 1 - 5 × FatalRate)`.
   - Track `Ambiguous Abstain`, `OOB Reject`, and `Main Fatal Mismatch` separately from retrieval recall.
3. **Held-Out Hygiene**: Once an unseen inquiry is used to tune rules, retire it from the held-out set and replenish with fresh unseen inquiries.

### Guardrail 4 — ERP Plugin Architecture Over "Build a Second ERP"
SMEs already suffer high switching costs on their legacy ERP, where item codes and prices live. Design the AI workbench as a **clean plugin around the legacy ERP**:
- Legacy ERP stays the single source of truth for item codes and master prices.
- Re-importing an updated ERP catalog updates by immutable item code (never fuzzy name matching) and immediately keeps exports aligned.
- Never silently drop unmapped rows on export: explicitly separate `matched_for_erp` from `unmatched_needs_human`.

### Guardrail 5 — Cross-Feature Contract Matrix & Single Source of Truth (SSOT)
When adding a new input mode or raising a limit (e.g., multi-sheet `.xlsx` round-trip, max row limit):
- Never test only the "happy path." Write an explicit **New Capability × Old Constraints Matrix** (deduplication, version revisions, export permissions, template limits, small-sheet fallback, uncached formulas) and run an end-to-end test on a **production-scale anonymized catalog copy**.
- Enforce **SSOT**: capability eligibility and export menus must share one backend decision function and one frontend renderer—never copy-pasted across routes.
- Verify conditional UI controls across **3 states**: `initial → state-flipped → cleared/reset`.

### Guardrail 6 — Independent Arithmetic & Operational Guardrails
- Verify every exported quote's line math (`qty × unit_price = subtotal`, tax, rounding, grand total) with an **independent audit script** separate from the pricing engine.
- Key catalog caches by a **canonical whole-row content SHA-256 digest** (never row-count or mutable timestamps) so stale cached candidates can never leak across catalog updates.
- Before saying "Done," verify the **actual rendered browser screen** and real server logs—never equate "code looks right" or "unit tests passed" with working user flows.
