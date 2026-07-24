# CPA versus MAA CTDG pilot

All entries average three matched seeds. Deltas are relative to standard
attention trained from scratch under the same CTDG protocol.

| Condition | Method | ΔAUC | Shared linear ΔR² | Shared ExtraTrees ΔR² | ΔContext margin |
|---|---|---:|---:|---:|---:|
| CRAFT–LastFM | CPA-scaled | -0.00258 | -0.00802 (0/3) | -0.00127 | +0.00456 |
|  | CPA-additive | -0.00606 | -0.00684 (1/3) | +0.00111 | -0.01039 |
|  | **MAA** | **+0.00293** | **+0.01527 (3/3)** | **+0.02471 (3/3)** | **+0.00310** |
| TGAT–MOOC | CPA-scaled | -0.01582 | **+0.12934 (3/3)** | +0.13695 | **+0.22165** |
|  | CPA-additive | -0.03581 | +0.11676 (3/3) | **+0.14290** | -0.07456 |
|  | **MAA** | **+0.00159** | +0.03166 (3/3) | +0.02269 (3/3) | +0.06560 |

The pilot rejects the narrow explanation that MAA is equivalent to putting
the valid-input count back into attention. Explicit cardinality can produce a
larger broad-recovery increase, as in TGAT–MOOC, but the increase coincides
with a sizeable task loss. It can also fail to improve recovery, as in
CRAFT–LastFM. MAA is weaker and selective: it derives a bounded scale from the
learned attention distribution rather than treating every valid input as
equally contributing evidence. Across these six paired seeds MAA is the only
variant that improves both AUC and both recovery probes on average in both
conditions.

This is a two-condition pilot, not a complete CPA benchmark. The fixed CPA
variants answer the explicit-count control directly; a full comparison should
extend all four CPA variants and all 12 CTDG model–dataset cells.
