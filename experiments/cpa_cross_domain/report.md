# Explicit-cardinality control: CPA versus MAA

All task changes are oriented so that positive is better: AUC for CTDG,
point-process NLL reduction for MTPP, and MRR for TKG. `Best CPA` independently
selects CPA-scaled or CPA-additive on each axis. All entries are
three-seed mean changes from standard attention.

| Domain · representative case | Evaluation axis | Best CPA Δ | MAA Δ | MAA−CPA |
|---|---|---:|---:|---:|
| **CTDG · CRAFT–LastFM** | Task: AUC | -0.00258 (scaled) | **+0.00293** | **+0.00550** |
|  | Recovery: shared linear R² | -0.00684 (additive) | **+0.01527** | **+0.02211** |
| **CTDG · TGAT–MOOC** | Task: AUC | -0.01582 (scaled) | **+0.00159** | **+0.01741** |
|  | Recovery: shared linear R² | **+0.12934 (scaled)** | +0.03166 | -0.09768 |
| **MTPP · AttNHP–StackOverflow** | Task: NLL reduction | -0.02067 (scaled) | **+0.04456** | **+0.06523** |
|  | Recovery: whole-history count R² | -0.02380 (additive) | **+0.00213** | **+0.02594** |
| **MTPP · THP–StackOverflow** | Task: NLL reduction | **+0.24629 (additive)** | +0.18438 | -0.06190 |
|  | Recovery: whole-history count R² | +0.08140 (additive) | **+0.08650** | **+0.00511** |
| **TKG · xERTE–ICEWS14** | Task: MRR | -0.00216 (scaled) | -0.00341 | -0.00125 |
|  | Recovery: pair recurrence R² | -0.06946 (additive) | **+0.00128** | **+0.07074** |
| **TKG · xERTE–ICEWS18** | Task: MRR | -0.01280 (scaled) | **-0.00047** | **+0.01233** |
|  | Recovery: pair recurrence R² | -0.07276 (additive) | **+0.00579** | **+0.07855** |

MAA exceeds the best explicit-cardinality control in four of six task cases
and five of six recovery cases. CPA can be powerful, but its effect is strongly
architecture-dependent: it creates a recovery/task trade-off in TGAT–MOOC,
helps THP, fails AttNHP and CRAFT, and severely reduces pair-recurrence recovery
in xERTE. MAA uses no count feature and is the more stable trade-off.

CTDG values reproduce the earlier power-sensitivity outputs to floating-point
precision. An independent MTPP rerun under the identical Monte Carlo and time
grid settings also reproduces the current values to floating-point precision.
For xERTE, the final ICEWS18 comparison uses deterministic PyTorch algorithms
and a fixed cuBLAS workspace because sparse CUDA reductions feed a top-k
subgraph expansion. Two independent complete baseline/MAA runs produce
identical CSV values and hashes. Under this path, pair-recurrence recovery rises
by 0.00579 (4.43%, 3/3 seeds), MRR changes by -0.00047 (-0.20%), and both CPA
variants incur substantially larger recovery and ranking losses.
