# Explicit-cardinality control across domains

The experiment compares standard attention, fixed f-Scaled CPA, fixed
f-Additive CPA, and MAA in two representative cases from each domain:

- CTDG: CRAFT–LastFM and TGAT–MOOC (from `cpa_ctdg_pilot`)
- MTPP: AttNHP–StackOverflow and THP–StackOverflow
- TKG: xERTE–ICEWS14 and xERTE–ICEWS18

All variants retain the original hidden dimension and task objective. CPA alone
receives the valid input cardinality or unweighted value sum. MAA receives no
additional count feature and uses the already selected power for each domain.

```bash
/opt/conda/bin/python experiments/cpa_cross_domain/run_mtpp.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
/opt/conda/bin/python experiments/cpa_cross_domain/run_tkg.py --deterministic
/opt/conda/bin/python experiments/cpa_cross_domain/analyze.py
```

The deterministic flag is required for xERTE because sparse CUDA reductions
feed a top-k subgraph expansion. The final ICEWS18 baseline, CPA, and MAA
comparisons must use this path.
