# Cross-domain model validation

This experiment tests MAA at the predictor-facing attention boundary of trained
reference models. Every comparison keeps the hidden dimension, predictor,
training objective, and probe inputs fixed. The three endpoints are primary task
performance, linear recovery from the same hidden representation, and behavioral
sensitivity to controlled evidence interventions.

Start with the MTPP pilot:

```bash
/opt/conda/bin/python experiments/cross_domain_model_validation/run_mtpp.py \
  --models AttNHP THP --datasets stackoverflow retweets --powers 1 1.1 1.2 1.3
```

The complete validation commands are:

```bash
/opt/conda/bin/python experiments/cross_domain_model_validation/run_mtpp.py \
  --models AttNHP THP --datasets stackoverflow --powers 1 1.3 --seeds 7 17 29

/opt/conda/bin/python experiments/cross_domain_model_validation/run_rag.py \
  --powers 1 1.02 --seeds 7 17 29

# ICEWS14: power fixed by its pilot.
/opt/conda/bin/python experiments/cross_domain_model_validation/run_tkg.py \
  --datasets icews14 --powers 1 1.2 --seeds 7 17 29 --eval-split test

# ICEWS18: choose the relaxation strength on validation only.
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
/opt/conda/bin/python experiments/cross_domain_model_validation/run_tkg.py \
  --datasets icews18 --powers 1 1.02 1.05 --seeds 7 17 29 \
  --eval-split valid --deterministic --output-stem tkg_icews18_validation

# Retrain and evaluate only the selected p=1.02 on the untouched test split.
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
/opt/conda/bin/python experiments/cross_domain_model_validation/run_tkg.py \
  --datasets icews18 --powers 1 1.02 --seeds 7 17 29 \
  --eval-split test --deterministic --output-stem tkg_icews18_test

/opt/conda/bin/python experiments/cross_domain_model_validation/run_stpp.py \
  --datasets earthquake --powers 1 1.1 --seeds 7 17 29

/opt/conda/bin/python experiments/cross_domain_model_validation/analyze.py
```

`outputs/paired_summary.csv` is the compact paired report. MTPP uses next-mark
prediction, TKG reports ranks within xERTE's visited subgraph, RAG is a
supporting-evidence-completeness diagnostic rather than answer EM, and STPP uses
the reference likelihood. These endpoint labels prevent diagnostic results from
being presented as full benchmark replacements.

xERTE combines CUDA sparse reductions with top-k subgraph expansion, so its
training path is sensitive to reduction order even when random seeds match.
The ICEWS18 validation and test commands therefore enable PyTorch deterministic
algorithms and a fixed cuBLAS workspace. Repeating the complete test command in
an independent process must produce an identical output CSV before the result
is used for comparison.
