# RAG transfer and STPP failure-location analysis

This experiment tests fixed-power Mass-Aware Attention (MAA) in RAG and locates
the operation that prevents its effect from reaching the predictor state in
STPP.  RAG uses task-preserving validation selection and obtains a positive
representation-recovery result at p=1.1 while keeping the untouched-test task
change small and nonsignificant; STPP is an architecture-dependent result.

- `run_rag.py` tests what happens when the second copy of an exactly duplicated
  passage is excluded from attention.
- `run_rag_heldout.py` selects p using a disjoint validation split, then retrains
  only p=1 and the selected p before opening the untouched test split.
- `run_rag_task_preserving.py` selects the strongest recovery setting among
  powers whose validation task AUC is at least the p=1 mean.
- `run_stpp.py` compares the reference post-norm encoder with a pre-norm control
  and measures local-density recovery before and after normalization and latent
  compression.

The scripts write machine-readable results to `outputs/`.  They use the same
processed datasets and reference wrappers as `cross_domain_model_validation`.
The consolidated interpretation and numerical deltas are reported in
`analysis.md`.
