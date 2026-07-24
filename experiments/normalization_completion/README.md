# Mass-Aware Attention

Softmax makes normalized temporal aggregation invariant to repeated evidence. For
stable masses $m_i=\exp(a_i-\max_j a_j)$, use

\[
A_p(X)=\frac{\sum_i m_i v_i}{\lVert m\rVert_p}.
\]

Writing normalized attention as $\alpha=m/\lVert m\rVert_1$ gives
$A_p=A_1/\lVert\alpha\rVert_p$. The factor $1/\lVert\alpha\rVert_p$ reflects
the effective number of attended inputs and converts it into an input-dependent
output scale.
Replicating an attended motif $r$ times gives
$A_p(X^{(r)})=r^{1-1/p}A_p(X)$: $p=1$ has exact multiplicity invariance, while
$p>1$ transfers multiplicity into output amplitude.

The model still uses only the original future-link loss. It adds no parameter,
hidden dimension, statistic target, auxiliary head, or probe feature. Recovery
is measured afterward from the same-dimensional frozen hidden representation.
For GraphMixer, internal token mixers are unchanged and the normalization is applied
only to the final temporal aggregation boundary.

```bash
/opt/conda/bin/python experiments/delayed_invariance_failure_analysis/audit_history_routing.py
/opt/conda/bin/python experiments/normalization_completion/run_delayed_invariance.py \
  --output-root experiments/normalization_completion/outputs/corrected --resume
/opt/conda/bin/python experiments/normalization_completion/analyze_invariance_curriculum.py \
  --output-dir experiments/normalization_completion/outputs/corrected
```

The routing audit must pass before training: every identifiable held-out row
must match the query source history and mask exactly. The validated results are
written under `outputs/corrected`.

The evaluation is a four-cell audit: baseline $Z_B$, post-hoc
$(Z_B,c_B)$, proposed $Z_P$, and $(Z_P,c_P)$. The main effect is
$R(Z_P)-R(Z_B)$; the post-hoc-controlled effect is
$R(Z_P,c_P)-R(Z_B,c_B)$.

## Schedule ablation

The pilot compares fixed powers, the forward schedule, and the reverse schedule
on CRAFT–LastFM, CRAFT–Wikipedia, TGAT–MOOC, and GraphMixer–LastFM. Reverse
weights are evaluated both at their native endpoint and at the same inference
power as forward, separating training order from inference normalization.

```bash
/opt/conda/bin/python experiments/normalization_completion/run_schedule_ablation.py \
  --schedules fixed_1p1,fixed_2,reverse \
  --output-root experiments/normalization_completion/outputs/schedule_ablation_runs \
  --resume

/opt/conda/bin/python experiments/normalization_completion/analyze_schedule_ablation.py \
  --runs experiments/normalization_completion/outputs/schedule_ablation_runs \
  --output-dir experiments/normalization_completion/outputs/schedule_ablation
```

Fixed $p=1$ and forward $2\rightarrow1.1$ reuse the corresponding cells from
the validated main matrix. The primary endpoints are AUC, shared linear
recovery, post-hoc-controlled linear recovery, and context margin; ExtraTrees
is secondary. In the four-condition pilot, forward is not significantly better
than fixed $p=1.1$ or common-endpoint reverse, so the evidence supports
normalization-power selection but not a trajectory-specific advantage.

## Held-out power selection

The complete grid contains powers `1, 1.02, 1.05, 1.1, 1.2, 2` for all four
models, three datasets, and three seeds. For each leave-one-dataset-out or
leave-one-model-out fold, the paper-aligned rule retains candidates whose mean
selection-fold AUC is at least the `p=1` baseline, then chooses the candidate
with the highest selection-fold shared linear recovery (breaking ties toward
the smaller power). No result from the held-out task participates in selection.
An AUC-only selection policy is emitted as a control.

The completed grid, selection traces, condition-level effects, and aggregate
results are stored in `outputs/leave_one_out_power`. Recompute them with
`analyze_leave_one_out_power.py` after passing the directories containing the
fixed-power `summary.csv` files via `--sweep-runs`.
