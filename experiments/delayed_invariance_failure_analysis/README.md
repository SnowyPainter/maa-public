# Delayed-invariance failure analysis

This experiment characterizes the conditions in which delayed invariance does
not improve either link performance or representation recovery. It does not
change the link-loss objective, add statistic supervision, append coordinates,
or tune on recovery. All reported conditions use the validated query-source
history input.

1. **Inference-scale effect:** evaluate the same trained checkpoint with
   `p=1.0` and `p=1.1`.
2. **Optimization-path effect:** compare curriculum-trained weights at `p=1.0`
   against baseline-trained weights at `p=1.0`.
3. **Scale-hysteresis effect:** trace attention gain, effective evidence count,
   context norm, representation norm, train loss, and held-out AUC at every
   epoch. A model that adapts to the large early scale may not recover when the
   normalization is annealed.
4. **Late-epoch effect:** compare each run's best-to-final decline after
   subtracting the same decline in the paired baseline.
5. **Recovery/performance separation:** measure ExtraTrees and linear recovery
   at both `p=1.0` and `p=1.1` on the same weights.

Variants isolate fixed normalization, the full curriculum, exact return to
softmax, a short curriculum, and a milder `1.5 -> 1.1` curriculum. Statistics
remain post-hoc probe targets. MOOC's held-out events all have the maximum
50-event source history, so history-length strata are intentionally not used as
causal evidence there; effective evidence count and norm trajectories remain
informative.

```bash
/opt/conda/bin/python experiments/delayed_invariance_failure_analysis/run_matrix.py

# or run one diagnostic cell
/opt/conda/bin/python experiments/delayed_invariance_failure_analysis/run.py \
  --dataset mooc --model GraphMixer --seed 17 --variant curriculum_2_to_1p1

/opt/conda/bin/python experiments/delayed_invariance_failure_analysis/audit_history_routing.py
/opt/conda/bin/python experiments/delayed_invariance_failure_analysis/profile_datasets.py

/opt/conda/bin/python experiments/delayed_invariance_failure_analysis/analyze.py
```

The analyzer writes:

- `failure_report.md`: the AUC boundary, probe-specific recovery boundary,
  architecture-level effects, and statistic-wise GraphMixer diagnosis;
- `history_routing_audit_corrected.csv`: exact query-source history and mask validation;
- `dataset_profile.{csv,md}`: pair novelty, destination concentration, and
  source/destination history saturation under the exact chronological window.
