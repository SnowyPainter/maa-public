# Native MTPP task metrics

This experiment trains the reference AttNHP and THP attention encoders with a
conditional temporal point-process likelihood rather than a mark-only
classification loss.  It reports the task metrics conventionally used in MTPP
evaluation together with recovery from the same predictor-facing state:

- per-event point-process log-likelihood / NLL;
- next-mark NLL and accuracy;
- next-event-time MAE and RMSE;
- linear recovery of whole-history, recent-32, and recent-8 candidate-mark
  occurrence counts.

The observed-event intensity and the integrated total intensity over the final
inter-event interval form the likelihood.  Monte Carlo time samples approximate
the integral.  Expected next-event time is obtained by numerically integrating
the conditional survival function.  Inter-event times are scaled by the
training-gap standard deviation.

```bash
/opt/conda/bin/python experiments/mtpp_native_metrics/run.py \
  --models AttNHP THP --dataset stackoverflow \
  --powers 1 1.3 --seeds 7 17 29 \
  --train-limit 12000 --test-limit 3000 --epochs 4 \
  --train-mc 8 --eval-mc 24 --time-grid 40
```

The committed report is `outputs/native_metrics.csv`.  Power 1 is standard
attention and power 1.3 is MAA.  All comparisons use matched data, seeds,
hidden dimensions, optimization, and numerical integration settings.
