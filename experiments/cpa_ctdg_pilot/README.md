# CPA versus MAA CTDG pilot

This matched pilot asks whether MAA offers anything beyond explicitly restoring
cardinality.  It implements the two fixed CPA operators from Zhang and Xie
(IJCAI 2020): f-Scaled multiplies the attention aggregate by the valid input
count, and f-Additive adds the unweighted value sum.  Both are compared with
standard attention and fixed-power MAA using the same hidden dimension, link
loss, probe protocol, and predictor-facing representation.

```bash
/opt/conda/bin/python experiments/cpa_ctdg_pilot/run.py \
  --condition CRAFT:lastfm --seeds 7 17 29
/opt/conda/bin/python experiments/cpa_ctdg_pilot/run.py \
  --condition TGAT:mooc --seeds 7 17 29 --resume
/opt/conda/bin/python experiments/cpa_ctdg_pilot/analyze.py
```

The pilot deliberately uses fixed f-Scaled and f-Additive CPA rather than the
learned-MLP variants: it tests the specific alternative that MAA is merely
putting an explicit count back into the representation.  Results are written
to `outputs/comparison.csv`; per-statistic probe results remain in
`outputs/probe_results.csv`.
