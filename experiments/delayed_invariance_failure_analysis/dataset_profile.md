# Dataset failure profile

The profile uses the exact final 32,768-event chronological window and 70/30 split used by the experiment.

| Dataset | #src | #dst | #pairs | repeat events | unseen held-out pairs | top-1 dst share | dst JS | history=50 | dst history=50 |
|---|---|---|---|---|---|---|---|---|---|
| lastfm | 614 | 991 | 14343 | 56.2% | 50.7% | 1.9% | 0.119 | 79.3% | 32.6% |
| mooc | 1486 | 97 | 16716 | 49.0% | 90.2% | 9.1% | 0.032 | 16.9% | 100.0% |
| wikipedia | 3340 | 841 | 5769 | 82.4% | 32.0% | 1.5% | 0.291 | 35.2% | 52.6% |

`unseen held-out pairs` is the fraction of evaluation edges whose ordered source–destination pair never occurs in train. `dst JS` is Jensen–Shannon divergence between train and held-out destination distributions. These descriptors diagnose generalization pressure; they do not by themselves establish causality.
