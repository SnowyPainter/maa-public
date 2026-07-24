# Cross-domain failure discovery

This experiment precedes model training. It asks whether count/support variation
that exact sum-one attention can collapse is present and target-relevant in each
domain. It contrasts the `p=1` collision with the separation induced by
`p in {1.1, 1.2, 1.3}` under an identical-evidence controlled construction.

The output is a discovery map, not yet evidence that a trained reference model
uses the recovered signal. Conditions with a positive signal advance to the
model-level intervention stage; conditions without one are retained as scope
boundaries.

```bash
/opt/conda/bin/python experiments/cross_domain_failure_discovery/run.py
```
