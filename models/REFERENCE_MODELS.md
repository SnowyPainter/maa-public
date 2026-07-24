# Cross-domain reference models

The modules in this directory are thin adapters around unmodified upstream
implementations in `external/`. They establish one invariant for the planned
MAA experiments: recovery is measured from a tensor already consumed by the
task predictor, never from an appended probe-only coordinate.

| Domain | Adapter | Upstream checkout | Metric-facing attention boundary |
|---|---|---|---|
| MTPP | `AttNHP` | `external/anhp-andtt` | history self-attention in `anhp/model/xfmr.py` |
| MTPP | `THP` | `external/anhp-andtt` | history self-attention in `thp/thp_testing/model/xfmr.py` |
| RAG | `FiD` | `external/FiD` | decoder cross-attention over passage encodings |
| RAG | `LEDEvidenceSelector` | installed `transformers` package | LED encoder attention feeding the span-evidence head |
| TKG | `XERTE` | `external/xERTE` | segment softmax over historical edges |
| TKG | `RENet` | `external/RE-Net` | reference-only boundary audit; its default RGCN+GRU predictor has no MAA-compatible weighted-sum attention |
| STPP | `NeuralSTPP` | `external/neural_stpp` | self-attention inside attentive CNF |
| STPP | `DeepSTPP` | `external/DeepSTPP` | Transformer encoder attention feeding latent intensity decoders |

Use `build_domain_model(name, **reference_constructor_arguments)` from
`models.domain_factory`. Imports are lazy at construction time so optional,
domain-specific dependencies do not affect the existing CTDG experiments.

Every adapter accepts `normalization_power`. The exact reference is `1.0` and
MAA is enabled with a value greater than one, e.g.:

```python
baseline = build_domain_model("THP", dataset=dataset, normalization_power=1.0, **config)
maa = build_domain_model("THP", dataset=dataset, normalization_power=1.1, **config)
```

Both variants return and expose the same-dimensional predictor representation.
MAA changes only the softmax at the documented weighted-sum boundary. It adds
no learned parameter, hidden coordinate, or statistic supervision.

RE-NET is retained as a faithful reference adapter but rejects `p>1`: its
default predictor does not contain the required attention-weighted value sum.
TiTer was also inspected as the planned replacement, but its softmax defines a
categorical action policy rather than an aggregation. Changing its denominator
would invalidate the policy distribution, so it is intentionally excluded from
MAA evaluation. xERTE is the valid TKG intervention model.

`tests/test_mass_aware.py` checks exact output/gradient equivalence at `p=1`,
unit Lp norm at `p>1`, segment normalization, and unchanged representation
dimensionality. Fused PyTorch multi-head attention is expanded only for the
`p>1` DeepSTPP path; its `p=1` path remains the untouched reference kernel.

The upstream repositories remain the source of truth. MAA changes should be
implemented as narrowly scoped attention-boundary substitutions and selected
with `normalization_power=1` for the exact reference baseline.

Run `python scripts/setup_external.py` from the repository root to download the
pinned upstream revisions, or add `--check` to verify an existing setup. The
script is the reproducible source of truth for repository URLs and commits;
`external/` itself remains excluded from Git.
