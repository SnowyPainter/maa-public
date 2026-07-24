# Mass-Aware Attention experiments

This repository keeps the proposed adapters and experiments under version
control while using the original authors' implementations as reference
backbones. The upstream repositories live in `external/`, which is intentionally
ignored by Git.

## Reproduce the reference-model setup

From the repository root, download the exact upstream revisions used by the
experiments:

```bash
/opt/conda/bin/python scripts/setup_external.py
```

The script installs the reference implementations for AttNHP/THP, FiD, xERTE,
RE-NET, Neural STPP, and DeepSTPP. Every repository is pinned to a commit rather
than a moving branch. Existing directories are verified and are never
overwritten.

Verify a prepared workspace without downloading anything:

```bash
/opt/conda/bin/python scripts/setup_external.py --check
```

Then run the relevant experiment from the repository root. For example:

```bash
/opt/conda/bin/python experiments/mtpp_native_metrics/run.py \
  --models AttNHP THP --dataset stackoverflow \
  --powers 1 1.3 --seeds 7 17 29
```