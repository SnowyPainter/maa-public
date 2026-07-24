# Delayed-invariance failure analysis

All results use the validated query-source temporal history. Predictive degradation and recovery failure are analyzed separately because AUC can improve while temporal information is redistributed within the hidden representation.

## Performance boundary

| Model | Dataset | Seed | ΔAUC |
|---|---|---:|---:|
| CRAFT | LastFM | 17 | -0.01140 |
| TGAT | MOOC | 7 | -0.00915 |
| TGAT | MOOC | 17 | -0.00851 |
| TGAT | LastFM | 7 | -0.00042 |

AUC improves in 32/36 conditions. Negative changes range from -0.00042 to -0.01140, while the aggregate mean is +0.00597.

ΔAUC is not monotonically coupled to recovery. Its exploratory Spearman correlation is -0.342 (p=0.041) with shared ExtraTrees ΔR² and -0.119 (p=0.488) with shared linear ΔR².

## Recovery boundary

| Model | ΔAUC | Shared ExtraTrees ΔR² | Shared linear ΔR² | Beyond-posthoc ExtraTrees ΔR² | Beyond-posthoc linear ΔR² |
|---|---:|---:|---:|---:|---:|
| CRAFT | +0.00505 | +0.00793 | +0.04176 | -0.00490 | +0.02103 |
| DyGFormer | +0.00861 | -0.00201 | +0.01722 | -0.00093 | +0.01697 |
| GraphMixer | +0.00590 | -0.00498 | -0.00159 | -0.00446 | -0.00392 |
| TGAT | +0.00433 | +0.01839 | +0.01621 | +0.02653 | +0.02268 |

The aggregate linear gains are significant in both the shared representation (+0.01840; Holm p=0.00923) and beyond the post-hoc exposure control (+0.01419; Holm p=0.00923). ExtraTrees gains are not significant and split evenly between 18 positive and 18 negative conditions.

### GraphMixer statistic redistribution

| Probe | Statistic | Mean ΔR² |
|---|---|---:|
| extra_trees | density | -0.02656 |
| extra_trees | preferential_attachment | -0.01967 |
| extra_trees | temporal_granularity | +0.00713 |
| extra_trees | periodicity | +0.00500 |
| extra_trees | persistence | -0.00354 |
| extra_trees | recency | -0.00280 |
| extra_trees | pair_frequency | +0.00062 |
| extra_trees | homophily | +0.00000 |
| ridge | preferential_attachment | +0.07503 |
| ridge | temporal_granularity | -0.06308 |
| ridge | density | -0.01833 |
| ridge | persistence | -0.00986 |
| ridge | pair_frequency | +0.00873 |
| ridge | recency | -0.00797 |
| ridge | periodicity | +0.00275 |
| ridge | homophily | +0.00000 |

GraphMixer is the clearest recovery boundary case. Its AUC improves in all nine conditions, but both probe families and both post-hoc-controlled model averages are negative. The statistic-wise changes show redistribution rather than uniform information loss: some directions improve while granularity, density, or recency directions are compressed.

## Diagnosis

1. Predictive degradation is limited to four conditions, while 32 conditions improve and the aggregate effect is positive.
2. The reliable aggregate recovery effect is linear accessibility; nonlinear ExtraTrees recovery is heterogeneous.
3. Recovery gains are statistic- and architecture-dependent rather than a uniform expansion of all temporal information.
4. GraphMixer remains the explicit boundary case: better prediction does not imply broader recovery in its hidden representation.
