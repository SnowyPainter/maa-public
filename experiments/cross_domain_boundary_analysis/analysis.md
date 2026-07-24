# RAG transfer and STPP failure-location analysis

## Question

The experiment evaluates p as the control parameter of the Lp family.  RAG uses
a disjoint validation split to select p and an untouched test split for the final
comparison.  STPP identifies the exact operation after which the MAA effect
disappears in the reference architecture.

## RAG: more attended tokens do not necessarily mean more supporting facts

FiD applies decoder cross-attention over tokens from all retrieved passages.
HotpotQA completeness, however, depends on whether two passages provide the two
different facts needed for an answer.  Duplicating one passage increases the
number of attended tokens without adding a fact.

We compared raw FiD inputs with a controlled exact-duplicate mask that retains
only the first copy of an identical passage.  Model fitting, probe fitting, p
selection, and test used disjoint 60/15/10/15 percent splits.  Recovery-only
selection preferred p=1.2 but also reduced validation task AUC.  The final
task-preserving rule retained powers whose mean validation task AUC was at least
the p=1 mean and then maximized duplicate-masked linear recovery.  This selected
p=1.1 from {1.02, 1.05, 1.1, 1.2} before opening the untouched test split.

| Held-out endpoint | p=1 | MAA p=1.1 | Delta |
|---|---:|---:|---:|
| Raw complete–partial task AUC | 0.61353 | 0.60906 | -0.00447 (-0.73%), two-sided p=1.0 |
| Raw complete–partial linear AUC | 0.58519 | 0.59168 | +0.00649 (+1.11%) |
| Duplicate-masked complete–partial linear AUC | 0.58482 | **0.78967** | **+0.20484 (+35.03%), 5/5, one-sided p=0.03125** |
| Duplicate-masked complete–duplicate linear AUC | 0.58482 | **0.78965** | **+0.20483 (+35.02%), 5/5, one-sided p=0.03125** |

An exact duplicate is defined by identical tokenizer input IDs.  The HotpotQA
duplicate condition copies the first supporting passage into the second passage
slot.  The mask retains the first copy and excludes the copied tokens from
cross-attention.  This separates the effect of repeating the same fact from the
effect of supplying an additional passage.

After masking, complete inputs retain four passages, whereas partial and
duplicate inputs retain three because one literal copy is removed.  The masked
binary target therefore coincides with retained passage count.  Its recovery
measures whether Z preserves the difference between three and four non-identical
passages; it does not by itself establish recovery of semantic complementarity.

The held-out result establishes the RAG finding: after literal copies are
excluded, recovery of the retained-passage-count distinction improves by 35.03%
in all five seeds and passes the paired one-sided Wilcoxon test.  When all
conditions retain four passages, complete--partial and complete--duplicate
recovery increase only slightly and non-significantly.  Raw diagnostic task AUC
changes by only -0.00447 (-0.73%) with a two-sided p-value of 1.0.  Thus the
task-preserving rule retains the large count-accessibility gain in Z without a
statistically detectable task change, but it does not establish improved
semantic-completeness reasoning.

## STPP: MAA creates a signal that post-norm removes

DeepSTPP uses a post-norm `TransformerEncoderLayer`, then projects the encoder
state into a 24-dimensional latent variable consumed by its intensity decoders.
We measured local-density recovery at five stages and compared standard
post-norm, a pre-norm control, and a post-norm gate-bypass diagnostic.

Under the reference post-norm encoder, moving from p=1 to p=1.1 increased
recovery at the last attention output in all three seeds, but the gain disappeared
immediately after normalization and became negative at the predictor state.

| Reference post-norm stage | Mean delta R2 | Positive seeds |
|---|---:|---:|
| Last attention output | **+0.03165** | **3/3** |
| After first post-attention norm | -0.00349 | 1/3 |
| Encoder output | -0.00211 | 1/3 |
| Latent parameters | -0.00879 | 0/3 |
| Predictor-facing Z | **-0.01467** | **0/3** |

These measurements locate the failure.  Local-density recovery increases in the
last self-attention output.  After the residual addition and LayerNorm, the gain
disappears.  After projection into the 24-dimensional latent state, recovery is
lower than the baseline.

### What makes it work

Changing only the normalization order to pre-norm allows the attention scale to
travel through the residual stream.  A mild p=1.05 was the stable point in the
tested sweep.

| Pre-norm p=1.05 versus pre-norm p=1 | Mean delta | Improved seeds |
|---|---:|---:|
| Last attention-output recovery | +0.02099 | 3/3 |
| Latent-parameter recovery | +0.03259 | 3/3 |
| Predictor-facing Z recovery | **+0.03067** | **3/3** |
| NELBO (lower is better) | **-0.07467** | **3/3** |

The stronger p=1.1 increased intermediate recovery but did not preserve the same
task trade-off.  Multiplying the MAA-derived scale into the state after post-norm
also increased latent recovery at larger powers, but degraded NELBO and was not
consistent at Z.  In contrast, applying LayerNorm before self-attention and then
adding the MAA output to the residual without another immediate normalization
allowed the change to reach Z.

The pre-norm experiment does not show that pre-norm DeepSTPP dominates the
original post-norm reference.  It shows only that, within the same pre-norm
architecture, changing p from 1 to 1.05 improves both Z recovery and NELBO in all
three seeds.  For STPP, MAA must not be followed immediately by a LayerNorm that
removes the output-magnitude difference it creates.

## Resulting scope

- CTDG, MTPP, TKG, and RAG provide positive cross-domain representation evidence.
- In RAG, task-preserving validation selects p=1.1, improving recovery by
  35.03% in 5/5 test seeds after literal duplicate passages are excluded while
  raw diagnostic task AUC changes by -0.73% (two-sided p=1.0).
- In STPP, the reference post-norm encoder removes the MAA effect before the
  predictor state; pre-norm with mild power avoids that immediate removal.
- STPP remains conditional on changing the reference post-norm placement.
