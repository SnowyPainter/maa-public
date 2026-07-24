# Cross-domain failure discovery: first-stage findings

## Question

Before asking whether MAA improves a trained model, this stage asks whether a
domain contains target-relevant evidence-count variation that exact sum-one
attention can collapse. Positive findings identify candidate problems for a
model-level intervention; they are not themselves evidence that a trained model
currently suffers from the failure or that MAA improves the primary task.

## Controlled comparison

For `c` exchangeable supporting items with the same attended value, exact
sum-one attention returns the same aggregate for every `c>0`. MAA returns
`c^(1-1/p)` times that value. We compare `p={1,1.1,1.2,1.3}` on 20,000 positive
and negative constructions per condition. `collision_rate_p1` is the fraction
for which both sides contain nonzero evidence and are therefore indistinguishable
under the controlled `p=1` aggregate.

Because `c^(1-1/p)` is monotone in `c` for every `p>1`, this first stage cannot
select among 1.1, 1.2, and 1.3 by ranking metrics. Larger `p` only increases the
amplitude separation here. Choosing `p` requires a trained-model experiment.

## Findings

### MTPP: strongest non-constructed discovery signal

Both datasets exhibit substantial collisions and strong next-mark count signal.
On Retweets, accumulated-support AUC rises from 0.515 at `p=1` to 0.703 for
`p>1`, while recent-32 support rises from 0.582 to 0.766. On StackOverflow the
corresponding changes are 0.579 to 0.801 and 0.692 to 0.821. The effect remains
for an eight-event burst window, so it is not only a sequence-length artifact.

Candidate claim after model-level confirmation: exact normalization can make a
marked point-process encoder insensitive to how often candidate-mark evidence
has accumulated, even though accumulated, recent, and burst support all predict
the next mark.

### RAG: a clean intervention, not yet a trained-model result

Every sampled HotpotQA example requires two distinct supporting passages, and
46.62% gain answer-string coverage when moving from the first supporting passage
to the complete supporting set. Exact normalized aggregation collapses the
controlled one-support versus two-support construction; every `p>1` separates
it. This is a particularly clean behavioral intervention, but its AUC of 1.0 is
construction-induced and must not be reported as model performance.

Candidate claim after FiD/LED confirmation: exact normalization can obscure
evidence completeness when multiple independent passages jointly support an
answer. Duplicating one passage must remain a negative control.

### TKG: broad accumulation/path signal with an explicit boundary

Global tail accumulation and two-hop historical path support are informative in
all three datasets. Their `p=1` collision rates range from 57.9% to 99.8%, while
`p>1` AUC ranges from 0.567 to 0.713. Relation-specific tail popularity is
positive on GDELT but has negative mean separation on ICEWS14 and ICEWS18. This
is a useful boundary: more relation-specific popularity is not universally
evidence for the true tail.

Candidate claim after xERTE/RE-NET confirmation: mass sensitivity is promising
for accumulated structural and multi-path support, not for indiscriminate
popularity amplification.

### STPP: strong local-density relevance but relatively few exact collisions

Next locations have greater local historical support than random global
locations. At the broadest tested radius, `p>1` AUC is 0.774 on Earthquake and
0.958 on Gowalla. Exact collision rates are only 1.8% and 5.0%, respectively,
much lower than in MTPP, RAG, or most TKG conditions. MAA may therefore have less
headroom from literal collision removal; any gain may instead come from graded
amplitude sensitivity.

Candidate claim after Neural STPP/DeepSTPP confirmation: local event density is
task-relevant, but STPP is a weaker test of exact collision frequency and should
be treated as a boundary/generalization domain rather than the lead result.

## Model-level experiments selected by this map

1. AttNHP and THP: accumulated, recent-32, and burst candidate-mark support.
2. FiD and LED: zero/one/two independent supports, plus duplicated-support and
   fixed-distractor controls.
3. xERTE and RE-NET: global accumulation and two-hop support; relation-specific
   popularity is retained as a negative/boundary condition.
4. Neural STPP and DeepSTPP: local-density interventions at all three radii,
   with spatially matched random controls.

For every model the endpoints are shared-Z recovery, directional prediction
sensitivity, and the native task metric. Only this second stage can establish
that MAA solves the discovered problem in a learned model.
