# Statistic-preservation intervention

이 auxiliary loss는 CRAFT 또는 기존 CTDG 모델에 포함된 loss가 아니라 이 저장소에서 만든 실험용 multi-task variant다. CRAFT, TGAT, DyGFormer, GraphMixer에 같은 statistic-prediction objective를 추가했을 때 representation recovery와 future-link prediction 성능이 함께 변하는지 검사한다.

- 동일 seed 안에서 모델 초기화, event split, batch order, negative sampling을 고정한다.
- `auxiliary_weight`만 바꾸어 각 모델의 최종 predictor representation으로 8개 history statistic을 복원하는 auxiliary MSE를 추가한다.
- statistic target은 각 positive query 직전 history에서만 계산하며 미래 event를 사용하지 않는다.
- target은 training split에서 표준화한다.
- auxiliary head는 학습에만 사용하고 link prediction 때 제거한다.
- recovery는 evaluation 구간의 앞 절반에 별도 Ridge/ExtraTrees probe를 학습하고 뒤 절반에서 측정한다.
- AUC는 기존과 동일한 held-out positive/negative future-link task에서 측정한다.

`auxiliary_weight=0`이 paired baseline이다. 동일 seed의 baseline 대비 recovery와 AUC 변화를 비교해야 하며, weight 간 단순 상관만으로 인과 결론을 내리지 않는다.

모델-데이터셋별로 먼저 manipulation check를 수행한다. Auxiliary condition이 독립 held-out probe recovery를 baseline보다 높이지 못한 조건은 “recovery 증가가 성능을 높이는가”라는 질문을 검증할 선행 조건이 성립하지 않은 것으로 처리한다.

Statistic semantics의 효과와 일반적인 auxiliary regularization 효과를 분리하려면 random-target, shuffled-statistic, gradient-matched auxiliary control이 추가로 필요하다.

```bash
/opt/conda/bin/python experiments/statistic_preservation_intervention/run.py
```
