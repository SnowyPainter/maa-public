# CRAFT statistic-recovery audit

CRAFT와 CRAFT-R의 표현에서 query 직전 history의 8개 특성을 복원할 수 있는지 측정한다. 다른 CTDG 모델과의 비교는 별도 compression-collision 실험이 담당한다.

공통 target 정의는 `experiments/common/statistics.py`에 하나만 존재한다.

- `pair_frequency`: source-candidate pair의 누적 interaction 수 (`log1p`)
- `recency`: 마지막 pair interaction 이후 경과 시간 (`log1p`)
- `persistence`: source history 구간 중 pair가 등장한 temporal bin 비율
- `periodicity`: pair inter-event gap의 변동계수로부터 계산한 규칙성
- `temporal_granularity`: source event의 양수 timestamp gap 중앙값 (`log1p`)
- `density`: source의 고유 이웃 비율
- `homophily`: source와 candidate 이웃 집합의 Jaccard 유사도
- `preferential_attachment`: 두 node degree 곱 (`log1p`)

논문의 8개 항목은 데이터 개입 및 생성 실험으로 정의된 graph characteristics다. 위 값은 representation recovery를 위해 query-level scalar로 operationalize한 것이며, 논문 지표를 그대로 재현하거나 sufficient statistic임을 주장하지 않는다.

Ridge와 ExtraTrees probe를 chronological split에 맞춰 학습하고, random initialization과 학습 후 표현을 모두 기록한다. CRAFT에서는 candidate identity, cross-attention edge representation, predictor input을 각각 검사한다.

```bash
/opt/conda/bin/python experiments/craft_statistic_recovery/run.py
```
