# CTDG compression-collision audit

TGAT, DyGFormer, GraphMixer가 서로 다른 history를 유사한 고정 차원 representation으로 압축하는지 검사한다. 공통 8개 target은 `experiments/common/statistics.py`에서 계산하며 CRAFT recovery 실험과 완전히 동일하다.

각 representation의 chronological nearest neighbor를 cosine similarity로 찾고, similarity 상위 quantile 안에서 8개 target의 표준화 거리가 큰 경우를 collision으로 센다. 동시에 Ridge와 ExtraTrees recovery probe도 실행한다. 검사 대상은 attention context, source state, 최종 decoder input이다.

```bash
/opt/conda/bin/python experiments/ctdg_compression_collision/run.py
```
