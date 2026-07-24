from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


STATISTIC_NAMES = (
    "pair_frequency",
    "recency",
    "persistence",
    "periodicity",
    "temporal_granularity",
    "density",
    "homophily",
    "preferential_attachment",
)


class HistoryStatistics:
    """Eight query-level proxies computed strictly before each event row.

    The source paper studies graph characteristics through interventions. These
    scalar targets are operationalizations suitable for representation probes;
    they are not claimed to be canonical sufficient statistics.
    """

    def __init__(self, frame: pd.DataFrame, num_nodes: int) -> None:
        self.num_nodes = int(num_nodes)
        self.events: list[tuple[int, int, float]] = [
            (int(r.src), int(r.dst), float(r.timestamp)) for r in frame.itertuples()
        ]

    @staticmethod
    def _regularity(times: list[float]) -> float:
        if len(times) < 3:
            return 0.0
        gaps = np.diff(np.asarray(times, dtype=np.float64))
        mean = float(gaps.mean())
        return 0.0 if mean <= 0 else float(1.0 / (1.0 + gaps.std() / (mean + 1e-12)))

    def compute(
        self,
        rows: np.ndarray,
        sources: np.ndarray,
        targets: np.ndarray,
        times: np.ndarray,
        *,
        return_support: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        requested: dict[int, list[int]] = defaultdict(list)
        for out_index, row in enumerate(rows.astype(int)):
            requested[int(row)].append(out_index)
        output = np.zeros((len(rows), len(STATISTIC_NAMES)), dtype=np.float32)
        support = np.zeros_like(output, dtype=bool)
        neighbors: list[set[int]] = [set() for _ in range(self.num_nodes)]
        node_times: list[list[float]] = [[] for _ in range(self.num_nodes)]
        pair_times: dict[tuple[int, int], list[float]] = defaultdict(list)
        degrees = np.zeros(self.num_nodes, dtype=np.int64)
        max_row = int(rows.max()) if len(rows) else -1
        for row in range(max_row + 1):
            for out_index in requested.get(row, ()):
                src, dst, now = int(sources[out_index]), int(targets[out_index]), float(times[out_index])
                key = (min(src, dst), max(src, dst))
                pts = pair_times.get(key, [])
                src_times = node_times[src]
                pair_frequency = np.log1p(len(pts))
                history_age = max(now - src_times[0], 0.0) if src_times else 0.0
                recency = np.log1p(max(now - pts[-1], 0.0) if pts else history_age)
                if len(pts) >= 2 and history_age > 0:
                    bins = min(10, max(2, int(np.sqrt(len(src_times) + 1))))
                    occupied = len(np.unique(np.clip(((np.asarray(pts) - (now - history_age)) / history_age * bins).astype(int), 0, bins - 1)))
                    persistence = occupied / bins
                else:
                    persistence = 0.0
                positive_gaps = np.diff(np.asarray(src_times, dtype=np.float64))
                positive_gaps = positive_gaps[positive_gaps > 0]
                granularity = np.log1p(float(np.median(positive_gaps))) if len(positive_gaps) else 0.0
                density = len(neighbors[src]) / max(1, self.num_nodes - 1)
                union = neighbors[src] | neighbors[dst]
                homophily = len(neighbors[src] & neighbors[dst]) / len(union) if union else 0.0
                pa = np.log1p(float(degrees[src]) * float(degrees[dst]))
                output[out_index] = (pair_frequency, recency, persistence, self._regularity(pts), granularity, density, homophily, pa)
                # All targets above are numerically defined.  This mask records
                # whether the query has the observations needed for the
                # non-default form of each statistic (rather than its explicit
                # zero/fallback convention).
                support[out_index] = (
                    len(pts) >= 1,
                    len(pts) >= 1,
                    len(pts) >= 2 and history_age > 0,
                    len(pts) >= 3 and bool(np.diff(np.asarray(pts, dtype=np.float64)).mean() > 0),
                    len(positive_gaps) >= 1,
                    True,
                    bool(union),
                    True,
                )
            src, dst, ts = self.events[row]
            key = (min(src, dst), max(src, dst))
            pair_times[key].append(ts)
            node_times[src].append(ts)
            if src != dst:
                node_times[dst].append(ts)
            if dst not in neighbors[src]:
                neighbors[src].add(dst); degrees[src] += 1
            if src not in neighbors[dst]:
                neighbors[dst].add(src); degrees[dst] += 1
        return (output, support) if return_support else output
