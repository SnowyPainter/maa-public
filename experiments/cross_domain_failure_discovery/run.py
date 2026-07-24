from __future__ import annotations

import argparse
import ast
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
POWERS = (1.0, 1.1, 1.2, 1.3)


def power_score(count: np.ndarray, power: float) -> np.ndarray:
    """Aggregate identical unit evidence under Lp normalization."""
    count = np.asarray(count, dtype=np.float64)
    return np.where(count > 0, count ** (1.0 - 1.0 / power), 0.0)


def summarize(domain: str, dataset: str, problem: str, positive, negative, extra=None):
    positive, negative = np.asarray(positive), np.asarray(negative)
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    counts = np.r_[positive, negative]
    row = {
        "domain": domain, "dataset": dataset, "problem": problem,
        "n_pairs": int(min(len(positive), len(negative))),
        "positive_count_mean": float(positive.mean()) if len(positive) else math.nan,
        "negative_count_mean": float(negative.mean()) if len(negative) else math.nan,
        "count_win_rate": float(np.mean(positive > negative)) if len(positive) else math.nan,
        "collision_rate_p1": float(np.mean((positive > 0) & (negative > 0))),
    }
    for power in POWERS:
        score = power_score(counts, power)
        row[f"auc_p{power:g}"] = float(roc_auc_score(labels, score)) if len(np.unique(score)) > 1 else 0.5
        row[f"separation_p{power:g}"] = float(np.mean(power_score(positive, power) - power_score(negative, power)))
    if extra:
        row.update(extra)
    return row


def mtpp(path: Path, limit: int, rng: np.random.Generator):
    frame = pd.read_csv(path / "events.csv")
    frame = frame.sort_values(["sequence_id", "timestamp", "event_index"])
    accumulated = ([], [])
    recent = ([], [])
    burst = ([], [])
    seen = 0
    for _, group in frame.groupby("sequence_id", sort=False):
        marks = group["mark"].to_numpy()
        if len(marks) < 3:
            continue
        counts = Counter()
        trail = deque(maxlen=32)
        known = np.unique(marks)
        for index in range(1, len(marks)):
            counts[marks[index - 1]] += 1
            trail.append(marks[index - 1])
            true = marks[index]
            candidates = known[known != true]
            if not len(candidates):
                continue
            negative = rng.choice(candidates)
            recent_counts = Counter(trail)
            short_counts = Counter(list(trail)[-8:])
            values = ((counts[true], counts[negative]),
                      (recent_counts[true], recent_counts[negative]),
                      (short_counts[true], short_counts[negative]))
            slot = seen if seen < limit else int(rng.integers(seen + 1))
            if slot < limit:
                for target, (positive, neg) in zip((accumulated, recent, burst), values):
                    if seen < limit:
                        target[0].append(positive); target[1].append(neg)
                    else:
                        target[0][slot] = positive; target[1][slot] = neg
            seen += 1
    return [
        summarize("MTPP", path.name, "next-mark accumulated support", *accumulated),
        summarize("MTPP", path.name, "next-mark recent support (32 events)", *recent),
        summarize("MTPP", path.name, "next-mark burst support (8 events)", *burst),
    ]


def rag(path: Path, limit: int, rng: np.random.Generator):
    passage_full, passage_partial = [], []
    fact_full, fact_partial = [], []
    multi = independent = answer_gain = 0
    with (path / "examples.jsonl").open() as handle:
        for line_no, line in enumerate(handle):
            if line_no >= limit:
                break
            item = json.loads(line)
            contexts = ast.literal_eval(item["contexts"]) if isinstance(item["contexts"], str) else item["contexts"]
            facts = ast.literal_eval(item["supporting_facts"]) if isinstance(item["supporting_facts"], str) else item["supporting_facts"]
            answers = ast.literal_eval(item["answers"]) if isinstance(item["answers"], str) else item["answers"]
            titles = list(dict.fromkeys(facts.get("title", [])))
            if not titles:
                continue
            multi += len(titles) > 1
            independent += len(titles)
            passage_full.append(len(titles)); passage_partial.append(1)
            fact_full.append(len(facts.get("title", []))); fact_partial.append(1)
            title_list = contexts[0]["title"] if contexts else []
            sentences = contexts[0]["sentences"] if contexts else []
            by_title = {title: " ".join(sentences[i]).lower() for i, title in enumerate(title_list)}
            answer = [str(a).lower() for a in answers]
            one = any(a in by_title.get(titles[0], "") for a in answer)
            all_text = " ".join(by_title.get(title, "") for title in titles)
            answer_gain += (not one) and any(a in all_text for a in answer)
    extra = {"multi_support_rate": multi / max(len(passage_full), 1),
             "mean_distinct_supports": independent / max(len(passage_full), 1),
             "answer_coverage_gain_rate": answer_gain / max(len(passage_full), 1)}
    return [
        summarize("RAG", path.name, "independent supporting-passage coverage", passage_full, passage_partial, extra),
        summarize("RAG", path.name, "supporting-fact completeness", fact_full, fact_partial, extra),
    ]


def tkg(path: Path, limit: int, rng: np.random.Generator):
    train = pd.read_csv(path / "train.csv")
    tests = pd.read_csv(path / "test.csv", nrows=limit)
    support = Counter(zip(train["head"], train["relation"], train["tail"]))
    relation_tail = Counter(zip(train["relation"], train["tail"]))
    tail_degree = Counter(train["tail"])
    outgoing, incoming = defaultdict(set), defaultdict(set)
    for head, tail in zip(train["head"], train["tail"]):
        outgoing[head].add(tail); incoming[tail].add(head)
    tails_by_relation = defaultdict(list)
    for (head, relation, tail), count in support.items():
        tails_by_relation[relation].append(tail)
    triple = ([], []); popularity = ([], []); degree = ([], []); paths = ([], [])
    for row in tests.itertuples(index=False):
        pool = tails_by_relation.get(row.relation)
        if not pool:
            continue
        negative = pool[int(rng.integers(len(pool)))]
        if negative == row.tail and len(pool) > 1:
            negative = pool[(pool.index(negative) + 1) % len(pool)]
        triple[0].append(support[(row.head, row.relation, row.tail)]); triple[1].append(support[(row.head, row.relation, negative)])
        popularity[0].append(relation_tail[(row.relation, row.tail)]); popularity[1].append(relation_tail[(row.relation, negative)])
        degree[0].append(tail_degree[row.tail]); degree[1].append(tail_degree[negative])
        paths[0].append(len(outgoing[row.head] & incoming[row.tail])); paths[1].append(len(outgoing[row.head] & incoming[negative]))
    return [
        summarize("TKG", path.name, "historical candidate-tail support", *triple),
        summarize("TKG", path.name, "relation-specific tail popularity", *popularity),
        summarize("TKG", path.name, "global tail accumulation", *degree),
        summarize("TKG", path.name, "two-hop historical path support", *paths),
    ]


def stpp(path: Path, limit: int, rng: np.random.Generator):
    frame = pd.read_csv(path / "events.csv", nrows=max(limit * 20, 100_000))
    frame = frame.sort_values(["sequence_id", "timestamp"])
    global_coords = frame[["lat", "lon"]].to_numpy(dtype=np.float64)
    radii = (0.005, 0.02, 0.1) if path.name == "gowalla" else (0.5, 2.0, 5.0)
    counts = {radius: ([], []) for radius in radii}
    window = 128
    for _, group in frame.groupby("sequence_id", sort=False):
        coords = group[["lat", "lon"]].to_numpy(dtype=np.float64)
        if len(coords) < 4:
            continue
        for index in range(3, len(coords)):
            history = coords[max(0, index - window):index]
            target = coords[index]
            negative = global_coords[int(rng.integers(len(global_coords)))]
            for radius in radii:
                pos = np.sum(np.linalg.norm(history - target, axis=1) <= radius)
                neg = np.sum(np.linalg.norm(history - negative, axis=1) <= radius)
                counts[radius][0].append(pos); counts[radius][1].append(neg)
            if len(counts[radii[0]][0]) >= limit:
                break
        if len(counts[radii[0]][0]) >= limit:
            break
    return [summarize("STPP", path.name, f"local-event support (radius={radius:g})", *counts[radius],
                      {"radius": radius, "history_window": window}) for radius in radii]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for path in sorted((ROOT / "data/processed/mtpp").iterdir()): rows.extend(mtpp(path, args.limit, rng))
    for path in sorted((ROOT / "data/processed/rag").iterdir()):
        if path.name == "hotpotqa": rows.extend(rag(path, args.limit, rng))
    for path in sorted((ROOT / "data/processed/tkg").iterdir()): rows.extend(tkg(path, args.limit, rng))
    for path in sorted((ROOT / "data/processed/stpp").iterdir()): rows.extend(stpp(path, args.limit, rng))
    output = Path(__file__).parent / "outputs"
    output.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "discovery.csv", index=False)
    (output / "discovery.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
