from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "outputs"
POWERS = (1.0, 1.1, 1.2, 1.3)


def _literal(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def _aggregate(matrix: np.ndarray, logits: np.ndarray, power: float) -> np.ndarray:
    alpha = softmax(logits)
    if power > 1:
        alpha = alpha / np.linalg.norm(alpha, ord=power)
    return alpha @ matrix


def rag_deep(limit: int, seed: int):
    vectorizer = HashingVectorizer(n_features=128, alternate_sign=False, norm="l2")
    conditions = {power: {"complete": [], "partial": [], "duplicate": []} for power in POWERS}
    availability = Counter()
    path = ROOT / "data/processed/rag/hotpotqa/examples.jsonl"
    with path.open() as handle:
        for line_no, line in enumerate(handle):
            if line_no >= limit:
                break
            item = json.loads(line)
            contexts, facts, answers = _literal(item["contexts"]), _literal(item["supporting_facts"]), _literal(item["answers"])
            if not contexts:
                continue
            titles, sentences = contexts[0]["title"], contexts[0]["sentences"]
            support_titles = list(dict.fromkeys(facts["title"]))
            if len(support_titles) != 2 or any(title not in titles for title in support_titles):
                continue
            support_idx = [titles.index(title) for title in support_titles]
            distractors = [i for i in range(len(titles)) if i not in support_idx]
            if not distractors:
                continue
            documents = [titles[i] + " " + " ".join(sentences[i]) for i in range(len(titles))]
            query = vectorizer.transform([item["question"]]).toarray()[0]
            values = vectorizer.transform(documents).toarray()
            logits = 5.0 * (values @ query)
            partial_values, partial_logits = values.copy(), logits.copy()
            replacement = distractors[(line_no + seed) % len(distractors)]
            partial_values[support_idx[1]] = values[replacement]
            partial_logits[support_idx[1]] = logits[replacement]
            duplicate_values, duplicate_logits = values.copy(), logits.copy()
            duplicate_values[support_idx[1]] = values[support_idx[0]]
            duplicate_logits[support_idx[1]] = logits[support_idx[0]]
            for power in POWERS:
                conditions[power]["complete"].append(_aggregate(values, logits, power))
                conditions[power]["partial"].append(_aggregate(partial_values, partial_logits, power))
                conditions[power]["duplicate"].append(_aggregate(duplicate_values, duplicate_logits, power))
            answer = [str(x).lower() for x in answers]
            texts = [documents[i].lower() for i in support_idx]
            hit = [any(a in text for a in answer) for text in texts]
            availability[(hit[0], hit[1])] += 1
    rows = []
    for power in POWERS:
        complete = np.asarray(conditions[power]["complete"])
        partial = np.asarray(conditions[power]["partial"])
        duplicate = np.asarray(conditions[power]["duplicate"])
        n = len(complete); split = int(n * 0.7)
        x_train = np.r_[complete[:split], partial[:split]]
        y_train = np.r_[np.ones(split), np.zeros(split)]
        probe = LogisticRegression(C=1.0, max_iter=1000).fit(x_train, y_train)
        x_test = np.r_[complete[split:], partial[split:]]
        y_test = np.r_[np.ones(n - split), np.zeros(n - split)]
        complete_score = probe.predict_proba(complete[split:])[:, 1]
        partial_score = probe.predict_proba(partial[split:])[:, 1]
        duplicate_score = probe.predict_proba(duplicate[split:])[:, 1]
        rows.append({
            "domain": "RAG", "dataset": "hotpotqa", "power": power, "n": n,
            "complete_vs_partial_auc": roc_auc_score(y_test, probe.predict_proba(x_test)[:, 1]),
            "complete_margin": float(np.mean(complete_score - partial_score)),
            "duplicate_false_completion": float(np.mean(duplicate_score - partial_score)),
            "independence_gap": float(np.mean(complete_score - duplicate_score)),
        })
    meta = {f"answer_in_support_{int(a)}{int(b)}": count for (a, b), count in availability.items()}
    return rows, meta


def _collision_auc(positive, negative):
    positive, negative = np.asarray(positive), np.asarray(negative)
    mask = (positive > 0) & (negative > 0)
    if mask.sum() < 2:
        return int(mask.sum()), np.nan, np.nan
    labels = np.r_[np.ones(mask.sum()), np.zeros(mask.sum())]
    values = np.r_[positive[mask], negative[mask]]
    return int(mask.sum()), float(roc_auc_score(labels, values)), float(np.mean(positive[mask] - negative[mask]))


def tkg_deep(limit: int, seed: int):
    rng = np.random.default_rng(seed); rows = []
    for path in sorted((ROOT / "data/processed/tkg").iterdir()):
        train, test = pd.read_csv(path / "train.csv"), pd.read_csv(path / "test.csv", nrows=limit)
        triple = Counter(zip(train["head"], train["relation"], train["tail"]))
        rel_tail = Counter(zip(train["relation"], train["tail"])); degree = Counter(train["tail"])
        pair = Counter(zip(train["head"], train["tail"]))
        pair_relations = defaultdict(set)
        recent_cut = train["timestamp"].quantile(0.9)
        recent_pair = Counter(zip(train.loc[train["timestamp"] >= recent_cut, "head"],
                                  train.loc[train["timestamp"] >= recent_cut, "tail"]))
        outgoing, incoming, pools = defaultdict(set), defaultdict(set), defaultdict(list)
        for h, r, t in zip(train["head"], train["relation"], train["tail"]):
            outgoing[h].add(t); incoming[t].add(h); pools[r].append(t); pair_relations[(h,t)].add(r)
        metrics = {name: ([], []) for name in (
            "direct", "pair_recurrence", "recent_pair_recurrence", "distinct_relation_support",
            "relation_popularity", "global_accumulation", "two_hop")}
        for q in test.itertuples(index=False):
            pool = pools[q.relation]
            if not pool: continue
            neg = pool[int(rng.integers(len(pool)))]
            metrics["direct"][0].append(triple[(q.head,q.relation,q.tail)]); metrics["direct"][1].append(triple[(q.head,q.relation,neg)])
            metrics["pair_recurrence"][0].append(pair[(q.head,q.tail)]); metrics["pair_recurrence"][1].append(pair[(q.head,neg)])
            metrics["recent_pair_recurrence"][0].append(recent_pair[(q.head,q.tail)]); metrics["recent_pair_recurrence"][1].append(recent_pair[(q.head,neg)])
            metrics["distinct_relation_support"][0].append(len(pair_relations[(q.head,q.tail)])); metrics["distinct_relation_support"][1].append(len(pair_relations[(q.head,neg)]))
            metrics["relation_popularity"][0].append(rel_tail[(q.relation,q.tail)]); metrics["relation_popularity"][1].append(rel_tail[(q.relation,neg)])
            metrics["global_accumulation"][0].append(degree[q.tail]); metrics["global_accumulation"][1].append(degree[neg])
            metrics["two_hop"][0].append(len(outgoing[q.head]&incoming[q.tail])); metrics["two_hop"][1].append(len(outgoing[q.head]&incoming[neg]))
        for name,(pos,neg) in metrics.items():
            n,auc,margin=_collision_auc(pos,neg)
            rows.append({"domain":"TKG","dataset":path.name,"problem":name,"collision_pairs":n,
                         "within_collision_count_auc":auc,"within_collision_count_margin":margin})
    return rows


def stpp_deep(limit: int, seed: int):
    rng=np.random.default_rng(seed); rows=[]
    for path in sorted((ROOT/"data/processed/stpp").iterdir()):
        frame=pd.read_csv(path/"events.csv",nrows=max(limit*30,150_000)).sort_values(["sequence_id","timestamp"])
        global_xy=frame[["lat","lon"]].to_numpy(float)
        radii=(.005,.02,.1) if path.name=="gowalla" else (.5,2.,5.)
        values={r:([],[]) for r in radii}
        seen=0
        for _,g in frame.groupby("sequence_id",sort=False):
            xy=g[["lat","lon"]].to_numpy(float)
            for i in range(3,len(xy)):
                history=xy[max(0,i-128):i]; target=xy[i]; neg=global_xy[int(rng.integers(len(global_xy)))]
                slot=seen if seen<limit else int(rng.integers(seen+1))
                if slot<limit:
                    for radius in radii:
                        pair=(int((np.linalg.norm(history-target,axis=1)<=radius).sum()),int((np.linalg.norm(history-neg,axis=1)<=radius).sum()))
                        if seen<limit: values[radius][0].append(pair[0]); values[radius][1].append(pair[1])
                        else: values[radius][0][slot]=pair[0]; values[radius][1][slot]=pair[1]
                seen+=1
        for radius,(pos,neg) in values.items():
            n,auc,margin=_collision_auc(pos,neg)
            rows.append({"domain":"STPP","dataset":path.name,"problem":f"local_density_r{radius:g}",
                         "collision_pairs":n,"within_collision_count_auc":auc,"within_collision_count_margin":margin})
    return rows


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--limit",type=int,default=10000); parser.add_argument("--seed",type=int,default=11); args=parser.parse_args()
    rag_rows,rag_meta=rag_deep(args.limit,args.seed)
    rows=rag_rows+tkg_deep(args.limit,args.seed)+stpp_deep(args.limit,args.seed)
    OUT.mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(OUT/"deep_discovery.csv",index=False)
    (OUT/"deep_discovery.json").write_text(json.dumps({"rows":rows,"rag_meta":rag_meta},indent=2))
    print(json.dumps({"rows":rows,"rag_meta":rag_meta},indent=2))


if __name__=="__main__": main()
