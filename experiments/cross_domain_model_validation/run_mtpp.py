from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, r2_score
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.mtpp import AttNHP, THP


OUT = Path(__file__).parent / "outputs"


@dataclass
class Samples:
    marks: np.ndarray
    times: np.ndarray
    target: np.ndarray
    recovery: np.ndarray


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_samples(dataset: str, split: str, length: int, limit: int, seed: int) -> tuple[Samples, int]:
    frame = pd.read_csv(ROOT / "data/processed/mtpp" / dataset / "events.csv")
    frame = frame.sort_values(["sequence_id", "timestamp", "event_index"])
    marks = sorted(frame.mark.unique().tolist())
    mark_to_id = {mark: index for index, mark in enumerate(marks)}
    rng = np.random.default_rng(seed)
    rows: list[tuple[np.ndarray, np.ndarray, int, np.ndarray]] = []
    seen = 0
    for _, group in frame.groupby("sequence_id", sort=False):
        raw_marks = np.asarray([mark_to_id[x] for x in group.mark], dtype=np.int64)
        raw_times = group.timestamp.to_numpy(np.float32)
        raw_splits = group.split.astype(str).to_numpy()
        if len(raw_marks) <= length:
            continue
        cumulative = np.zeros(len(marks), dtype=np.int64)
        for index in range(1, len(raw_marks)):
            cumulative[raw_marks[index - 1]] += 1
            if raw_splits[index] != split or index < length:
                continue
            target = raw_marks[index]
            context = raw_marks[index - length:index]
            recent = int(np.sum(context == target))
            burst = int(np.sum(context[-8:] == target))
            recovery = np.asarray([cumulative[target], recent, burst], dtype=np.float32)
            item = (context + 1, raw_times[index - length:index], target, recovery)
            slot = seen if seen < limit else int(rng.integers(seen + 1))
            if slot < limit:
                if seen < limit:
                    rows.append(item)
                else:
                    rows[slot] = item
            seen += 1
    if not rows:
        raise RuntimeError(f"no {split} samples for {dataset}")
    return Samples(
        marks=np.stack([x[0] for x in rows]),
        times=np.stack([x[1] for x in rows]),
        target=np.asarray([x[2] for x in rows]),
        recovery=np.stack([x[3] for x in rows]),
    ), len(marks)


def batches(samples: Samples, batch_size: int, shuffle: bool, seed: int):
    indices = np.arange(len(samples.target))
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        yield samples.marks[idx], samples.times[idx], samples.target[idx], samples.recovery[idx]


def tensors(mark, time, target, device):
    event = torch.as_tensor(mark, dtype=torch.long, device=device)
    timestamp = torch.as_tensor(time, dtype=torch.float32, device=device)
    timestamp = timestamp - timestamp[:, :1]
    scale = timestamp[:, -1:].clamp_min(1.0)
    timestamp = timestamp / scale
    valid = torch.ones_like(event, dtype=torch.bool)
    length = event.shape[1]
    mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)
    mask = mask.unsqueeze(0).expand(event.shape[0], -1, -1)
    label = torch.as_tensor(target, dtype=torch.long, device=device)
    return event, timestamp, valid, mask, label


def hidden_and_logits(model, batch, device):
    event, timestamp, valid, mask, label = tensors(*batch[:3], device)
    hidden = model(event, timestamp, valid, mask)
    z = hidden[:, -1]
    logits = model.backbone.inten_linear(z)
    return z, logits, label


def train(model, samples: Samples, device, epochs: int, batch_size: int, seed: int) -> None:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        for batch in batches(samples, batch_size, True, seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            _, logits, label = hidden_and_logits(model, batch, device)
            loss = criterion(logits, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()


@torch.no_grad()
def evaluate(model, samples: Samples, device, batch_size: int):
    model.eval()
    hidden, logits, labels, targets = [], [], [], []
    for batch in batches(samples, batch_size, False, 0):
        z, score, label = hidden_and_logits(model, batch, device)
        hidden.append(z.cpu().numpy()); logits.append(score.cpu().numpy())
        labels.append(label.cpu().numpy()); targets.append(batch[3])
    z = np.concatenate(hidden); score = np.concatenate(logits); y = np.concatenate(labels)
    recovery = np.log1p(np.concatenate(targets))
    probability = torch.softmax(torch.from_numpy(score), dim=-1).numpy()
    nll = float(-np.log(probability[np.arange(len(y)), y].clip(1e-12)).mean())
    return z, recovery, y, probability, {
        "next_mark_accuracy": float(accuracy_score(y, score.argmax(1))),
        "next_mark_nll": nll,
    }


def recovery_score(train_z, train_y, test_z, test_y):
    names = ("accumulated_support", "recent_support", "burst_support")
    result = {}
    for index, name in enumerate(names):
        probe = Ridge(alpha=10.0).fit(train_z, train_y[:, index])
        result[name] = float(r2_score(test_y[:, index], probe.predict(test_z)))
    result["mean"] = float(np.mean(list(result.values())))
    return result


@torch.no_grad()
def behavior(model, samples: Samples, device, batch_size: int, limit: int = 2048):
    eligible = [i for i in range(min(limit, len(samples.target)))
                if np.any(samples.marks[i] == samples.target[i] + 1)]
    subset = Samples(samples.marks[eligible].copy(), samples.times[eligible].copy(),
                     samples.target[eligible].copy(), samples.recovery[eligible].copy())
    added_marks=[]; added_times=[]; removed_marks=[]; removed_times=[]
    for marks,times,target_id in zip(subset.marks,subset.times,subset.target+1):
        position=int(np.flatnonzero(marks==target_id)[-1])
        added_marks.append(np.insert(marks,position+1,marks[position]));added_times.append(np.insert(times,position+1,times[position]))
        removed_marks.append(np.delete(marks,position));removed_times.append(np.delete(times,position))
    added_marks=np.stack(added_marks);added_times=np.stack(added_times);removed_marks=np.stack(removed_marks);removed_times=np.stack(removed_times)
    def true_scores(marks, times):
        scores = []
        temp = Samples(marks, times, subset.target, subset.recovery)
        for batch in batches(temp, batch_size, False, 0):
            _, logits, label = hidden_and_logits(model, batch, device)
            prob = torch.softmax(logits, -1)
            scores.append(prob.gather(1, label[:, None]).squeeze(1).cpu().numpy())
        return np.concatenate(scores)
    original=true_scores(subset.marks,subset.times);plus=true_scores(added_marks,added_times);minus=true_scores(removed_marks,removed_times)
    return {
        "add_support_margin": float(np.mean(plus - original)),
        "remove_support_margin": float(np.mean(original - minus)),
        "ordered_support_rate": float(np.mean(plus > minus)),
    }


def run_condition(model_name: str, dataset: str, power: float, seed: int, args, device):
    seed_all(seed)
    train_set, n_marks = load_samples(dataset, "train", args.length, args.train_limit, seed)
    test_set, _ = load_samples(dataset, "test", args.length, args.test_limit, seed + 1)
    split = max(1, int(len(train_set.target) * 0.8))
    fit = Samples(train_set.marks[:split], train_set.times[:split], train_set.target[:split], train_set.recovery[:split])
    probe = Samples(train_set.marks[split:], train_set.times[split:], train_set.target[split:], train_set.recovery[split:])
    dataset_spec = SimpleNamespace(num_types=n_marks + 1, pad_index=0, event_num=n_marks)
    cls = AttNHP if model_name == "AttNHP" else THP
    model = cls(dataset_spec, d_model=args.hidden, n_layers=1, n_head=2, dropout=0.1,
                d_time=8, normalization_power=power).to(device)
    train(model, fit, device, args.epochs, args.batch_size, seed)
    test_z, test_r, _, _, task = evaluate(model, test_set, device, args.batch_size)
    audit_cut = len(test_z) // 2
    train_z, train_r = test_z[:audit_cut], test_r[:audit_cut]
    audit_z, audit_r = test_z[audit_cut:], test_r[audit_cut:]
    result = {"domain": "MTPP", "model": model_name, "dataset": dataset,
              "power": power, "seed": seed, **task,
              "recovery": recovery_score(train_z, train_r, audit_z, audit_r),
              "behavior": behavior(model, test_set, device, args.batch_size)}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["AttNHP", "THP"])
    parser.add_argument("--datasets", nargs="+", default=["stackoverflow", "retweets"])
    parser.add_argument("--powers", nargs="+", type=float, default=[1.0, 1.1, 1.2, 1.3])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29])
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--train-limit", type=int, default=24000)
    parser.add_argument("--test-limit", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=32)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for model in args.models:
        for dataset in args.datasets:
            for seed in args.seeds:
                for power in args.powers:
                    rows.append(run_condition(model, dataset, power, seed, args, device))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mtpp_results.json").write_text(json.dumps(rows, indent=2))
    flat = []
    for row in rows:
        flat.append({k: v for k, v in row.items() if k not in ("recovery", "behavior")} |
                    {f"recovery_{k}": v for k, v in row["recovery"].items()} |
                    {f"behavior_{k}": v for k, v in row["behavior"].items()})
    pd.DataFrame(flat).to_csv(OUT / "mtpp_results.csv", index=False)


if __name__ == "__main__":
    main()
