from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "outputs"

import sys

sys.path.insert(0, str(ROOT))
from models.mtpp import AttNHP, THP


@dataclass
class Windows:
    events: np.ndarray
    times: np.ndarray
    target_event: np.ndarray
    target_time: np.ndarray
    recovery: np.ndarray

    def __len__(self) -> int:
        return len(self.target_event)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_windows(dataset: str, split: str, length: int, limit: int, seed: int, time_scale: float | None = None):
    frame = pd.read_csv(ROOT / "data/processed/mtpp" / dataset / "events.csv")
    frame = frame.sort_values(["sequence_id", "timestamp", "event_index"])
    marks = sorted(frame.mark.unique().tolist())
    mark_to_id = {mark: index for index, mark in enumerate(marks)}
    if time_scale is None:
        train = frame[frame.split.astype(str) == "train"]
        gaps = train.groupby("sequence_id").timestamp.diff().dropna().to_numpy(np.float64)
        time_scale = float(np.std(gaps[gaps > 0]))
        if not np.isfinite(time_scale) or time_scale <= 0:
            time_scale = float(np.mean(gaps[gaps > 0]))
    rng = np.random.default_rng(seed)
    rows = []
    seen = 0
    for _, group in frame.groupby("sequence_id", sort=False):
        raw_events = np.asarray([mark_to_id[x] for x in group.mark], np.int64)
        raw_times = group.timestamp.to_numpy(np.float64) / time_scale
        raw_splits = group.split.astype(str).to_numpy()
        cumulative = np.zeros(len(marks), np.int64)
        for index in range(1, len(raw_events)):
            cumulative[raw_events[index - 1]] += 1
            if raw_splits[index] != split or index < length:
                continue
            target = raw_events[index]
            context = raw_events[index - length:index]
            recovery = np.asarray(
                [cumulative[target], np.sum(context == target), np.sum(context[-8:] == target)], np.float32
            )
            times = raw_times[index - length:index]
            item = (context + 1, times - times[0], target, raw_times[index] - times[0], recovery)
            slot = seen if seen < limit else int(rng.integers(seen + 1))
            if slot < limit:
                if seen < limit:
                    rows.append(item)
                else:
                    rows[slot] = item
            seen += 1
    if not rows:
        raise RuntimeError(f"no windows for {dataset}/{split}")
    return Windows(
        np.stack([r[0] for r in rows]),
        np.stack([r[1] for r in rows]).astype(np.float32),
        np.asarray([r[2] for r in rows]),
        np.asarray([r[3] for r in rows], np.float32),
        np.stack([r[4] for r in rows]),
    ), len(marks), time_scale


def batches(data: Windows, batch_size: int, shuffle: bool, seed: int):
    order = np.arange(len(data))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        yield tuple(torch.as_tensor(x[idx]) for x in (data.events, data.times, data.target_event, data.target_time, data.recovery))


def model_inputs(events: torch.Tensor, times: torch.Tensor):
    valid = torch.ones_like(events, dtype=torch.bool)
    length = events.shape[1]
    mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=events.device), diagonal=1)
    return valid, mask.unsqueeze(0).expand(events.shape[0], -1, -1)


def intensities(model, events: torch.Tensor, times: torch.Tensor, query_times: torch.Tensor):
    valid, mask = model_inputs(events, times)
    extra = times.clone()
    extra[:, -1] = query_times
    hidden = model(events, times, valid, mask, extra)
    z = hidden[:, -1]
    return model.backbone.softplus(model.backbone.inten_linear(z)), z


def interval_loglik(model, events, times, target_event, target_time, mc_samples: int):
    observed, z = intensities(model, events, times, target_time)
    event_lambda = observed.gather(1, target_event[:, None]).squeeze(1).clamp_min(1e-8)
    start = times[:, -1]
    gap = (target_time - start).clamp_min(1e-6)
    fractions = torch.rand(mc_samples, len(events), device=events.device)
    sample_times = start.unsqueeze(0) + fractions * gap.unsqueeze(0)
    expanded_events = events.unsqueeze(0).expand(mc_samples, -1, -1).reshape(-1, events.shape[1])
    expanded_times = times.unsqueeze(0).expand(mc_samples, -1, -1).reshape(-1, times.shape[1])
    sampled, _ = intensities(model, expanded_events, expanded_times, sample_times.reshape(-1))
    integral = sampled.sum(-1).reshape(mc_samples, len(events)).mean(0) * gap
    return torch.log(event_lambda) - integral, observed, z


def build_model(name: str, n_marks: int, power: float, device: torch.device):
    spec = SimpleNamespace(num_types=n_marks + 1, pad_index=0, event_num=n_marks)
    cls = {"AttNHP": AttNHP, "THP": THP}[name]
    return cls(
        dataset=spec,
        normalization_power=power,
        d_model=32,
        n_layers=2,
        n_head=2,
        dropout=0.1,
        d_time=8,
    ).to(device)


def train(model, data: Windows, device, epochs: int, batch_size: int, seed: int, mc_samples: int):
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    model.train()
    for epoch in range(epochs):
        for events, times, target_event, target_time, _ in batches(data, batch_size, True, seed + epoch):
            events, times = events.to(device), times.to(device)
            target_event, target_time = target_event.to(device), target_time.to(device)
            optimizer.zero_grad(set_to_none=True)
            ll, _, _ = interval_loglik(model, events, times, target_event, target_time, mc_samples)
            loss = -ll.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()


@torch.no_grad()
def predict_time(model, events, times, horizon: float, grid_size: int):
    start = times[:, -1]
    grid_gap = torch.linspace(0.0, horizon, grid_size, device=events.device)
    query = start[:, None] + grid_gap[None, :]
    batch, length = events.shape
    expanded_events = events[:, None, :].expand(-1, grid_size, -1).reshape(-1, length)
    expanded_times = times[:, None, :].expand(-1, grid_size, -1).reshape(-1, length)
    lam, _ = intensities(model, expanded_events, expanded_times, query.reshape(-1))
    total = lam.sum(-1).reshape(batch, grid_size)
    dx = grid_gap[1:] - grid_gap[:-1]
    cumulative = torch.zeros_like(total)
    cumulative[:, 1:] = torch.cumsum(0.5 * (total[:, 1:] + total[:, :-1]) * dx, dim=1)
    survival = torch.exp(-cumulative.clamp_max(50))
    expected_gap = torch.trapz(survival, grid_gap, dim=1)
    return expected_gap


@torch.no_grad()
def evaluate(model, data: Windows, device, batch_size: int, mc_samples: int, horizon: float, grid_size: int):
    model.eval()
    loglik, mark_nll, correct, time_error, zs, targets = [], [], [], [], [], []
    for events, times, target_event, target_time, recovery in batches(data, batch_size, False, 0):
        events, times = events.to(device), times.to(device)
        target_event, target_time = target_event.to(device), target_time.to(device)
        ll, observed, z = interval_loglik(model, events, times, target_event, target_time, mc_samples)
        probability = observed / observed.sum(-1, keepdim=True).clamp_min(1e-8)
        mark_nll.append(-torch.log(probability.gather(1, target_event[:, None]).squeeze(1).clamp_min(1e-8)).cpu())
        correct.append((observed.argmax(-1) == target_event).cpu())
        predicted_gap = predict_time(model, events, times, horizon, grid_size)
        actual_gap = target_time - times[:, -1]
        time_error.append((predicted_gap - actual_gap).cpu())
        loglik.append(ll.cpu()); zs.append(z.cpu()); targets.append(torch.log1p(recovery.float()))
    ll = torch.cat(loglik).numpy(); mnll = torch.cat(mark_nll).numpy()
    err = torch.cat(time_error).numpy(); z = torch.cat(zs).numpy(); y = torch.cat(targets).numpy()
    cut = len(z) // 2; recovery = {}
    for index, name in enumerate(("whole_history_count", "recent_32_count", "recent_8_count")):
        probe = Ridge(alpha=10).fit(z[:cut], y[:cut, index])
        recovery[name] = float(r2_score(y[cut:, index], probe.predict(z[cut:])))
    recovery["mean"] = float(np.mean(list(recovery.values())))
    return {
        "per_event_loglik": float(ll.mean()),
        "point_process_nll": float(-ll.mean()),
        "next_mark_nll": float(mnll.mean()),
        "next_mark_accuracy": float(torch.cat(correct).float().mean()),
        "next_time_mae": float(np.abs(err).mean()),
        "next_time_rmse": float(np.sqrt(np.mean(err ** 2))),
        **{f"recovery_{k}": v for k, v in recovery.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["AttNHP", "THP"])
    parser.add_argument("--dataset", default="stackoverflow")
    parser.add_argument("--powers", nargs="+", type=float, default=[1.0, 1.3])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29])
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--train-limit", type=int, default=24000)
    parser.add_argument("--test-limit", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-mc", type=int, default=8)
    parser.add_argument("--eval-mc", type=int, default=32)
    parser.add_argument("--time-grid", type=int, default=48)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data, n_marks, scale = load_windows(args.dataset, "train", args.length, args.train_limit, 0)
    test_data, _, _ = load_windows(args.dataset, "test", args.length, args.test_limit, 1, scale)
    train_gaps = train_data.target_time - train_data.times[:, -1]
    horizon = float(max(np.quantile(train_gaps, 0.995) * 3.0, np.mean(train_gaps) * 8.0))
    rows = []
    for model_name in args.models:
        for power in args.powers:
            for seed in args.seeds:
                seed_all(seed)
                model = build_model(model_name, n_marks, power, device)
                train(model, train_data, device, args.epochs, args.batch_size, seed, args.train_mc)
                metrics = evaluate(model, test_data, device, args.batch_size, args.eval_mc, horizon, args.time_grid)
                row = {"model": model_name, "dataset": args.dataset, "power": power, "seed": seed,
                       "time_scale": scale, "time_horizon": horizon, **metrics}
                rows.append(row); print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "native_metrics.csv", index=False)
    (OUT / "native_metrics.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
