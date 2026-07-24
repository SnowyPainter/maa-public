from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models.factory import build_model


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def device_from_config(cfg: dict) -> torch.device:
    requested = str(cfg["experiment"].get("device", "cpu"))
    return torch.device(requested if requested.startswith("cuda") and torch.cuda.is_available() else "cpu")


def iter_batches(indices: np.ndarray, size: int, *, shuffle: bool = False):
    values = indices.copy()
    if shuffle: np.random.shuffle(values)
    for start in range(0, len(values), size): yield values[start:start + size]


class CTDGRunner:
    """Shared chronological data, negative-sampling and training runtime."""

    def __init__(self, run: dict, cfg: dict, device: torch.device, root: Path) -> None:
        self.run, self.cfg, self.device, self.root = run, cfg, device, root
        self.batch_size = int(cfg["training"]["batch_size"])

    def prepare(self) -> pd.DataFrame:
        path = self.root / str(self.run["path"])
        frame = pd.read_csv(path).sort_values("timestamp", kind="stable")
        required = {"src", "dst", "timestamp"}
        if not required <= set(frame.columns): raise ValueError(f"{path} lacks {sorted(required - set(frame.columns))}")
        maximum = int(self.cfg["training"]["max_examples"])
        self.frame = frame.iloc[-maximum:].reset_index(drop=True)
        self.num_nodes = int(max(self.frame.src.max(), self.frame.dst.max())) + 1
        self.destination_nodes = np.sort(self.frame.dst.unique().astype(np.int64))
        width = int(self.cfg["training"]["history_len"])
        nodes = np.zeros((len(self.frame), width), dtype=np.int64)
        times = np.zeros((len(self.frame), width), dtype=np.float32)
        masks = np.zeros((len(self.frame), width), dtype=bool)
        histories = [deque(maxlen=width) for _ in range(self.num_nodes)]
        self.node_events: list[list[tuple[int, int, float]]] = [[] for _ in range(self.num_nodes)]
        for row, event in enumerate(self.frame.itertuples()):
            src, dst, timestamp = int(event.src), int(event.dst), float(event.timestamp)
            # The temporal context consumed by the CTDG models is the query
            # source's history. Destination history is constructed separately
            # in make_batch for models (currently CRAFT) that explicitly need
            # it. Never write both endpoints into the same row: doing so makes
            # the destination suffix overwrite the source context.
            history = list(histories[src]); take = min(width, len(history))
            if take:
                nodes[row, -take:] = [item[0] for item in history[-take:]]
                times[row, -take:] = [item[1] for item in history[-take:]]
                masks[row, -take:] = True
            histories[src].append((dst, timestamp))
            if src != dst:
                histories[dst].append((src, timestamp))
            self.node_events[src].append((row, dst, timestamp))
            if src != dst:
                self.node_events[dst].append((row, src, timestamp))
        self.history_nodes, self.history_times, self.history_masks = nodes, times, masks
        split = min(max(1, int(len(self.frame) * (1 - float(self.cfg["training"]["eval_ratio"])))), len(self.frame) - 1)
        self.train_idx, self.eval_idx = np.arange(split), np.arange(split, len(self.frame))
        return self.frame

    def negative_destinations(self, rows: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed + int(rows[0]) if len(rows) else seed)
        positive = self.frame.iloc[rows].dst.to_numpy(np.int64)
        sampling = str(self.cfg["training"].get("negative_sampling", "all_nodes"))
        if sampling == "all_nodes":
            negative = rng.integers(0, self.num_nodes, len(rows), dtype=np.int64)
            negative[negative == positive] = (negative[negative == positive] + 1) % self.num_nodes
            return negative
        if sampling != "destination_only":
            raise ValueError(f"unknown negative sampling mode: {sampling!r}")
        if len(self.destination_nodes) < 2:
            raise ValueError("destination_only sampling requires at least two destination nodes")
        sampled_indices = rng.integers(0, len(self.destination_nodes), len(rows), dtype=np.int64)
        negative = self.destination_nodes[sampled_indices]
        collisions = negative == positive
        sampled_indices[collisions] = (sampled_indices[collisions] + 1) % len(self.destination_nodes)
        negative[collisions] = self.destination_nodes[sampled_indices[collisions]]
        return negative

    def make_batch(
        self,
        rows: np.ndarray,
        *,
        negative: bool,
        seed: int = 0,
        history_rows: np.ndarray | None = None,
    ):
        events = self.frame.iloc[rows]
        context_rows = rows if history_rows is None else np.asarray(history_rows, dtype=np.int64)
        if context_rows.shape != rows.shape:
            raise ValueError("history_rows must have the same shape as rows")
        src = events.src.to_numpy(np.int64)
        dst = self.negative_destinations(rows, seed) if negative else events.dst.to_numpy(np.int64)
        ts = events.timestamp.to_numpy(np.float32)
        def tensor(value, dtype=None): return torch.as_tensor(value, dtype=dtype, device=self.device)
        source_nodes = self.history_nodes[context_rows]
        source_times = self.history_times[context_rows]
        source_masks = self.history_masks[context_rows]
        # Only CRAFT consumes destination history, and it uses only the most
        # recent timestamp. Other reference models ignore these arguments.
        dst_nodes = np.zeros_like(source_nodes); dst_times = np.zeros_like(source_times); dst_masks = np.zeros_like(source_masks)
        if str(self.run["model"]).startswith("CRAFT"):
            for target in np.unique(dst):
                positions = np.flatnonzero(dst == target)
                events_for_node = self.node_events[int(target)]
                if not events_for_node:
                    continue
                event_rows = np.fromiter((x[0] for x in events_for_node), dtype=np.int64)
                ends = np.searchsorted(event_rows, context_rows[positions], side="left")
                valid = ends > 0
                if not valid.any():
                    continue
                output_positions = positions[valid]
                event_positions = ends[valid] - 1
                dst_nodes[output_positions, -1] = [events_for_node[j][1] for j in event_positions]
                dst_times[output_positions, -1] = [events_for_node[j][2] for j in event_positions]
                dst_masks[output_positions, -1] = True
        edge = np.ones((*source_nodes.shape, 1), dtype=np.float32)
        dst_edge = np.ones((*dst_nodes.shape, 1), dtype=np.float32)
        return (tensor(src), tensor(dst), tensor(ts), tensor(source_nodes), tensor(source_times), tensor(edge), tensor(source_masks), tensor(dst_nodes), tensor(dst_times), tensor(dst_edge), tensor(dst_masks))

    def train_epoch(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int) -> float:
        model.train(); losses = []
        for rows in iter_batches(self.train_idx, self.batch_size, shuffle=True):
            positive = model(*self.make_batch(rows, negative=False, seed=epoch)).logits
            negative = model(*self.make_batch(rows, negative=True, seed=epoch)).logits
            loss = -F.logsigmoid(positive - negative).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        return float(np.mean(losses)) if losses else float("nan")


def build_model_for_run(run: dict, cfg: dict, num_nodes: int, device: torch.device, frame=None):
    model_cfg = dict(cfg["models"][run["model"]]); model_cfg["num_nodes"] = num_nodes
    if not str(run["model"]).startswith("CRAFT"):
        model_cfg.setdefault("dropout", float(cfg["training"].get("dropout", 0.1)))
    return build_model(str(run["model"]), **model_cfg).to(device)
