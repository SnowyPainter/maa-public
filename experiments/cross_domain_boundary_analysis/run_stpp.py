from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cross_domain_model_validation.run_stpp import (
    batches,
    behavior,
    config,
    evaluate,
    load_windows,
    seed_all,
    train,
)
from models.stpp import DeepSTPP

OUT = Path(__file__).parent / "outputs"


class StageRecorder:
    def __init__(self, model: DeepSTPP) -> None:
        self.values: dict[str, torch.Tensor] = {}
        layers = model.backbone.enc.transformer_encoder.layers
        self.handles = [
            layers[-1].self_attn.register_forward_hook(self._attention),
            layers[-1].norm1.register_forward_hook(self._save("post_norm1")),
            layers[-1].register_forward_hook(self._save("encoder_output")),
            model.backbone.enc.decoder.register_forward_hook(self._save("latent_parameters")),
        ]

    def _attention(self, _module, _inputs, output):
        self.values["attention_output"] = output[0].detach()

    def _save(self, name):
        def hook(_module, _inputs, output):
            self.values[name] = output.detach()
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()


def pool(value: torch.Tensor) -> np.ndarray:
    # Reference Transformer tensors are sequence-first.  The final query state
    # is the state consumed by the latent projection.
    if value.ndim == 3:
        value = value[-1]
    return value.cpu().numpy()


@torch.no_grad()
def collect_stages(model, data, device, batch_size):
    recorder = StageRecorder(model)
    stages: dict[str, list[np.ndarray]] = {}
    targets = []
    model.eval()
    for x, y, r in batches(data, batch_size, False, 0):
        model.backbone.loss(x.to(device), y.to(device))
        for name, value in recorder.values.items():
            stages.setdefault(name, []).append(pool(value))
        stages.setdefault("predictor_z", []).append(model.representation.detach().cpu().numpy())
        targets.append(np.log1p(r.numpy()))
    recorder.close()
    return {name: np.concatenate(values) for name, values in stages.items()}, np.concatenate(targets)


def recovery_by_stage(stages, targets):
    cut = len(targets) // 2
    rows = {}
    for stage, z in stages.items():
        values = []
        for column in range(targets.shape[1]):
            reg = Ridge(alpha=10).fit(z[:cut], targets[:cut, column])
            values.append(r2_score(targets[cut:, column], reg.predict(z[cut:])))
        rows[stage] = float(np.mean(values))
    return rows


def set_norm_mode(model: DeepSTPP, mode: str) -> None:
    for layer in model.backbone.enc.transformer_encoder.layers:
        layer.norm_first = mode == "pre"


def enable_post_norm_gate_bypass(model: DeepSTPP) -> None:
    """Reapply the final-query MAA scale after the post-norm encoder.

    The operation keeps the hidden dimension fixed.  It is a diagnostic
    architectural extension that identifies whether post-attention LayerNorm
    is the boundary that prevents MAA's scale from reaching the latent state.
    """
    encoder = model.backbone.enc
    encoder.transformer_encoder.layers[-1].self_attn._maa_capture_gate = True

    def encode_with_gate(this, x, x_mask=None):
        x = x.transpose(1, 0)
        if x_mask is None:
            length = len(x)
            mask = (torch.triu(torch.ones(length, length, device=x.device)) == 1).transpose(0, 1)
            x_mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, 0.0)
        t = torch.cumsum(x[..., -1], 0)
        x = this.encoder(x) * math.sqrt(this.ninp)
        x = this.pos_encoder(x, t)
        output = this.transformer_encoder(x, x_mask)
        attention = this.transformer_encoder.layers[-1].self_attn
        gate = getattr(attention, "_maa_last_gate", None)
        if gate is not None:
            # [batch, heads, query] -> final-query scalar per sample.
            final_gate = gate[:, :, -1].mean(dim=1).to(output.dtype)
            output = torch.cat(
                (output[:-1], output[-1:] * final_gate[None, :, None]), dim=0
            )
        output = this.decoder(output)[-1]
        mean, raw_variance = torch.split(output, output.size(-1) // 2, dim=-1)
        return mean, F.softplus(raw_variance) + 1e-5

    encoder.encode = types.MethodType(encode_with_gate, encoder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="earthquake")
    parser.add_argument("--powers", nargs="+", type=float, default=[1.0, 1.1])
    parser.add_argument("--norm-modes", nargs="+", choices=["post", "pre"], default=["post", "pre"])
    parser.add_argument("--routes", nargs="+", choices=["standard", "gate_bypass"], default=["standard"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29])
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--test-limit", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in args.seeds:
        train_data = load_windows(args.dataset, "train", args.length, args.train_limit, seed)
        test_data = load_windows(args.dataset, "test", args.length, args.test_limit, seed + 1)
        fit = tuple(x[: int(len(x) * .8)] for x in train_data)
        for mode in args.norm_modes:
            for route in args.routes:
                if route == "gate_bypass" and mode != "post":
                    continue
                for power in args.powers:
                    seed_all(seed)
                    model = DeepSTPP(config(args.length), device, normalization_power=power)
                    set_norm_mode(model, mode)
                    if route == "gate_bypass":
                        enable_post_norm_gate_bypass(model)
                    train(model, fit, device, args.epochs, args.batch_size, seed)
                    stages, targets = collect_stages(model, test_data, device, args.batch_size)
                    _, _, task = evaluate(model, test_data, device, args.batch_size)
                    row = {
                        "domain": "STPP",
                        "dataset": args.dataset,
                        "seed": seed,
                        "norm_mode": mode,
                        "route": route,
                        "power": power,
                        **task,
                        **{f"recovery_{key}": value for key, value in recovery_by_stage(stages, targets).items()},
                        **{f"behavior_{key}": value for key, value in behavior(model, test_data, device, args.batch_size).items()},
                    }
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "stpp_boundary.csv"
    frame = pd.DataFrame(rows)
    if csv_path.exists():
        previous = pd.read_csv(csv_path)
        if "route" not in previous:
            previous["route"] = "standard"
        frame = pd.concat([previous, frame], ignore_index=True)
        frame = frame.drop_duplicates(
            subset=["dataset", "seed", "norm_mode", "route", "power"], keep="last"
        )
    frame.to_csv(csv_path, index=False)
    (OUT / "stpp_boundary.json").write_text(frame.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
