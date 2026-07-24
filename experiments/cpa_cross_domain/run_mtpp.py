#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.mtpp_native_metrics.run import load_windows, seed_all, train, evaluate  # noqa: E402
from models.mtpp import AttNHP, THP  # noqa: E402

OUT = Path(__file__).parent / "outputs"
VARIANTS = {
    "baseline": (1.0, "none"), "cpa_scaled": (1.0, "scaled"),
    "cpa_additive": (1.0, "additive"), "maa": (1.3, "none"),
}


def build(name, marks, variant, device):
    power, cpa = VARIANTS[variant]
    spec = SimpleNamespace(num_types=marks + 1, pad_index=0, event_num=marks)
    cls = {"AttNHP": AttNHP, "THP": THP}[name]
    return cls(dataset=spec, normalization_power=power, cpa_mode=cpa,
               d_model=32, n_layers=2, n_head=2, dropout=0.1, d_time=8).to(device)


def main():
    p=argparse.ArgumentParser();p.add_argument("--models",nargs="+",default=["AttNHP","THP"])
    p.add_argument("--variants",nargs="+",default=list(VARIANTS));p.add_argument("--seeds",nargs="+",type=int,default=[7,17,29])
    p.add_argument("--dataset",default="stackoverflow");p.add_argument("--length",type=int,default=32)
    p.add_argument("--train-limit",type=int,default=24000);p.add_argument("--test-limit",type=int,default=6000)
    p.add_argument("--epochs",type=int,default=5);p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--train-mc",type=int,default=8);p.add_argument("--eval-mc",type=int,default=32);p.add_argument("--time-grid",type=int,default=48)
    p.add_argument("--resume",action="store_true");p.add_argument("--output-name",default="mtpp.csv");args=p.parse_args();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data,n_marks,scale=load_windows(args.dataset,"train",args.length,args.train_limit,0)
    test_data,_,_=load_windows(args.dataset,"test",args.length,args.test_limit,1,scale)
    gaps=train_data.target_time-train_data.times[:,-1];import numpy as np
    horizon=float(max(np.quantile(gaps,.995)*3,np.mean(gaps)*8));OUT.mkdir(parents=True,exist_ok=True);path=OUT/args.output_name
    rows=pd.read_csv(path).to_dict("records") if args.resume and path.exists() else [];done={(r["model"],r["variant"],int(r["seed"])) for r in rows}
    for name in args.models:
      for variant in args.variants:
       for seed in args.seeds:
        if (name,variant,seed) in done: continue
        seed_all(seed);model=build(name,n_marks,variant,device);train(model,train_data,device,args.epochs,args.batch_size,seed,args.train_mc)
        metrics=evaluate(model,test_data,device,args.batch_size,args.eval_mc,horizon,args.time_grid)
        row={"domain":"MTPP","model":name,"dataset":args.dataset,"variant":variant,"seed":seed,**metrics};rows.append(row)
        pd.DataFrame(rows).to_csv(path,index=False);print(json.dumps(row),flush=True);del model;torch.cuda.empty_cache()


if __name__=="__main__":main()
