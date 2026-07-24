from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stpp import DeepSTPP

OUT = Path(__file__).parent / "outputs"


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_windows(dataset, split, length, limit, seed):
    frame = pd.read_csv(ROOT / "data/processed/stpp" / dataset / "events.csv")
    frame = frame.sort_values(["sequence_id", "timestamp"])
    train = frame[frame.split.astype(str) == "train"]
    center = train[["lat", "lon"]].mean().to_numpy(float)
    scale = train[["lat", "lon"]].std().replace(0, 1).to_numpy(float)
    rng = np.random.default_rng(seed); rows = []; seen = 0
    radii = np.asarray([0.25, 0.5, 1.0])
    for _, group in frame.groupby("sequence_id", sort=False):
        xy = (group[["lat", "lon"]].to_numpy(float) - center) / scale
        ts = group.timestamp.to_numpy(float); splits = group.split.astype(str).to_numpy()
        if len(xy) <= length: continue
        dt = np.diff(ts, prepend=ts[0]); positive = dt[dt > 0]
        unit = np.median(positive) if len(positive) else 1.0
        dt = np.log1p(np.maximum(dt / max(unit, 1e-8), 0))
        for i in range(length, len(xy)):
            if splits[i] != split: continue
            context = np.c_[xy[i-length:i], dt[i-length:i]].astype(np.float32)
            target = np.asarray([xy[i,0], xy[i,1], max(dt[i], 1e-4)], np.float32)[None]
            distance = np.linalg.norm(context[:, :2] - target[0, :2], axis=1)
            recovery = np.asarray([(distance <= r).sum() for r in radii], np.float32)
            item = (context, target, recovery)
            slot = seen if seen < limit else int(rng.integers(seen + 1))
            if slot < limit:
                if seen < limit: rows.append(item)
                else: rows[slot] = item
            seen += 1
    return tuple(np.stack([row[i] for row in rows]) for i in range(3))


def batches(data, size, shuffle, seed):
    idx = np.arange(len(data[0]))
    if shuffle: np.random.default_rng(seed).shuffle(idx)
    for start in range(0, len(idx), size):
        take = idx[start:start+size]
        yield tuple(torch.as_tensor(x[take], dtype=torch.float32) for x in data)


def config(length):
    return SimpleNamespace(emb_dim=32, dropout=0.1, seq_len=length, num_head=4,
                           hid_dim=64, nlayers=2, z_dim=24, decoder_n_layer=2,
                           num_points=4, opt="Adam", lr=1e-3, momentum=0.0,
                           sample=False, beta=1.0, constrain_b="tanh", b_max=2.0,
                           s_min=1e-3)


def train(model, data, device, epochs, batch_size, seed):
    model.train()
    for epoch in range(epochs):
        for x, y, _ in batches(data, batch_size, True, seed + epoch):
            x, y = x.to(device), y.to(device)
            model.backbone.optimizer.zero_grad(set_to_none=True)
            loss, _, _ = model.backbone.loss(x, y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            model.backbone.optimizer.step()


@torch.no_grad()
def evaluate(model, data, device, batch_size):
    model.eval(); zs=[]; targets=[]; losses=[]; slls=[]; tlls=[]
    for x,y,r in batches(data,batch_size,False,0):
        x,y=x.to(device),y.to(device)
        loss,sll,tll=model.backbone.loss(x,y)
        zs.append(model.representation.detach().cpu().numpy()); targets.append(np.log1p(r.numpy()))
        losses.append(float(loss)*len(x)); slls.extend(sll.cpu().numpy()); tlls.extend(tll.cpu().numpy())
    return np.concatenate(zs),np.concatenate(targets),{
        "nelbo":float(sum(losses)/len(data[0])),"spatial_loglik":float(np.mean(slls)),
        "temporal_loglik":float(np.mean(tlls))}


def recover(train_z,train_y,test_z,test_y):
    out={}
    for i,radius in enumerate((.25,.5,1.0)):
        reg=Ridge(alpha=10).fit(train_z,train_y[:,i])
        out[f"density_r{radius:g}"]=float(r2_score(test_y[:,i],reg.predict(test_z)))
    out["mean"]=float(np.mean(list(out.values())))
    return out


@torch.no_grad()
def behavior(model,data,device,batch_size,limit=1024):
    x,y,_=(a[:limit].copy() for a in data)
    plus=x.copy(); minus=x.copy()
    plus[:,0,:2]=y[:,0,:2]; plus[:,0,2]=np.maximum(plus[:,0,2],1e-4)
    nearest=np.argmin(np.linalg.norm(x[:,:,:2]-y[:,:,:2],axis=2),axis=1)
    for i,j in enumerate(nearest): minus[i,j,:2]=x[i].mean(0)[:2]+3.0
    def spatial(values):
        scores=[]
        tmp=(values,y,np.zeros((len(y),3),np.float32))
        for bx,by,_ in batches(tmp,batch_size,False,0):
            _,sll,_=model.backbone.loss(bx.to(device),by.to(device)); scores.extend(sll.cpu().numpy())
        return np.asarray(scores)
    base,added,removed=spatial(x),spatial(plus),spatial(minus)
    return {"add_local_event_margin":float(np.mean(added-base)),
            "remove_local_event_margin":float(np.mean(base-removed)),
            "ordered_density_rate":float(np.mean(added>removed))}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--datasets",nargs="+",default=["earthquake","gowalla"])
    p.add_argument("--powers",nargs="+",type=float,default=[1,1.1,1.2,1.3]); p.add_argument("--seeds",nargs="+",type=int,default=[7,17,29])
    p.add_argument("--length",type=int,default=32); p.add_argument("--train-limit",type=int,default=12000)
    p.add_argument("--test-limit",type=int,default=3000); p.add_argument("--epochs",type=int,default=10); p.add_argument("--batch-size",type=int,default=256)
    args=p.parse_args(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); rows=[]
    for dataset in args.datasets:
      for seed in args.seeds:
        train_data=load_windows(dataset,"train",args.length,args.train_limit,seed)
        test_data=load_windows(dataset,"test",args.length,args.test_limit,seed+1)
        cut=int(len(train_data[0])*.8); fit=tuple(x[:cut] for x in train_data); probe=tuple(x[cut:] for x in train_data)
        for power in args.powers:
          seed_all(seed); model=DeepSTPP(config(args.length),device,normalization_power=power)
          train(model,fit,device,args.epochs,args.batch_size,seed)
          tz,tr,task=evaluate(model,test_data,device,args.batch_size); audit_cut=len(tz)//2
          pz,pr,az,ar=tz[:audit_cut],tr[:audit_cut],tz[audit_cut:],tr[audit_cut:]
          row={"domain":"STPP","model":"DeepSTPP","dataset":dataset,"power":power,"seed":seed,**task,
               "recovery":recover(pz,pr,az,ar),"behavior":behavior(model,test_data,device,args.batch_size)}
          rows.append(row); print(json.dumps(row),flush=True)
    OUT.mkdir(parents=True,exist_ok=True); (OUT/"stpp_results.json").write_text(json.dumps(rows,indent=2))
    flat=[{k:v for k,v in row.items() if k not in ("recovery","behavior")}|{f"recovery_{k}":v for k,v in row["recovery"].items()}|{f"behavior_{k}":v for k,v in row["behavior"].items()} for row in rows]
    pd.DataFrame(flat).to_csv(OUT/"stpp_results.csv",index=False)


if __name__=="__main__": main()
