#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"external/xERTE/tKGR")]
from utils import Data,NeighborFinder  # noqa: E402
from models.tkg import XERTE  # noqa: E402
from experiments.cross_domain_model_validation.run_tkg import seed_all,train,evaluate,targets  # noqa: E402

OUT=Path(__file__).parent/"outputs"
VARIANTS={"baseline":(1.0,"none"),"cpa_scaled":(1.0,"scaled"),"cpa_additive":(1.0,"additive")}
MAA_POWER={"icews14":1.2,"icews18":1.02}


def build(variant,dataset,contents,nf,device):
 power,cpa=(MAA_POWER[dataset],"none") if variant=="maa" else VARIANTS[variant]
 model=XERTE(normalization_power=power,cpa_mode=cpa,ngh_finder=nf,num_entity=contents.num_entities,
  num_rel=contents.num_relations,emb_dim=[64,32,16],DP_steps=2,DP_num_edges=10,max_attended_edges=20,
  node_score_aggregation="sum",ent_score_aggregation="sum",ratio_update=0,device=str(device)).to(device)
 model.backbone.entity_raw_embed.cpu();model.backbone.relation_raw_embed.cpu();return model


def main():
 p=argparse.ArgumentParser();p.add_argument("--datasets",nargs="+",default=["icews14","icews18"])
 p.add_argument("--variants",nargs="+",default=["baseline","cpa_scaled","cpa_additive","maa"]);p.add_argument("--seeds",nargs="+",type=int,default=[7,17,29])
 p.add_argument("--train-limit",type=int,default=8000);p.add_argument("--test-limit",type=int,default=2000);p.add_argument("--epochs",type=int,default=4);p.add_argument("--batch-size",type=int,default=64);p.add_argument("--resume",action="store_true");p.add_argument("--output-name",default="tkg.csv")
 p.add_argument("--device",choices=["cuda","cpu"],default="cuda");p.add_argument("--deterministic",action="store_true")
 args=p.parse_args();device=torch.device(args.device);names={"icews14":"ICEWS14_forecasting","icews18":"ICEWS18_forecasting"};OUT.mkdir(parents=True,exist_ok=True);path=OUT/args.output_name
 rows=pd.read_csv(path).to_dict("records") if args.resume and path.exists() else [];done={(r["dataset"].lower(),r["variant"],int(r["seed"])) for r in rows}
 for dataset in args.datasets:
  contents=Data(names[dataset],add_reverse_relation=True);nf=NeighborFinder(contents.get_adj_dict(),sampling=2,max_time=max(contents.data[:,3]),num_entities=contents.num_entities,weight_factor=2,time_granularity=24)
  train_data=contents.train_data[contents.train_data[:,3]>48][:args.train_limit];test_data=contents.test_data_seen_entity[:args.test_limit];audit=targets(contents.train_data,test_data)
  for variant in args.variants:
   for seed in args.seeds:
    if (dataset,variant,seed) in done: continue
    seed_all(seed,args.deterministic);model=build(variant,dataset,contents,nf,device);train(model,train_data,device,args.epochs,args.batch_size,seed);task,recovery=evaluate(model,test_data,audit,args.batch_size)
    row={"domain":"TKG","model":"xERTE","dataset":dataset,"variant":variant,"seed":seed,**task,**{f"recovery_{k}":v for k,v in recovery.items()}}
    rows.append(row);pd.DataFrame(rows).to_csv(path,index=False);print(json.dumps(row),flush=True);del model;torch.cuda.empty_cache()


if __name__=="__main__":main()
