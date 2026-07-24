from __future__ import annotations

import argparse,json,os,random,sys
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"external/xERTE/tKGR")]
from utils import Data,NeighborFinder
from models.tkg import XERTE

OUT=Path(__file__).parent/"outputs"


class Batch:
 def __init__(self,array):
  self.src_idx=array[:,0].astype(np.int32); self.rel_idx=array[:,1].astype(np.int32)
  self.target_idx=array[:,2].astype(np.int32); self.ts=array[:,3].astype(np.int32)


def seed_all(seed, deterministic=False):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 if deterministic:
  os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
  torch.backends.cudnn.benchmark=False
  torch.backends.cudnn.deterministic=True
  torch.use_deterministic_algorithms(True)


def build(power,contents,nf,device):
 model=XERTE(normalization_power=power,ngh_finder=nf,num_entity=contents.num_entities,
             num_rel=contents.num_relations,emb_dim=[64,32,16],DP_steps=2,DP_num_edges=10,
             max_attended_edges=20,node_score_aggregation="sum",ent_score_aggregation="sum",
             ratio_update=0,device=str(device)).to(device)
 model.backbone.entity_raw_embed.cpu();model.backbone.relation_raw_embed.cpu()
 return model


def query_representations(model,batch):
 rep=model.representation; rows=[]
 for q,target in enumerate(batch.target_idx):
  indices=[idx for (eg,entity,_),idx in model.backbone.node2index.items() if eg==q and entity==target]
  rows.append(rep[indices].mean(0) if indices else torch.zeros(rep.shape[1],device=rep.device))
 return torch.stack(rows)


def target_scores(scores,entities,batch):
 lookup={(int(q),int(e)):float(s.detach()) for s,(q,e) in zip(scores,entities)}
 positive=np.asarray([lookup.get((q,int(t)),0.) for q,t in enumerate(batch.target_idx)]);negative=[];ranks=[]
 for q,t in enumerate(batch.target_idx):
  options=[v for (qq,e),v in lookup.items() if qq==q and e!=int(t)]
  negative.append(max(options) if options else 0.);ranks.append(1+sum(v>positive[q] for v in options))
 return positive,np.asarray(negative),np.asarray(ranks)


def targets(events,queries):
 pair=Counter(zip(events[:,0],events[:,2])); rels=defaultdict(set); outgoing=defaultdict(set);incoming=defaultdict(set)
 for h,r,t,_ in events:
  rels[(h,t)].add(r);outgoing[h].add(t);incoming[t].add(h)
 return np.asarray([[pair[(h,t)],len(rels[(h,t)]),len(outgoing[h]&incoming[t])] for h,_,t,_ in queries],np.float32)


def train(model,data,device,epochs,batch_size,seed):
 opt=torch.optim.Adam(model.parameters(),lr=5e-4);rng=np.random.default_rng(seed);model.train()
 for epoch in range(epochs):
  order=rng.permutation(len(data))
  for start in range(0,len(order),batch_size):
   batch=Batch(data[order[start:start+batch_size]]);opt.zero_grad(set_to_none=True)
   score,entities=model(batch);loss=model.backbone.loss(score,entities,batch.target_idx,len(batch.target_idx),loss_fn="BCE")
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()


@torch.no_grad()
def evaluate(model,data,recovery_targets,batch_size):
 model.eval();zs=[];ys=[];pos=[];neg=[];ranks=[]
 for start in range(0,len(data),batch_size):
  batch=Batch(data[start:start+batch_size]);score,entities=model(batch)
  zs.append(query_representations(model,batch).cpu().numpy());ys.append(recovery_targets[start:start+batch_size])
  p,n,r=target_scores(score,entities,batch);pos.append(p);neg.append(n);ranks.append(r)
 z=np.concatenate(zs);y=np.log1p(np.concatenate(ys));positive=np.concatenate(pos);negative=np.concatenate(neg);rank=np.concatenate(ranks)
 auc=float(roc_auc_score(np.r_[np.ones(len(positive)),np.zeros(len(negative))],np.r_[positive,negative]))
 cut=len(z)//2;result={}
 for i,name in enumerate(("pair_recurrence","distinct_relation_support","two_hop_paths")):
  reg=Ridge(alpha=10).fit(z[:cut],y[:cut,i]);result[name]=float(r2_score(y[cut:,i],reg.predict(z[cut:])))
 result["mean"]=float(np.mean(list(result.values())))
 return {"target_vs_hard_visited_negative_auc":auc,"target_coverage":float(np.mean(positive>0)),
         "visited_mrr":float(np.mean(1/rank)),"visited_hits10":float(np.mean(rank<=10))},result


def main():
 p=argparse.ArgumentParser();p.add_argument("--powers",nargs="+",type=float,default=[1,1.1,1.2,1.3]);p.add_argument("--seeds",nargs="+",type=int,default=[7,17,29])
 p.add_argument("--datasets",nargs="+",default=["icews14"],choices=["icews14","icews18"])
 p.add_argument("--eval-split",choices=["valid","test"],default="test");p.add_argument("--output-stem",default="tkg_results")
 p.add_argument("--train-limit",type=int,default=8000);p.add_argument("--test-limit",type=int,default=2000);p.add_argument("--epochs",type=int,default=4);p.add_argument("--batch-size",type=int,default=64)
 p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
 p.add_argument("--deterministic",action="store_true")
 args=p.parse_args();device=torch.device(args.device);requested={name.upper() for name in args.datasets};rows=[]
 previous=OUT/f"{args.output_stem}.json"
 if previous.exists():
  rows=[row for row in json.loads(previous.read_text()) if row.get("dataset") not in requested]
 dataset_names={"icews14":"ICEWS14_forecasting","icews18":"ICEWS18_forecasting"}
 for dataset in args.datasets:
  contents=Data(dataset_names[dataset],add_reverse_relation=True)
  nf=NeighborFinder(contents.get_adj_dict(),sampling=2,max_time=max(contents.data[:,3]),num_entities=contents.num_entities,weight_factor=2,time_granularity=24)
  train_data=contents.train_data[contents.train_data[:,3]>48][:args.train_limit]
  eval_data=(contents.valid_data_seen_entity if args.eval_split=="valid" else contents.test_data_seen_entity)[:args.test_limit]
  audit=targets(contents.train_data,eval_data)
  for seed in args.seeds:
   for power in args.powers:
    seed_all(seed,args.deterministic);model=build(power,contents,nf,device);train(model,train_data,device,args.epochs,args.batch_size,seed)
    task,recovery=evaluate(model,eval_data,audit,args.batch_size)
    row={"domain":"TKG","model":"xERTE","dataset":dataset.upper(),"split":args.eval_split,"power":power,"seed":seed,**task,"recovery":recovery}
    rows.append(row);print(json.dumps(row),flush=True)
 OUT.mkdir(parents=True,exist_ok=True);(OUT/f"{args.output_stem}.json").write_text(json.dumps(rows,indent=2))
 flat=[{k:v for k,v in row.items() if k!="recovery"}|{f"recovery_{k}":v for k,v in row["recovery"].items()} for row in rows]
 pd.DataFrame(flat).to_csv(OUT/f"{args.output_stem}.csv",index=False)


if __name__=="__main__":main()
