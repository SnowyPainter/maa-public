from __future__ import annotations

import argparse, ast, hashlib, json, random, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from models.rag import FiD

OUT=Path(__file__).parent/"outputs"


def seed_all(seed):
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def literal(x): return ast.literal_eval(x) if isinstance(x,str) else x


def encode(question,docs,n_passages,length,tokenizer):
 rows=[]
 for doc in docs[:n_passages]:
  ids=tokenizer("question: "+question+" context: "+doc,truncation=True,max_length=length,
                padding="max_length",return_tensors="np")["input_ids"][0]
  rows.append(ids)
 while len(rows)<n_passages: rows.append([tokenizer.pad_token_id]*length)
 return np.asarray(rows,np.int64)


def load(limit,seed,n_passages,length,tokenizer):
 rng=np.random.default_rng(seed); items=[]
 with (ROOT/"data/processed/rag/hotpotqa/examples.jsonl").open() as handle:
  for line in handle:
   obj=json.loads(line); contexts=literal(obj["contexts"]); facts=literal(obj["supporting_facts"])
   if not contexts: continue
   titles,sentences=contexts[0]["title"],contexts[0]["sentences"]
   support=list(dict.fromkeys(facts["title"]));
   if len(support)!=2 or any(t not in titles for t in support): continue
   support_idx=[titles.index(t) for t in support]; distract=[i for i in range(len(titles)) if i not in support_idx]
   if len(distract)<n_passages-2: continue
   docs=[titles[i]+" "+" ".join(sentences[i]) for i in range(len(titles))]
   chosen=list(rng.choice(distract,size=n_passages-2,replace=False))
   complete=[docs[support_idx[0]],docs[support_idx[1]]]+[docs[i] for i in chosen]
   partial=[docs[support_idx[0]],docs[chosen[0]]]+[docs[i] for i in chosen[1:]]+[docs[chosen[0]]]
   zero=[docs[i] for i in chosen]+[docs[chosen[0]],docs[chosen[-1]]]
   duplicate=[docs[support_idx[0]],docs[support_idx[0]]]+[docs[i] for i in chosen]
   items.append({"complete":encode(obj["question"],complete,n_passages,length,tokenizer),
                 "partial":encode(obj["question"],partial,n_passages,length,tokenizer),
                 "zero":encode(obj["question"],zero,n_passages,length,tokenizer),
                 "duplicate":encode(obj["question"],duplicate,n_passages,length,tokenizer)})
   if len(items)>=limit: break
 return items


def batch_arrays(items,condition,indices):
 x=np.stack([items[i][condition] for i in indices]); mask=x!=0
 return torch.as_tensor(x),torch.as_tensor(mask)


def pretrained_fid(name,power,device):
 reference=T5ForConditionalGeneration.from_pretrained(name)
 model=FiD(reference.config,normalization_power=power)
 state={}
 for key,value in reference.state_dict().items():
  state[("encoder.encoder."+key[len("encoder."):]) if key.startswith("encoder.") else key]=value
 missing,unexpected=model.backbone.load_state_dict(state,strict=False)
 if unexpected or any(not key.startswith("encoder.encoder.block") for key in missing):
  raise RuntimeError(f"pretrained FiD load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
 return model.to(device)


def forward(model,x,mask,label,device,label_ids):
 x,mask=x.to(device),mask.to(device); labels=torch.full((len(x),1),label,dtype=torch.long,device=device)
 out=model(input_ids=x,attention_mask=mask,labels=labels)
 z=model.representation[:,0]; logits=model.backbone.lm_head(z)[:,label_ids]
 return out.loss,z,logits


def train(model,items,device,epochs,batch_size,seed,label_ids):
 opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4); model.train(); rng=np.random.default_rng(seed)
 for epoch in range(epochs):
  order=rng.permutation(len(items))
  for start in range(0,len(order),batch_size):
   ids=order[start:start+batch_size]; conditions=("complete","partial")
   opt.zero_grad(set_to_none=True); loss=0
   for condition,label in zip(conditions,(label_ids[1],label_ids[0])):
    x,m=batch_arrays(items,condition,ids); part,_,_=forward(model,x,m,label,device,label_ids); loss=loss+part
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()


@torch.no_grad()
def representations(model,items,condition,device,batch_size,label_ids):
 model.eval(); zs=[]; scores=[]
 for start in range(0,len(items),batch_size):
  ids=np.arange(start,min(start+batch_size,len(items))); x,m=batch_arrays(items,condition,ids)
  label=label_ids[1] if condition=="complete" else label_ids[0]
  _,z,logits=forward(model,x,m,label,device,label_ids)
  zs.append(z.cpu().numpy()); scores.append(torch.softmax(logits,-1)[:,1].cpu().numpy())
 return np.concatenate(zs),np.concatenate(scores)


def evaluate(model,probe_items,test_items,device,batch_size,label_ids):
 pz=[];py=[]; tz=[];ty=[]; condition_data={}
 for condition,count in (("zero",0),("partial",1),("complete",2)):
  z,s=representations(model,probe_items,condition,device,batch_size,label_ids); pz.append(z); py.extend([count]*len(z))
  z,s=representations(model,test_items,condition,device,batch_size,label_ids); tz.append(z); ty.extend([count]*len(z)); condition_data[condition]=(z,s)
 reg=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(np.concatenate(pz),np.log1p(py)); pred=reg.predict(np.concatenate(tz))
 recovery=float(r2_score(np.log1p(ty),pred))
 complete_probe,partial_probe=pz[2],pz[1];complete_test,partial_test=tz[2],tz[1]
 linear=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(np.r_[complete_probe,partial_probe],np.r_[np.ones(len(complete_probe)),np.zeros(len(partial_probe))])
 linear_auc=float(roc_auc_score(np.r_[np.ones(len(complete_test)),np.zeros(len(partial_test))],
                                linear.predict_proba(np.r_[complete_test,partial_test])[:,1]))
 complete=condition_data["complete"][1]; partial=condition_data["partial"][1]; zero=condition_data["zero"][1]
 _,duplicate=representations(model,test_items,"duplicate",device,batch_size,label_ids)
 labels=np.r_[np.ones(len(complete)),np.zeros(len(partial))]
 return {"complete_partial_auc":float(roc_auc_score(labels,np.r_[complete,partial])),
         "complete_accuracy":float(accuracy_score(np.r_[np.ones(len(complete)),np.zeros(len(partial))],np.r_[complete,partial]>.5))},\
        {"support_count_r2":recovery,"complete_support_linear_auc":linear_auc},\
        {"complete_partial_margin":float(np.mean(complete-partial)),"partial_zero_margin":float(np.mean(partial-zero)),
         "independence_gap":float(np.mean(complete-duplicate)),"ordered_support_rate":float(np.mean(complete>partial))}


def main():
 p=argparse.ArgumentParser(); p.add_argument("--powers",nargs="+",type=float,default=[1,1.1,1.2,1.3]); p.add_argument("--seeds",nargs="+",type=int,default=[7,17,29])
 p.add_argument("--limit",type=int,default=6000); p.add_argument("--epochs",type=int,default=6); p.add_argument("--batch-size",type=int,default=64)
 p.add_argument("--passages",type=int,default=4); p.add_argument("--length",type=int,default=64)
 p.add_argument("--pretrained",default="google-t5/t5-small")
 args=p.parse_args(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); rows=[]
 for seed in args.seeds:
  tokenizer=AutoTokenizer.from_pretrained(args.pretrained); label_ids=[tokenizer.encode(x,add_special_tokens=False)[0] for x in ("partial","complete")]
  seed_all(seed); items=load(args.limit,seed,args.passages,args.length,tokenizer); a=int(len(items)*.7); b=int(len(items)*.85)
  fit,probe,test=items[:a],items[a:b],items[b:]
  for power in args.powers:
   seed_all(seed); model=pretrained_fid(args.pretrained,power,device); train(model,fit,device,args.epochs,args.batch_size,seed,label_ids)
   task,recovery,behavior=evaluate(model,probe,test,device,args.batch_size,label_ids)
   row={"domain":"RAG","model":"FiD","dataset":"hotpotqa","power":power,"seed":seed,**task,"recovery":recovery,"behavior":behavior}
   rows.append(row); print(json.dumps(row),flush=True)
 OUT.mkdir(parents=True,exist_ok=True); (OUT/"rag_results.json").write_text(json.dumps(rows,indent=2))
 flat=[{k:v for k,v in row.items() if k not in ("recovery","behavior")}|{f"recovery_{k}":v for k,v in row["recovery"].items()}|{f"behavior_{k}":v for k,v in row["behavior"].items()} for row in rows]
 pd.DataFrame(flat).to_csv(OUT/"rag_results.csv",index=False)


if __name__=="__main__": main()
