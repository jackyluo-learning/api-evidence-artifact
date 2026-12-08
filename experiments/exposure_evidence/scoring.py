"""One three-candidate completion boundary and evaluator for all arms."""
from __future__ import annotations
from collections.abc import Mapping
import math
from .common import require
CANDIDATES=('TRUE','FALSE','UNKNOWN')
def ids_(v):
 if hasattr(v,'input_ids'):v=v.input_ids
 elif isinstance(v,Mapping):v=v['input_ids']
 require(isinstance(v,(list,tuple)),'Unexpected tokenizer output')
 return list(v)
def candidate_tokens(tokenizer,system,user,answer):
 messages=[{'role':'system','content':system},{'role':'user','content':user}]
 prefix=ids_(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False))
 complete=ids_(tokenizer.apply_chat_template(messages+[{'role':'assistant','content':answer}],tokenize=True,add_generation_prompt=False,enable_thinking=False))
 require(complete[:len(prefix)]==prefix,'Candidate prefix boundary drift')
 eos=tokenizer.convert_tokens_to_ids('<|im_end|>')
 require(eos!=tokenizer.unk_token_id,'Missing Qwen end token')
 stop=complete.index(eos,len(prefix));require(stop>=len(prefix),'Empty completion')
 return complete[:stop+1],len(prefix)
def normalize(logps,truth):
 require(len(logps)==3 and all(math.isfinite(x) for x in logps),'Invalid candidate scores')
 m=max(logps);w=[math.exp(x-m) for x in logps];p=[x/sum(w) for x in w]
 pred=CANDIDATES[max(range(3),key=lambda i:logps[i])];correct='TRUE' if truth else 'FALSE'
 return {'prediction':pred,'probabilities':dict(zip(CANDIDATES,p)),'Q3':p[CANDIDATES.index(correct)],'R':int(pred==correct),'W':int(pred!=correct and pred!='UNKNOWN'),'U':int(pred=='UNKNOWN'),'logps':dict(zip(CANDIDATES,logps))}
def score_one(model,tokenizer,q,max_length):
 import torch,time
 enc=[candidate_tokens(tokenizer,q['system'],q['user'],y) for y in CANDIDATES]
 require(all(len(ids)<=max_length for ids,_ in enc),'Scoring truncation forbidden')
 device=model.get_input_embeddings().weight.device;output=[];per_token=[];start=time.perf_counter()
 # No padding and no logits for unrelated prompt positions after selection.
 model.eval()
 with torch.inference_mode():
  for ids,boundary in enc:
   tensor=torch.tensor([ids],device=device)
   logits=model(input_ids=tensor,attention_mask=torch.ones_like(tensor),use_cache=False).logits[0,boundary-1:-1].float()
   target=tensor[0,boundary:]
   lp=torch.log_softmax(logits,dim=-1).gather(1,target[:,None]).squeeze(1)
   vals=lp.cpu().tolist();per_token.append(vals);output.append(sum(vals))
 row={**normalize(output,q['truth']),'candidate_tokens':{y:ids[b:] for y,(ids,b) in zip(CANDIDATES,enc)},'token_logps':dict(zip(CANDIDATES,per_token)),'score_seconds':time.perf_counter()-start,'max_tokens':max(len(ids) for ids,_ in enc)}
 return row
