import sys,time,json,statistics as st
from pathlib import Path
import numpy as np
from dag30 import DAG
sys.path.insert(0,str(Path(__file__).parent/'v29'))
from dag import DAG as Old
from test29 import make,same

def timed(fn):
 t=time.perf_counter_ns();s=fn();return time.perf_counter_ns()-t,s

def run():
 rows=[];edits=[];checks=0
 for dt in (np.float32,np.float64):
  for kind in ('forest','chain','dag'):
   for seed in (301,302,303):
    n=8195;r=np.random.default_rng(seed);p,a=make(r,n,dt,kind);local=a.copy()
    engines={'old_auto':Old(p,a),'full':DAG(p,a),'sparse':DAG(p,a),'scan':DAG(p,a),**{f'b{b}':DAG(p,a) for b in (32,128,512,2048)}}
    for c in (0,1,9,82,410,820,n):
     samples={k:[] for k in engines};vis={k:[] for k in engines}
     for rep in range(5):
      ids=r.choice(n,c,replace=False);v=local[ids].copy();v[:,:,3]+=dt(.0625);local[ids]=v
      for k in r.permutation(list(engines)):
       e=engines[k];mode='auto' if k=='old_auto' else 'budget' if k.startswith('b') else k
       ns,s=timed(lambda:e.update(ids,v,mode,**({'budget':int(k[1:])} if mode=='budget' else {})));samples[k].append(ns);vis[k].append(s)
      expected=engines['full'].snapshot()
      for k,e in engines.items():
       if k!='full':checks+=same(e.snapshot(),expected)
     rows.append(dict(dtype=dt.__name__,kind=kind,seed=seed,n=n,patch=c,ns={k:st.median(v) for k,v in samples.items()},samples=samples,stats=vis))
    for e in engines.values():e.close()
    old=Old(p,a);new=DAG(p,a);p=list(p)
    for typ in ('leaf','internal'):
     samples={'old':[],'new':[]};evals=[];modes=[]
     for rep in range(5):
      i=n-1 if typ=='leaf' else 65+rep*16
      ps=() if p[i] else (0,);p[i]=ps
      t,s=timed(lambda:new.edit_parents(i,ps));samples['new'].append(t);evals.append(s['evaluated']);modes.append(s['mode'])
      t,_=timed(lambda:old.replace_topology(p));samples['old'].append(t)
      checks+=same(new.snapshot(),old.snapshot())
     edits.append(dict(dtype=dt.__name__,kind=kind,seed=seed,typ=typ,ns={k:st.median(v) for k,v in samples.items()},samples=samples,evals=evals,modes=modes))
    old.close();new.close();print(dt.__name__,kind,seed,flush=True)
 profiles=[]
 for dt in ('float32','float64'):
  for kind in ('forest','chain','dag'):
   train=[x for x in rows if x['dtype']==dt and x['kind']==kind and x['seed']==301]
   cand=[(sum(x['ns'][b if x['patch']<=cut else 'scan'] for x in train),b,cut) for b in ('sparse','b32','b128','b512','b2048') for cut in (0,1,9,82,410,820,8195)]
   _,b,cut=min(cand);held=[]
   for seed in (302,303):
    rr=[x for x in rows if x['dtype']==dt and x['kind']==kind and x['seed']==seed];selected=sum(x['ns'][b if x['patch']<=cut else 'scan'] for x in rr);held.append(sum(x['ns']['old_auto'] for x in rr)/selected)
   profiles.append(dict(dtype=dt,kind=kind,budget=b,cutoff=cut,heldout=held,accepted=min(held)>=1.05))
 result=dict(checks=checks,rows=rows,edits=edits,profiles=profiles);Path('bench_results.json').write_text(json.dumps(result,indent=2));print('checks',checks,'profiles',profiles)
if __name__=='__main__':run()
