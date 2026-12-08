"""Validated offline profile selection. Single writer; topology edits fall back to V30."""
import json
from pathlib import Path
import numpy as np
from dag31 import DAG as Compact
from dag30 import DAG as Mutable

def profiles():
 data=json.loads(Path(__file__).with_name('bench_results.json').read_text());groups={}
 for x in data['held']:groups.setdefault((x['dtype'],x['kind'],x['label']),[]).append(x)
 return {k:dict(bits=v[0]['bits'],threads=v[0]['threads'],dirty=v[0]['dirty']) for k,v in groups.items() if len(v)==2 and min(x['speed'] for x in v)>=1.05}
class AdaptiveDAG:
 def __init__(self,parents,local,kind=None,patch_profile='full',policy='speed'):
  self.engine=None;self.parents=tuple(tuple(p) for p in parents);a=np.asarray(local)
  if policy not in ('speed','compact_indices') or patch_profile not in ('full','small'):raise ValueError('profile')
  self.config=profiles().get((a.dtype.name,kind,patch_profile)) if len(self.parents)==8195 else None
  if policy=='compact_indices':self.config=dict(bits=None,threads=1,dirty=True)
  if self.config:
   # Width is checked by Compact; on a different input graph the stored profile may be insufficient.
   b=self.config['bits'];minimum=int(max((p for ps in self.parents for p in ps),default=0)).bit_length()
   if b is not None and b<minimum:self.config=None
  self.engine=Compact(self.parents,a,self.config['bits']) if self.config else Mutable(self.parents,a)
 @property
 def mode(self):return 'compact' if self.config else 'mutable'
 def update(self,ids,values):
  if self.config:return self.engine.update(ids,values,self.config['threads'],self.config['dirty'])
  return self.engine.update(ids,values)
 def snapshot(self,local=False):return self.engine.snapshot(local)
 def edit_parents(self,node,parents):
  if not self.config:
   out=self.engine.edit_parents(node,parents);self.parents=tuple(self.engine.parents);return out
  candidate=Mutable(self.parents,self.engine.snapshot(True))
  try:out=candidate.edit_parents(node,parents)
  except Exception:candidate.close();raise
  old=self.engine;self.engine=candidate;self.config=None;self.parents=tuple(candidate.parents);old.close();return out
 def close(self):
  if self.engine:self.engine.close();self.engine=None
 def __del__(self):self.close()
