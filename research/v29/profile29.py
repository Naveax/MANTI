"""Opt-in measured profile. Caller supplies topology class; no claim for unmeasured hardware."""
from pathlib import Path
import json
from dag import DAG

class ProfiledDAG(DAG):
 def __init__(self,parents,local,kind,profile_file=None):
  super().__init__(parents,local)
  self.kind=kind;self.profile=None
  if profile_file is not None:
   rows=json.loads(Path(profile_file).read_text())['profiles']
   self.profile=next((p for p in rows if p['dtype']==self.dtype.name and p['kind']==kind and p['n']==self.n and p['accepted']),None)
 def replace_topology(self,parents,local=None):
  super().replace_topology(parents,local);self.profile=None
 def update(self,ids,values,mode='auto'):
  if mode=='auto' and self.profile:
   mode='sparse' if len(ids)<=self.profile['max_sparse_patch'] else self.profile['dense']
  return super().update(ids,values,mode)
