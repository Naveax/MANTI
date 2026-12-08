"""Apply only held-out accepted profiles. Unknown workloads use V29-style policy.
Profile data is trusted local research metadata, not user supplied input.
"""
import json
from pathlib import Path
class Selector:
 def __init__(self):
  self.profiles={(p['dtype'],p['kind']):p for p in json.loads(Path(__file__).with_name('bench_results.json').read_text())['profiles'] if p['accepted']}
 def update(self,engine,ids,values,kind):
  p=self.profiles.get((engine.dtype.name,kind)) if engine.n==8195 else None
  if p is None:
   return engine.update(ids,values,'sparse' if len(ids)<=engine.threshold*engine.n else 'scan')
  if len(ids)>p['cutoff']:return engine.update(ids,values,'scan')
  b=p['budget'];return engine.update(ids,values,'sparse') if b=='sparse' else engine.update(ids,values,'budget',budget=int(b[1:]))
