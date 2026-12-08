"""V24/V26 selector. Explicit profile label, finite bounded domain, single writer.
Speed policy uses precomputed measurements only for matching scene shape; memory
policy prefers compressed state and is not a hard memory budget guarantee.
"""
import json,sys
from pathlib import Path
import numpy as np
from engine26 import Engine,bounded
base=Path(__file__).with_name('baseline');sys.path.insert(0,str(base))
from grouped import Grouped
PROFILE=json.loads(Path(__file__).with_name('results.json').read_text())['cases']
def plan(dtype,n,G,J,kind,expected_cycles,policy='speed'):
 if policy not in ('speed','memory') or type(expected_cycles)!=int or expected_cycles<0:raise ValueError('policy/cycles')
 hit=next((c for c in PROFILE if c['holdout'][0]['dtype']==np.dtype(dtype).name and c['holdout'][0]['kind']==kind),None)
 if hit is None or (n,G,J)!=(65539,256,128):return ('v26' if policy=='memory' else 'v24'),{'block':256,'tile':256,'threshold':.35}
 config=hit['chosen'];h=hit['holdout'];saving=min(sum(r['ms']['v24']-r['ms']['v26'] for r in v['rows']) for v in h);prep=max(0,max(v['prep_ms']-v['baseprep_ms'] for v in h));ratio=min(sum(r['ms']['v24'] for r in v['rows'])/sum(r['ms']['v26'] for r in v['rows']) for v in h)
 use=policy=='memory' or (ratio>=1.05 and saving>0 and expected_cycles*saving>=prep)
 return ('v26' if use else 'v24'),config
class Adaptive:
 def __init__(self,x,w,j,g,nj,kind,expected_cycles=0,policy='speed'):
  self.engine=None;x,w=np.asarray(x),np.asarray(w)
  if not bounded(x) or not bounded(w):raise ValueError('finite bounded input')
  self.backend,self.config=plan(x.dtype,len(x),len(w),nj,kind,expected_cycles,policy)
  self.engine=Engine(x,w,j,g,nj,self.config['block']) if self.backend=='v26' else Grouped(x,w,j,g,nj,threshold=.35)
 def update(self,m):
  if self.backend=='v26':return self.engine.update(m,self.config['threshold'],self.config['tile'])
  if not bounded(np.asarray(m)):raise ValueError('matrix values')
  return self.engine.update(m,'adaptive_gather')
 def result(self):return self.engine.result()
 def close(self):
  if self.engine is not None:self.engine.close();self.engine=None
