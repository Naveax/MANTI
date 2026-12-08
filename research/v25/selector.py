"""Offline calibrated selection for the tested SoA affine profiles only."""
import json
from pathlib import Path
import numpy as np
from engine import Model,plain
from bitcodec import encode
PROFILES=json.loads(Path(__file__).with_name('tune_results.json').read_text())['rows']
class AdaptiveAffine:
 def __init__(self,x,kind='unknown'):
  self.model=None;self.raw=None
  x=np.asarray(x)
  if x.ndim!=2 or x.shape[0]!=3 or x.dtype not in (np.dtype('float32'),np.dtype('float64')):raise ValueError('coordinates')
  self.profile=next((p for p in PROFILES if p['dtype']==str(x.dtype) and p['kind']==kind and x.shape[1]==131077),None)
  self.mode='native';self.tile=256
  if self.profile and self.profile['resident_preference']=='fused':
   self.tile=self.profile['selected']['tile'];self.model=Model([encode(v,self.profile['selected']['block']) for v in x]);self.mode='fused'
  else:self.raw=np.array(x,copy=True,order='C')
 def run(self,out,m):
  if self.mode=='fused':self.model.fused(out,m,self.tile)
  elif self.raw is not None:plain(self.raw,out,m)
  else:raise RuntimeError('closed')
 def close(self):
  if self.model:self.model.close();self.model=None
  self.raw=None;self.mode='closed'
