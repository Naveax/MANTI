"""Conservative calibrated per-frame direct/tile choice; unknown shapes use tile."""
import json
from pathlib import Path
import numpy as np
from engine27 import Engine
P=Path(__file__).with_name('profile.json')
def plan(dtype,n,G,J,kind,block):
 if (n,G,J,block)!=(65539,256,128,256):return 0
 profiles=json.loads(P.read_text())
 return int(profiles.get(f'{np.dtype(dtype).name}:{kind}',0))
class Adaptive:
 def __init__(self,x,w,j,g,nj,kind,block=256):
  x,w=np.asarray(x),np.asarray(w);self.mask=plan(x.dtype,len(x),len(w),nj,kind,block);self.engine=Engine(x,w,j,g,nj,block)
 def update(self,m):return self.engine.update(m,.35,256,self.mask)
 def result(self):return self.engine.result()
 def close(self):self.engine.close()
 @property
 def memory(self):return self.engine.memory
