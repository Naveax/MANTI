"""Immutable input plan calibration. CPU only; cost includes calibration and build."""
import time,random,numpy as np
from engine import Plan,Blend,reference,physical,step
class FrozenReference:
 def __init__(self,fn):self.fn=fn
 def run(self):return self.fn()
def choose(builders,baseline_names,reference_plan,expected_calls):
 if type(expected_calls)!=int or expected_calls<1:raise ValueError('positive repeat count required')
 if expected_calls==1:return reference_plan,{'selected':'reference','reason':'one-shot'}
 start=time.perf_counter_ns();ref=reference_plan.run().tobytes();plans={};build={};reject=[]
 for k,fn in builders.items():
  t=time.perf_counter_ns()
  try:p=fn()
  except ValueError:reject.append(k);continue
  build[k]=(time.perf_counter_ns()-t)/1e6
  if p.run().tobytes()!=ref:reject.append(k);continue
  plans[k]=p
 if not all(k in plans for k in baseline_names):return reference_plan,{'selected':'reference','rejected':reject}
 rounds=[]
 for seed in (101,202):
  rng=random.Random(seed);ts={k:[] for k in plans}
  for _ in range(9):
   keys=list(plans);rng.shuffle(keys)
   for k in keys:
    t=time.perf_counter_ns();plans[k].run();ts[k].append((time.perf_counter_ns()-t)/1e6)
  rounds.append({k:float(np.median(v)) for k,v in ts.items()})
 times={k:max(r[k] for r in rounds) for k in plans};baseline=min(baseline_names,key=lambda k:build[k]+expected_calls*times[k]);best=min(plans,key=lambda k:build[k]+expected_calls*times[k]);cost=(time.perf_counter_ns()-start)/1e6
 stable=all(r[baseline]/r[best]>=1.05 for r in rounds);basecost=build[baseline]+expected_calls*times[baseline];chosen=best if stable and cost+expected_calls*times[best]<=.95*basecost else baseline
 return plans[chosen],dict(selected=chosen,baseline=baseline,fastest=best,times_ms=times,build_ms=build,calibration_ms=cost,rejected=reject,expected_calls=expected_calls)
def chain(x,m,e,shifts,expected_calls=1000):
 base=Plan(x,m,e,shifts,'staged');x=base.x.copy();m=np.array(m,copy=True);shifts=tuple(shifts);f=base.m.copy();ref=FrozenReference(lambda:reference(x,f))
 return choose({k:lambda k=k:Plan(x,m,e,shifts,k) for k in ('staged','fused','int','float')},('staged','fused'),ref,expected_calls)
def deformation(x,m,e,w,s,g,expected_calls=1000):
 base=Blend(x,m,e,w,s,g,False);x=base.x.copy();m=np.array(m,copy=True);w=np.array(w,copy=True);g=base.g.copy();f=base.m.copy();weights=base.w.copy()
 def calc():
  out=None
  for j in range(4):
   z=step(x,f[j])*weights[g,j,None];out=z if out is None else out+z
  return out
 return choose({'base':lambda:Blend(x,m,e,w,s,g,False),'group':lambda:Blend(x,m,e,w,s,g,True)},('base',),FrozenReference(calc),expected_calls)
