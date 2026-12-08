"""Measured, immutable-input plan selection; no performance or cross-device guarantee."""
import numpy as np,time
from engine import Plan,expected
from bench import sample

class ReferencePlan:
 def __init__(self,x,m,e):self.x=np.array(x,copy=True);self.m=np.array(m,copy=True);self.e=e;self.mode='numpy_reference'
 def run(self):return expected(self.x,self.m,self.e)

def calibrate(x,m,e,expected_calls=1000):
 if type(expected_calls) is not int or expected_calls<1:raise ValueError('positive expected_calls')
 start=time.perf_counter_ns();base=Plan(x,m,e,'staged')
 # NaN payload propagation may differ between implementations; preserve defined NumPy reference.
 if not np.all(np.isfinite(base.x)):return ReferencePlan(x,m,e),{'selected':'numpy_reference','reason':'nonfinite'}
 if expected_calls==1:return ReferencePlan(x,m,e),{'selected':'numpy_reference','reason':'one-shot, strict reference'}
 ref=expected(base.x,np.asarray(m),e);plans={};build={};reject=[]
 for mode in ('staged','fused','grid','grid_soa','compose_int','compose_soa','compose_float'):
  t=time.perf_counter_ns()
  try:p=Plan(x,m,e,mode)
  except ValueError:reject.append(mode);continue
  build[mode]=(time.perf_counter_ns()-t)/1e6
  if p.run().tobytes()!=ref.tobytes():reject.append(mode);continue
  plans[mode]=p
 if not all(k in plans for k in ('staged','fused')):return ReferencePlan(x,m,e),{'selected':'numpy_reference','reason':'baseline mismatch','rejected':reject}
 a,b=sample(plans,9,101),sample(plans,9,202)
 times={k:max(a[k]['median_ms'],b[k]['median_ms']) for k in plans}
 base_name=min(('staged','fused'),key=lambda k:build[k]+expected_calls*times[k]);base_cost=build[base_name]+expected_calls*times[base_name]
 winner=min(plans,key=lambda k:build[k]+expected_calls*times[k]);cal_ms=(time.perf_counter_ns()-start)/1e6
 d=times[base_name]-times[winner];break_even=max(0.,cal_ms-build[base_name])/d if d>0 else None
 # All prepared plans already exist; measured calibration cost includes construction.
 # Require stable speed advantage across both timing rounds and projected >=5% net saving.
 stable=all(t[base_name]['median_ms']/t[winner]['median_ms']>=1.05 for t in (a,b))
 chosen=winner if stable and cal_ms+expected_calls*times[winner]<=.95*base_cost else base_name
 return plans[chosen],dict(selected=chosen,fastest=winner,baseline=base_name,calibration_ms=cal_ms,break_even_calls=break_even,expected_calls=expected_calls,build_ms=build,times_ms=times,rejected=reject)
