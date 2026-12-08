"""Explicit CPU calibration; no assumption that a winner generalizes to another workload."""
import time
import numpy as np
from engine import MatrixPlan,prepare

def calibrate(a,b,legacy=None,expected_calls=1000):
 if type(expected_calls) is not int or expected_calls<1:raise ValueError('positive expected_calls required')
 start=time.perf_counter_ns()
 try:pr=prepare(a,b)
 except OverflowError:
  if legacy is None:raise
  plan=legacy.Plan(a,b);return plan,dict(selected='v19-wide',reason='uint64 bound exceeded')
 aa,bb,bound=pr
 if bound==0:return MatrixPlan(aa,bb,'zero',prepared=pr),dict(selected='zero',reason='proven zero')
 # Full calibration is explicit; skip for one-shot jobs.
 if expected_calls==1:return (legacy.Plan(aa,bb) if legacy is not None else MatrixPlan(aa,bb,'numpy',prepared=pr)),dict(selected='baseline',reason='one shot')
 ref=aa.astype(np.uint64)@bb.astype(np.uint64)
 plans={};times={};build={}
 def add(name,fn):
  t=time.perf_counter_ns();p=fn();build[name]=(time.perf_counter_ns()-t)/1e6
  if not np.array_equal(p.compute(),ref):raise ArithmeticError('candidate mismatch: '+name)
  plans[name]=p
 for mode in ('numpy','scipy'):add(mode,lambda:MatrixPlan(aa,bb,mode,prepared=pr))
 for mode in ('dense','csr'):
  for tile in sorted(set([16,32,48,64,96,128,min(4096,bb.shape[1])])):
   add(f'{mode}:{tile}',lambda:MatrixPlan(aa,bb,mode,tile,pr))
 if legacy is not None:
  for mode in legacy.candidates(aa,bb):
   if mode in ('native8','native16','native32','avx2','vnni'):add('v19:'+mode,lambda:legacy.Plan(aa,bb,mode))
 for name,p in plans.items():
  samples=[]
  for _ in range(9):
   t=time.perf_counter_ns();p.compute();samples.append((time.perf_counter_ns()-t)/1e6)
  times[name]=float(np.median(samples))
 base=min((x for x in plans if x in ('numpy','scipy') or x.startswith('v19:')),key=lambda x:build[x]+expected_calls*times[x]);cost=build[base]+expected_calls*times[base]
 new=min(plans,key=lambda x:build[x]+expected_calls*times[x]);calibration=(time.perf_counter_ns()-start)/1e6
 # For repeated work, require at least 5% savings even after calibration expense.
 chosen=new if calibration+build[new]+expected_calls*times[new]<=cost*.95 else base
 delta=times[base]-times[new];breakeven=max(0.,calibration+build[new]-build[base])/delta if delta>0 else None
 return plans[chosen],dict(selected=chosen,baseline=base,fastest_projected=new,calibration_ms=calibration,break_even_calls=breakeven,times_ms=times,build_ms=build,expected_calls=expected_calls)
