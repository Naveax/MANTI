"""Exact unsigned multi-limb expression DAG. CPU backend; single caller, no mutation of inputs."""
import ctypes as c
from pathlib import Path
import numpy as np,json
LIB=c.CDLL(str(Path(__file__).resolve().with_name('libwide.so')));call=LIB.run
call.argtypes=[c.c_int]*3+[c.c_void_p]*4+[c.c_size_t];call.restype=c.c_int
OPS={'add':0,'sub':1,'mul':2,'xor':3,'and':4,'or':5}
class Program:
 def __init__(self,bits,ninputs):
  if bits not in (128,256,512,1024) or type(ninputs)!=int or not 1<=ninputs<=64:raise ValueError('signature')
  self.bits=bits;self.ninputs=ninputs;self.nodes=[('input',i) for i in range(ninputs)];self.outputs=[]
 def const(self,x):
  if type(x)!=int or not 0<=x<1<<self.bits:raise ValueError('constant range')
  self.nodes.append(('const',x));return len(self.nodes)-1
 def op(self,op,a,b):
  if op not in OPS or any(type(i)!=int or not 0<=i<len(self.nodes) for i in (a,b)):raise ValueError('operation')
  self.nodes.append((op,a,b));return len(self.nodes)-1
 def output(self,*ids):
  if not ids or any(type(i)!=int or not 0<=i<len(self.nodes) for i in ids):raise ValueError('outputs')
  self.outputs=list(ids);return self
 def compile(self,opt=True):return Compiled(self,opt)
class Compiled:
 def __init__(self,p,opt):
  if not p.outputs:raise ValueError('missing outputs')
  self.bits=p.bits;self.ninputs=p.ninputs;self.nodes=[];mapping=[];intern={};mask=(1<<p.bits)-1
  def put(n):
   if opt and n in intern:return intern[n]
   k=len(self.nodes);self.nodes.append(n);intern[n]=k;return k
  for op,*a in p.nodes:
   if op not in OPS:mapping.append(put((op,*a)));continue
   i,j=(mapping[k] for k in a);ni,nj=self.nodes[i],self.nodes[j];ci=ni[1] if ni[0]=='const' else None;cj=nj[1] if nj[0]=='const' else None
   k=None
   if opt:
    if ci is not None and cj is not None:k=put(('const',{'add':ci+cj,'sub':ci-cj,'mul':ci*cj,'xor':ci^cj,'and':ci&cj,'or':ci|cj}[op]&mask))
    elif i==j and op in ('sub','xor'):k=put(('const',0))
    elif i==j and op in ('and','or'):k=i
    elif op in ('add','or','xor') and (ci==0 or cj==0):k=j if ci==0 else i
    elif op=='sub' and cj==0:k=i
    elif op in ('and','mul') and (ci==0 or cj==0):k=put(('const',0))
    elif op=='mul' and (ci==1 or cj==1):k=j if ci==1 else i
    elif op=='and' and (ci==mask or cj==mask):k=j if ci==mask else i
    if op!='sub' and j<i:i,j=j,i
   mapping.append(put((op,i,j)) if k is None else k)
  self.outputs=[mapping[i] for i in p.outputs];live=set(self.outputs);todo=list(live)
  while todo:
   n=todo.pop()
   if self.nodes[n][0] in OPS:
    for k in self.nodes[n][1:]:
     if k not in live:live.add(k);todo.append(k)
  self.order=sorted(live) if opt else list(range(len(self.nodes)))
  self.count=sum(self.nodes[i][0] in OPS for i in self.order)
  # Results are hardware specific; default to 64-bit limb route if no calibration exists.
  self.route={}
  path=Path(__file__).with_name('baseline_results.json')
  if path.exists():
   for r in json.loads(path.read_text())['results']:
    if r['bits']==self.bits and r['op'] in OPS:self.route[r['op']]={'limb32':0,'limb64':1,'boost_fixed':2}[r['best']]
 def run(self,x):
  if not isinstance(x,np.ndarray) or x.dtype!=np.uint64 or x.ndim!=3 or x.shape[0]!=self.ninputs or x.shape[2]!=self.bits//64 or not x.flags.c_contiguous:raise ValueError('input shape/type/layout')
  n=x.shape[1];s=np.zeros(n,np.uint32);values={};uses={i:0 for i in self.order};pool=[]
  for i in self.order:
   if self.nodes[i][0] in OPS:
    for j in self.nodes[i][1:]:uses[j]+=1
  for i in self.outputs:uses[i]+=1
  for i in self.order:
   op,*a=self.nodes[i]
   if op=='input':values[i]=x[a[0]]
   elif op=='const':
    v=np.array([(a[0]>>(64*j))&((1<<64)-1) for j in range(self.bits//64)],np.uint64);values[i]=np.tile(v,(n,1))
   else:
    q=pool.pop() if pool else np.empty((n,self.bits//64),np.uint64);u,v=(values[j] for j in a)
    if n and not call(self.bits,self.route.get(op,1),OPS[op],u.ctypes.data,v.ctypes.data,s.ctypes.data,q.ctypes.data,n):raise RuntimeError('backend')
    values[i]=q
    for j in a:
     uses[j]-=1
     if uses[j]==0:
      old=values.pop(j)
      if self.nodes[j][0] in OPS:pool.append(old)
  return np.stack([values[i] for i in self.outputs])
