"""Typed exact expression compiler: independent lanes, multistage DAG.
Single writer. No user-provided code executed; generated source uses fixed op templates.
Integer arithmetic modulo word size, floating ordered IEEE operations, no fastmath.
"""
import numpy as np
from numba import njit
from collections import Counter
OPS={'add':np.add,'sub':np.subtract,'mul':np.multiply,'neg':np.negative}
SYMBOL={'add':'+','sub':'-','mul':'*'}
DTYPES={'uint32','uint64','int64','float32','float64'}

class Program:
    def __init__(self,dtype,ninputs):
        self.dtype=np.dtype(dtype)
        if self.dtype.name not in DTYPES or not isinstance(ninputs,int) or not 1<=ninputs<=64:raise ValueError('invalid signature')
        self.ninputs=ninputs;self.nodes=[('input',i) for i in range(ninputs)];self.outputs=[]
    def const(self,v):
        v=np.asarray(v,dtype=self.dtype)
        if v.ndim:raise ValueError('scalar constant required')
        self.nodes.append(('const',v.tobytes()));return len(self.nodes)-1
    def op(self,op,*args):
        if op not in OPS or len(args)!=(1 if op=='neg' else 2) or any(not isinstance(i,int) or not 0<=i<len(self.nodes) for i in args):raise ValueError('invalid expression')
        self.nodes.append((op,*args));return len(self.nodes)-1
    def output(self,*ids):
        if not ids or any(not isinstance(i,int) or not 0<=i<len(self.nodes) for i in ids):raise ValueError('invalid outputs')
        self.outputs=list(ids);return self
    def oracle(self,x):
        v=[]
        with np.errstate(all='ignore'):
            for node in self.nodes:
                op,*a=node
                if op=='input':r=x[a[0]]
                elif op=='const':r=np.frombuffer(a[0],dtype=self.dtype)[0]
                else:r=OPS[op](*(v[i] for i in a),dtype=self.dtype)
                v.append(r)
        return np.stack([np.broadcast_to(v[i],(x.shape[1],)) for i in self.outputs])

def lower(p,opt=True):
    if not p.outputs:raise ValueError('no outputs')
    nodes=[];mapping=[];intern={};counts=Counter()
    def put(node):
        if opt and node in intern:counts['cse']+=1;return intern[node]
        i=len(nodes);nodes.append(node);intern[node]=i;return i
    for op,*a in p.nodes:
        if op in ('input','const'):mapping.append(put((op,*a)));continue
        a=tuple(mapping[i] for i in a);parents=[nodes[i] for i in a]
        if opt and all(n[0]=='const' for n in parents):
            with np.errstate(all='ignore'):
                r=OPS[op](*(np.frombuffer(n[1],p.dtype)[0] for n in parents),dtype=p.dtype)
            mapping.append(put(('const',r.tobytes())));counts['fold']+=1;continue
        if opt and p.dtype.kind in 'iu' and len(a)==2:
            c=[np.frombuffer(n[1],p.dtype)[0].item() if n[0]=='const' else None for n in parents]
            chosen=None
            if op=='add':chosen=a[1] if c[0]==0 else a[0] if c[1]==0 else None
            elif op=='sub' and c[1]==0:chosen=a[0]
            elif op=='mul':chosen=a[0] if c[0]==0 else a[1] if c[1]==0 else a[1] if c[0]==1 else a[0] if c[1]==1 else None
            if chosen is not None:mapping.append(chosen);counts['identity']+=1;continue
        mapping.append(put((op,*a)))
    outputs=[mapping[i] for i in p.outputs]
    # DCE: prune only unused pure nodes; no side effects in IR.
    if opt:
        live=set(outputs);stack=list(outputs)
        while stack:
            i=stack.pop();op,*a=nodes[i]
            if op in OPS:
                for j in a:
                    if j not in live:live.add(j);stack.append(j)
        remap={j:i for i,j in enumerate(sorted(live))};counts['dead']=len(nodes)-len(live)
        nodes=[(op,*(remap[j] for j in a)) if op in OPS else (op,*a) for i,(op,*a) in enumerate(nodes) if i in live];outputs=[remap[i] for i in outputs]
    return nodes,outputs,dict(counts)

class Compiled:
    def __init__(self,p,opt=True):
        self.dtype=p.dtype;self.ninputs=p.ninputs;self.noutputs=len(p.outputs)
        self.nodes,self.outputs,self.optimizations=lower(p,opt)
        self.op_count=sum(n[0] in OPS for n in self.nodes)
        const=[];lines=[]
        for i,(op,*a) in enumerate(self.nodes):
            if op=='input':rhs=f'x[{a[0]},j]'
            elif op=='const':rhs=f'c[{len(const)}]';const.append(np.frombuffer(a[0],p.dtype)[0])
            elif op=='neg':rhs=f'DT(-v{a[0]})'
            else:rhs=f'DT(v{a[0]} {SYMBOL[op]} v{a[1]})'
            lines.append(f'    v{i} = {rhs}')
        lines += [f'    out[{i},j] = v{k}' for i,k in enumerate(self.outputs)]
        ns={'DT':p.dtype.type};self.constants=np.asarray(const,dtype=p.dtype)
        self.source='def lane(x,out,c,j):\n'+'\n'.join(lines)+'\n'
        exec(self.source,ns);lane=njit(inline='always',fastmath=False)(ns['lane'])
        @njit(fastmath=False)
        def dense(x,out,c):
            for j in range(x.shape[1]):lane(x,out,c,j)
        @njit(fastmath=False)
        def sparse(x,out,c,ids,n):
            for k in range(n):lane(x,out,c,ids[k])
        self.dense=dense;self.sparse=sparse
    def run(self,x,out=None):
        if not isinstance(x,np.ndarray) or x.dtype!=self.dtype or x.ndim!=2 or x.shape[0]!=self.ninputs or not x.flags.c_contiguous:raise ValueError('invalid input matrix')
        if out is None:out=np.empty((self.noutputs,x.shape[1]),self.dtype)
        if not isinstance(out,np.ndarray) or out.shape!=(self.noutputs,x.shape[1]) or out.dtype!=self.dtype or not out.flags.c_contiguous or not out.flags.writeable or np.shares_memory(x,out):raise ValueError('invalid output matrix')
        self.dense(x,out,self.constants);return out

@njit
def valid(ids,mark):
    n=0
    for j in range(ids.size):
        i=ids[j]
        if i<0 or i>=mark.size or mark[i]:
            for k in range(n):mark[ids[k]]=0
            return False
        mark[i]=1;n+=1
    for k in range(n):mark[ids[k]]=0
    return True

@njit
def commit(ids,vals,x,xb,vb,mark,dirty,n):
    for k in range(ids.size):
        i=ids[k]
        if xb[i]!=vb[k]:
            x[i]=vals[k]
            if not mark[i]:mark[i]=1;dirty[n]=i;n+=1
    return n

@njit
def clear(mark,dirty,n):
    for k in range(n):mark[dirty[k]]=0

class State:
    """Batch updates across input channels, union of changed lanes. No concurrent writers."""
    def __init__(self,kernel,x,threshold=.025,route='auto'):
        if route not in ('auto','full','sparse') or not 0<=threshold<=1:raise ValueError('invalid route')
        self.k=kernel;self.x=x.copy(order='C');self.out=kernel.run(self.x);self.threshold=threshold;self.route=route
        self.mark=np.zeros(x.shape[1],np.uint8);self.valid=np.zeros_like(self.mark);self.dirty=np.empty(x.shape[1],np.int64)
        self.bits=np.dtype('uint'+str(x.dtype.itemsize*8))
    def update(self,updates):
        pending=[];seen=set()
        for ch,ids,vals in updates:
            if not isinstance(ch,(int,np.integer)) or ch in seen or not 0<=ch<self.x.shape[0]:raise ValueError('invalid channel')
            seen.add(ch);ids=np.asarray(ids);vals=np.asarray(vals)
            if ids.ndim!=1 or ids.dtype.kind not in 'iu' or vals.dtype!=self.x.dtype or vals.shape!=ids.shape:raise ValueError('invalid update')
            ids=np.ascontiguousarray(ids,dtype=np.int64);vals=np.ascontiguousarray(vals)
            if not valid(ids,self.valid):raise ValueError('invalid ids')
            pending.append((ch,ids,vals))
        n=0
        for ch,ids,vals in pending:n=commit(ids,vals,self.x[ch],self.x[ch].view(self.bits),vals.view(self.bits),self.mark,self.dirty,n)
        if not n:return 'skip'
        mode=self.route if self.route!='auto' else ('sparse' if n<=self.x.shape[1]*self.threshold else 'full')
        if mode=='sparse':self.k.sparse(self.x,self.out,self.k.constants,self.dirty,n)
        else:self.k.dense(self.x,self.out,self.k.constants)
        clear(self.mark,self.dirty,n);return mode

    def update_ranges(self,updates):
        """At most one contiguous interval per channel, validate all before writes."""
        pending=[];seen=set();size=self.x.shape[1]
        for ch,start,vals in updates:
            if not isinstance(ch,(int,np.integer)) or ch in seen or not 0<=ch<self.x.shape[0] or not isinstance(start,(int,np.integer)) or not 0<=start<=size:raise ValueError('invalid range')
            seen.add(ch);vals=np.asarray(vals)
            if vals.ndim!=1 or vals.dtype!=self.x.dtype or vals.size>size-start:raise ValueError('invalid range payload')
            pending.append((ch,int(start),np.ascontiguousarray(vals)))
        # Dense branch avoids constructing an index vector/dirty list entirely.
        total=sum(v.size for _,_,v in pending)
        if self.route=='full' or (self.route=='auto' and total>size*self.threshold):
            changed=False
            for ch,start,v in pending:
                dest=self.x[ch,start:start+v.size]
                if not np.array_equal(dest.view(self.bits),v.view(self.bits)):
                    dest[:]=v;changed=True
            if not changed:return 'skip'
            self.k.dense(self.x,self.out,self.k.constants);return 'full-range'
        n=0
        for ch,start,v in pending:n=commit_range(start,v,self.x[ch],self.x[ch].view(self.bits),v.view(self.bits),self.mark,self.dirty,n)
        if not n:return 'skip'
        self.k.sparse(self.x,self.out,self.k.constants,self.dirty,n);clear(self.mark,self.dirty,n);return 'sparse-range'

@njit
def commit_range(start,vals,x,xb,vb,mark,dirty,n):
    for k in range(vals.size):
        i=start+k
        if xb[i]!=vb[k]:
            x[i]=vals[k]
            if not mark[i]:mark[i]=1;dirty[n]=i;n+=1
    return n

def choose_dense(p,train,repeat=15,margin=.05):
    """Benchmark candidate kernels on representative data; only pick opt if >= margin gain.
    Training equality is checked against oracle; not a proof on future inputs.
    """
    from time import perf_counter_ns
    if repeat<3 or not 0<=margin<1:raise ValueError('invalid tuning settings')
    ks=[Compiled(p,False),Compiled(p,True)];ref=p.oracle(train);outs=[k.run(train) for k in ks];ut='uint'+str(p.dtype.itemsize*8)
    for o in outs:
        if not np.array_equal(o.view(ut),ref.view(ut)):raise ValueError('candidate failed exact validation')
    ts=[[],[]]
    for j in range(repeat):
        for i in ([0,1] if j%2==0 else [1,0]):
            t=perf_counter_ns();ks[i].run(train,outs[i]);ts[i].append(perf_counter_ns()-t)
    med=[float(np.median(v)) for v in ts];i=int(med[1]<(1-margin)*med[0]);return ks[i],{'selected':['original','optimized'][i],'median_ns':med,'samples_ns':ts,'margin':margin}
