"""Opt-in CUDA microbenchmarks. No device access at import; fail closed on unavailable GPU."""
import argparse,json,time,pathlib,traceback,sys
import numpy as np
P=pathlib.Path(__file__).parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=2**20);p.add_argument('--device',type=int,default=0);p.add_argument('--allow-other-gpu',action='store_true');p.add_argument('--repeats',type=int,default=21);p.add_argument('--output',type=pathlib.Path,default=P/'gpu_results.json');a=p.parse_args()
    if not 1<=a.n<=2**24 or not 5<=a.repeats<=100: p.error('bounded n/repeats required')
    report={'scope':'CUDA microbenchmarks, not full renderer','tests':{},'status':'BLOCKED','n':a.n}
    try:
        import cupy as cp
        if not 0<=a.device<cp.cuda.runtime.getDeviceCount():raise RuntimeError('CUDA device unavailable')
        cp.cuda.Device(a.device).use();props=cp.cuda.runtime.getDeviceProperties(a.device);name=props['name'];name=name.decode() if isinstance(name,bytes) else str(name);report['device']=name
        if 'RTX 3080' not in name and not a.allow_other_gpu:raise RuntimeError('Target GPU is not RTX 3080; explicit --allow-other-gpu required')
        report['cuda_runtime']=cp.cuda.runtime.runtimeGetVersion();report['cupy']=cp.__version__
    except Exception as e:
        report['reason']=str(e);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return 2
    from engine import oracle
    n=a.n;R=np.random.default_rng(20261207);x=R.integers(0,2**32,n,dtype=np.uint32);y=R.integers(0,2**32,n,dtype=np.uint32);k=R.integers(0,4,n,dtype=np.uint8)
    X,Y,K=map(cp.asarray,(x,y,k));O=cp.empty_like(X);T=cp.empty_like(X);stream=cp.cuda.Stream(non_blocking=True);cp.cuda.Stream.null.synchronize()
    mod=cp.RawModule(code=(P/'kernels.cu').read_text(),options=('--std=c++11','--fmad=false')); kernels={};N=np.int32(n)
    def run(name,args,b=256,grid=None,shared=0):
        if name not in kernels:kernels[name]=mod.get_function(name)
        kernels[name]((grid or (n+b-1)//b,),(b,),args,shared_mem=shared,stream=stream)
    def check(expected):
        stream.synchronize();got=cp.asnumpy(O)
        if got.tobytes()!=expected.tobytes():raise AssertionError('byte mismatch: '+str(np.count_nonzero(got!=expected)))
    def pair(cands,expected,initial=None):
        for f in cands.values():
            if initial is None:O.fill(0xdeadbeef)
            else:O.set(initial)
            cp.cuda.Stream.null.synchronize();f();check(expected)
        samples={s:[] for s in cands};wall={s:[] for s in cands}
        for _ in range(a.repeats):
            for s in R.permutation(list(cands)):
                start,end=cp.cuda.Event(),cp.cuda.Event();t=time.perf_counter_ns();start.record(stream);cands[s]();end.record(stream);end.synchronize();wall[s].append((time.perf_counter_ns()-t)/1e6);samples[s].append(cp.cuda.get_elapsed_time(start,end))
        return {'mismatches':0,'candidates':{s:{'gpu_median_ms':float(np.median(v)),'gpu_p95_ms':float(np.percentile(v,95)),'host_wall_median_ms':float(np.median(wall[s])),'raw_gpu_ms':v} for s,v in samples.items()}}
    def test(id,fn):
        try:report['tests'][id]={'status':'PASS',**fn()}
        except Exception as e:report['tests'][id]={'status':'FAIL','error':str(e),'trace':traceback.format_exc()}
        a.output.write_text(json.dumps(report,indent=2))
    args=(X,Y,K,O,N);ref=oracle(x,y,k)
    test('D03_block_size',lambda:pair({str(b):lambda b=b:run('dense',args,b) for b in (64,128,256,512)},ref))
    test('D06_grid_stride_proxy',lambda:pair({'dense':lambda:run('dense',args),'grid_stride':lambda:run('grid_stride',args,grid=max(1,int(props['multiProcessorCount'])*4))},ref))
    test('D04_fusion',lambda:pair({'split':lambda:(run('stage1',(X,Y,T,N)),run('stage2',(T,O,N))),'fused':lambda:run('fused',(X,Y,O,N))},(x*np.uint32(3)+y)*np.uint32(36)))
    test('C07_shared_memory',lambda:pair({'global':lambda:run('stencil_global',(X,O,N)),'shared':lambda:run('stencil_shared',(X,O,N),shared=258*4)},np.roll(x,1)+np.uint32(3)*x+np.roll(x,-1)))
    def constant():
        lut=R.integers(0,2**32,256,dtype=np.uint32);L=cp.asarray(lut);G=cp.ndarray((256,),cp.uint32,memptr=mod.get_global('factors'));G.set(lut);cp.cuda.Stream.null.synchronize()
        return pair({'global':lambda:run('lut_global',(X,L,O,N)),'constant':lambda:run('lut_constant',(X,O,N))},lut[x&255])
    test('C08_constant_memory',constant)
    def decode():
        residual=cp.asarray(x^y);cp.cuda.Stream.null.synchronize();return pair({'xor_decode':lambda:run('decode',(Y,residual,O,N)),'device_copy':lambda:cp.cuda.runtime.memcpyAsync(O.data.ptr,X.data.ptr,X.nbytes,cp.cuda.runtime.memcpyDeviceToDevice,stream.ptr)},x)
    test('C13_xor_decode_component',decode)
    def graph():
        def chain():
            for _ in range(16):run('fused',(X,Y,O,N))
        chain();stream.synchronize();stream.begin_capture();chain();g=stream.end_capture();return pair({'direct_16':chain,'graph_16':lambda:g.launch(stream=stream)},(x*np.uint32(3)+y)*np.uint32(36))
    test('D07_cuda_graph',graph)
    def updates():
        result={}
        for frac in (0,.0001,.001,.01,.05,.1,.5,1.):
            ids=np.sort(R.choice(n,int(n*frac),replace=False)).astype(np.int32);xx=x.copy();xx[ids]^=np.uint32(123);DX=cp.asarray(xx);I=cp.asarray(ids);cp.cuda.Stream.null.synchronize()
            result[str(frac)]=pair({'dense':lambda:run('dense',(DX,Y,K,O,N)),'sparse':lambda:run('sparse',(DX,Y,K,O,I,np.int32(ids.size)),grid=(ids.size+255)//256) if ids.size else None},oracle(xx,y,k),ref)
        return {'fractions':result}
    test('E03_dirty_updates',updates)
    report['status']='PASS' if all(v['status']=='PASS' for v in report['tests'].values()) else 'FAIL';a.output.write_text(json.dumps(report,indent=2));print(json.dumps({'status':report['status'],'device':name,'tests':{k:v['status'] for k,v in report['tests'].items()}},indent=2));return 0 if report['status']=='PASS' else 1
if __name__=='__main__':sys.exit(main())
