"""MANTI pilot: real runtime matrices through a pinned self-host STC compiler.
All outputs verified, not a checksum-only or constant input workload.
"""
import sys, pathlib, subprocess, struct, hashlib, random, statistics, time, os, csv, json
UP=pathlib.Path(sys.argv[1]); COMP=pathlib.Path(sys.argv[2]); OUT=pathlib.Path(sys.argv[3]); REPO=pathlib.Path(sys.argv[4])
OUT.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(UP/"experiments/firin-selfhost-seed"))
from test_stc_lea_muladd import run, frame, lex_oracle, put, pack
def words(b):return list(struct.unpack("<"+"Q"*(len(b)//8),b))
def ir(src):
    raw=src.encode();status,tokens=run(COMP/"plain/lexer",frame(raw))
    assert status==0 and tokens==lex_oracle(raw),("lexer",status)
    status,data=run(COMP/"plain/parser",tokens)
    assert status==0,("parser",status,src)
    return data
def split(raw):
    w=words(raw);n=w[0];p=n+2
    assert w[n+1]==0 and w[p]==0 and len(w)==p+2+2*w[p+1]
    return w[:p],list(zip(w[p+2::2],w[p+3::2]))
def emit(raw,filename,clock=False):
    status,b=run(COMP/("clock" if clock else "plain")/"emitter",raw)
    assert status==0,("emitter",status,filename)
    put(filename,b)
def source(n,period):
    p=period or n
    pre=f"""array a[{n*n}]
array b[{n*n}]
array c[{n*n}]
let i=0
let j=0
let k=0
let x=0
let t=0
let bad=0
while i<{n*n}
set x=input64
if 1048576<x
if x<18446744073708503040
set bad=65
end
end
set a[i]=x
set i=i+1
end
set i=0
while i<{n*n}
set x=input64
if 1048576<x
if x<18446744073708503040
set bad=65
end
end
set b[i]=x
set i=i+1
end
"""
    if period:
        pre+=f"""set i=0
while i<{n}
set j={p}
while j<{n}
if b[i*{n}+j]!=b[i*{n}+(j%{p})]
set bad=65
end
set j=j+1
end
set i=i+1
end
"""
    body=f"""if bad==0
set i=0
while i<{n}
set j=0
while j<{p}
set k=0
set t=0
while k<{n}
set t=t+a[i*{n}+k]*b[k*{n}+j]
set k=k+1
end
set c[i*{n}+j]=t
set j=j+1
end
"""
    if period:
        body+=f"""set j={p}
while j<{n}
set c[i*{n}+j]=c[i*{n}+(j%{p})]
set j=j+1
end
"""
    body+="set i=i+1\nend\nend\n"
    tail=f"""if bad==0
set i=0
while i<{n*n}
write64 c[i]
set i=i+1
end
set x=x
end
exit bad
"""
    return pre,body,tail
def instrument(pre,body,tail):
    data=ir(pre+body+tail);h,ops=split(data)
    _,start=split(ir(pre+"exit 0\n"))
    _,middle=split(ir(pre+body+"exit 0\n"))
    a,b=len(start)-2,len(middle)-2
    assert start[:-2]==ops[:a] and middle[:-2]==ops[:b]
    assert ops[-1]==(10,0) and ops[-4:-2]==[(6,3),(8,3)],ops[-8:]
    e=len(ops)-4
    def target(t):
        assert 0<=t<len(ops)
        return t+(t>a)+(t>b)+2*(t>e)
    new=[]
    for j,(op,v) in enumerate(ops):
        if j==a:new.append((41,0))
        if j==b:new.append((42,0))
        if j==e:new.extend(((43,0),(9,0)))
        if op in (15,16):v=target(v)
        new.append((op,v))
    return data,pack(*h,0,len(new),*(v for pair in new for v in pair))
def execute(ex,data,size,timed,args=()):
    t=time.perf_counter_ns()
    q=subprocess.run([ex,*args],input=data,capture_output=True,timeout=5)
    elapsed=time.perf_counter_ns()-t
    assert q.returncode==0 and not q.stderr and len(q.stdout)==size+8*timed,(ex,q.returncode,q.stderr,len(q.stdout),size)
    return q.stdout[:size],struct.unpack_from("<Q",q.stdout,size)[0] if timed else elapsed,elapsed
def med(x):return statistics.median(x)
def main():
    cpu=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu})
    rng=random.Random(2421401);order=random.Random(2421402)
    rows=[];checks=0;denials=0
    subprocess.run(["g++","-std=c++17","-O3","-march=native",str(REPO/"experiments/firin-matrix-bridge/reference.cpp"),"-o",str(OUT/"reference")],check=True)
    for n in (8,16,32):
        for p in (0,4,8):
            if p>=n:continue
            name=f"n{n}p{p}";folder=OUT/name;folder.mkdir()
            pre,body,tail=source(n,p)
            (folder/"matrix.stc").write_text(pre+body+tail)
            ordinary,timed=instrument(pre,body,tail)
            emit(ordinary,folder/"stc")
            # Clock emitter without markers must preserve ordinary code bytes.
            emit(ordinary,folder/"stc-clock-unmarked",True)
            assert (folder/"stc").read_bytes()==(folder/"stc-clock-unmarked").read_bytes()
            for mag in (63,1048576):
                cases=[]
                for case in range(6):
                    a=[rng.randint(-mag,mag) for _ in range(n*n)]
                    bb=[[rng.randint(-mag,mag) for _ in range(p or n)] for _ in range(n)]
                    b=[bb[i][j%(p or n)] for i in range(n) for j in range(n)]
                    if case==1:a[0]=-mag;b[0]=mag
                    if p and case==1:
                        for j in range(0,n,p):b[j]=mag
                    expected=[sum(a[i*n+k]*b[k*n+j] for k in range(n)) for i in range(n) for j in range(n)]
                    data=struct.pack("<"+"q"*(2*n*n),*(a+b));want=struct.pack("<"+"q"*(n*n),*expected)
                    for route in ("stc","cpp","manti"):
                        out,ns,proc=execute(folder/"stc" if route=="stc" else OUT/"reference",data,len(want),False,() if route=="stc" else (str(n),str(p),route,"ordinary"))
                        assert out==want,(name,mag,case,route);checks+=len(expected)
                    cases.append((data,want))
                for rep in range(21):
                    data,want=cases[rep%len(cases)]
                    routes=["stc","cpp","manti"];order.shuffle(routes)
                    for route in routes:
                        out,ns,proc=execute(folder/"stc" if route=="stc" else OUT/"reference",data,len(want),False,() if route=="stc" else (str(n),str(p),route,"ordinary"))
                        assert out==want and ns>0;checks+=n*n
                        rows.append((n,p,mag,rep,route,"",proc))
                # Reject full-range violation and nonperiodic B before output.
                for bad in (struct.pack("<q",1048577)+cases[0][0][8:],cases[0][0][:-1]):
                    for route in ("stc",):
                        q=subprocess.run([folder/route],input=bad,capture_output=True,timeout=5)
                        assert q.returncode in (65,74) and not q.stdout;denials+=1
            print("MANTI_STC_PROFILE",name,flush=True)
    with (OUT/"raw.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("n","period","mag","rep","route","body_ns","process_ns"));w.writerows(rows)
    result=[]
    for n,p,mag in sorted({r[:3] for r in rows}):
        v={r:[x[6] for x in rows if x[:3]==(n,p,mag) and x[4]==r] for r in ("stc","cpp","manti")}
        assert all(len(x)==21 for x in v.values())
        result.append(dict(n=n,period=p,mag=mag,process_ns={r:med(x) for r,x in v.items()},body_ns="NOT_MEASURED"))
    report=dict(checks=checks,denials=denials,samples=len(rows),cpu=cpu,profiles=result,scope="Process wall comparison; all routes emit identical full matrix, all include input, validation and output. Kernel body NOT_MEASURED.")
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
