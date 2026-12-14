"""Diagnostic clock benchmark using all-output rolling checksum.
The ordinary pilot remains the full-output correctness evidence.
"""
import pathlib,sys,struct,subprocess,random,statistics,json,csv,os
# pilot sets CLI paths from sys.argv; use the same four arguments.
import pilot as p
MASK=(1<<64)-1
def build(n,period,folder):
    a,b,c=p.source(n,period)
    # Straight-line runtime input loads, no branches before the timer.
    pre=f"array a[{n*n}]\narray b[{n*n}]\narray c[{n*n}]\nlet i=0\nlet j=0\nlet k=0\nlet t=0\nlet hash=1469598103934665603\n"
    pre+="".join(f"set a[{i}]=input64\n" for i in range(n*n))
    pre+="".join(f"set b[{i}]=input64\n" for i in range(n*n))
    body=b.removeprefix("if bad==0\n").removesuffix("end\n")
    body+=f"set i=0\nwhile i<{n*n}\nset hash=(hash^c[i])*1099511628211\nset i=i+1\nend\n"
    tail="write64 hash\nexit 0\n"
    raw=p.ir(pre+body+tail);h,ops=p.split(raw)
    _,prefix=p.split(p.ir(pre+"exit 0\n"))
    begin=len(prefix)-2;stop=len(ops)-3
    assert prefix[:-2]==ops[:begin] and ops[-3:]==[(9,0),(1,0),(10,0)]
    new=[]
    for j,(op,v) in enumerate(ops):
        if j==begin:new.append((41,0))
        if j==stop:new.append((42,0))
        if op in (15,16):
            assert begin<=j<stop and begin<=v<stop
            v+=1
        new.append((op,v))
        if j==stop:new.extend(((43,0),(9,0)))
    marked=p.pack(*h,0,len(new),*(v for pair in new for v in pair))
    (folder/"checksum.stc").write_text(pre+body+tail)
    p.emit(raw,folder/"ordinary")
    p.emit(marked,folder/"clock",True)
    p.emit(raw,folder/"unmarked",True)
    assert (folder/"ordinary").read_bytes()==(folder/"unmarked").read_bytes()
def main():
    assert p.OUT.is_dir()
    cpu=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu})
    ref=p.OUT/"reference"
    subprocess.run(["g++","-std=c++17","-O3","-march=native",str(p.REPO/"experiments/firin-matrix-bridge/checksum_reference.cpp"),"-o",str(ref)],check=True)
    rng=random.Random(2421411);order=random.Random(2421412)
    rows=[];profiles=[];checks=0;skips=[]
    for n in (8,16):
      for period in (0,4,8):
        if period>=n:continue
        folder=p.OUT/f"n{n}p{period}";folder.mkdir()
        try:build(n,period,folder)
        except (AssertionError,subprocess.SubprocessError) as e:
            skips.append(dict(n=n,period=period,reason=str(e)[:300]));print("CLOCK_BLOCKED",n,period,str(e)[:200],flush=True);continue
        for mag in (63,1048576):
            cases=[]
            for i in range(6):
                a=[rng.randint(-mag,mag) for _ in range(n*n)]
                b0=[[rng.randint(-mag,mag) for _ in range(period or n)] for _ in range(n)]
                b=[b0[k][j%(period or n)] for k in range(n) for j in range(n)]
                output=[sum(a[r*n+k]*b[k*n+c] for k in range(n)) for r in range(n) for c in range(n)]
                digest=1469598103934665603
                for v in output:digest=((digest^(v&MASK))*1099511628211)&MASK
                data=struct.pack("<"+"q"*(2*n*n),*(a+b));expected=struct.pack("<Q",digest)
                q=subprocess.run([folder/"ordinary"],input=data,capture_output=True,timeout=5)
                assert (q.returncode,q.stdout,q.stderr)==(0,expected,b"");checks+=1
                cases.append((data,expected))
            vals={r:[] for r in ("stc","cpp","manti")}
            for rep in range(41):
                data,want=cases[rep%6];routes=list(vals);order.shuffle(routes)
                for route in routes:
                    cmd=[folder/"clock"] if route=="stc" else [ref,str(n),str(period),route]
                    q=subprocess.run(cmd,input=data,capture_output=True,timeout=5)
                    assert q.returncode==0 and not q.stderr and len(q.stdout)==16 and q.stdout[:8]==want,(n,period,route,q)
                    ns=struct.unpack_from("<Q",q.stdout,8)[0];assert ns>0
                    checks+=1;vals[route].append(ns);rows.append((n,period,mag,rep,route,ns))
            med={r:statistics.median(v) for r,v in vals.items()}
            profiles.append(dict(n=n,period=period,mag=mag,med_ns=med,ratio=min(med["cpp"],med["manti"])/med["stc"]))
        print("CLOCK_PROFILE",n,period,flush=True)
    with (p.OUT/"raw.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("n","period","mag","rep","route","body_ns"));w.writerows(rows)
    report=dict(checks=checks,samples=len(rows),profiles=profiles,skips=skips,scope="All output entries consumed by rolling checksum; timed body excludes input. MANTI includes B prepare and A validation. Not full-output acceptance.")
    (p.OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
