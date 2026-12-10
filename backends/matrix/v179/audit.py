import csv,sys,statistics,math,json
from collections import defaultdict
from itertools import product
def audit(lines):
    it=csv.reader(lines)
    if next(it,None)!=["n","profile","route","rep","ns","rows","cols","products","isa","mode","checks","probes","exhausted","active","support_mode","support_reads","refinements","full_axes","hash_reads","group_mode","sample_duplicates","groups","active_groups","group_checks","group_probes","group_hash_reads","aggregate_max"]:raise ValueError("header")
    raw=defaultdict(dict);meta={};marker=False
    profiles=set(product((16,64,128,256),range(44)))
    for row in it:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if len(row)!=27:raise ValueError("width")
        n,p,r,i=map(int,row[:4]);v=float(row[4]);a,b,c,isa,mode,checks,probes,ex,active,sm,reads,ref,full,hash_reads,gm,sd,g,ag,gc,gp,gh,am=map(int,row[5:])
        if (n,p) not in profiles or not 0<=r<32 or not 0<=i<9 or not math.isfinite(v) or v<=0 or i in raw[n,p,r]:raise ValueError("sample")
        val=(a,b,c,isa,mode,checks,probes,ex,active,sm,reads,ref,full,hash_reads)
        extra=(gm,sd,g,ag,gc,gp,gh,am)
        if r<30 and any(extra):raise ValueError("legacy group")
        if r>=30:
            if not (0<=gm<=2 and 0<=sd<min(32,n) and 0<=g<=n and 0<=ag<=g and 0<=gc<=8*n*n and 0<=gp<=8*n+1024 and 0<=gh<=n*(n+22) and 0<=am<=n*2**20):raise ValueError("group budget")
            if gm==0 and any((g,ag,gc,gp,gh,am)):raise ValueError("group bypass")
            if gm==1 and (not g or ag or am):raise ValueError("group rejected")
            if r==31 and n**3<=32768 and (gm or sd):raise ValueError("small group bypass")
            if gm==2:
                if not (0<g<n and (r!=31 or g*2<=n) and (a,b)==(n,n) and active==ag and c==n*ag*n and isa in (0,1,3,11,12) and (isa==0)==(ag==0) and not any((mode,checks,probes,ex,sm,reads,ref,full,hash_reads))):raise ValueError("group output")
                if (am==0)!=(ag==0):raise ValueError("aggregate zero")
            if p>=36 and r==30 and (p-36)%4<=1:
                if gm!=2 or g!=1 or ag!=(1 if (p-36)%4==0 else 0):raise ValueError("group fixture")
        if r>=30 and gm==2:
            if meta.setdefault((n,p,r),val+extra)!=val+extra:raise ValueError("unstable group")
            raw[n,p,r][i]=v;continue
        if r<29 and (ref or full or hash_reads):raise ValueError("legacy refinement")
        if r>=29 and not (0<=ref<=8 and 0<=full<=2 and full<=ref and 0<=hash_reads<=2*n*(n+22)):raise ValueError("refinement budget")
        if r>=29 and sm!=1 and (ref or full or hash_reads):raise ValueError("unexpected refinement")
        if r<24:
            if val!=(0,)*14:raise ValueError("control accounting")
        else:
            if not (1<=a<=n and 1<=b<=n and 0<=isa<=12 and 0<=mode<=2 and 0<=checks<=16*n*n and 0<=probes<=16*n+2048 and 0<=ex<=2):raise ValueError("axis")
            if r<27:
                if active or sm or reads or c!=a*n*b or isa==0:raise ValueError("legacy")
                if r==24 and (mode or checks or probes or ex or isa==12):raise ValueError("v174")
                if r>=25 and mode in (0,1) and (a,b)!=(n,n):raise ValueError("identity")
            else:
                if not (0<=active<=n and 0<=sm<=4 and 0<=reads<=2*n*n and c==a*active*b):raise ValueError("support")
                if sm==0 and (r not in (28,29,30,31) or n**3>32768 or active!=n or reads or (a,b)!=(n,n)):raise ValueError("small")
                if sm==1 and (active!=n or not reads):raise ValueError("full support")
                if sm>=2 and ((a,b)!=(n,n) or mode or checks or probes or ex or not reads):raise ValueError("reduced axis")
                if sm==2 and (active or c or isa):raise ValueError("zero")
                if sm==3 and (active!=1 or isa):raise ValueError("singleton")
                if sm==4 and not 1<active<n:raise ValueError("partial")
                if sm>=2 and r in (28,29,30,31) and active*8>n*7:raise ValueError("admission")
                if r in (28,29,30,31) and n**3<=32768 and sm!=0:raise ValueError("small admission")
                if 20<=p<28 and r==27:
                    exact=(0,1,sum(k%4!=0 and k%3!=0 for k in range(n)),n-1)[(p-20)%4]
                    if active!=exact:raise ValueError("fixture support")
            if meta.setdefault((n,p,r),val+extra)!=val+extra:raise ValueError("unstable accounting")
        raw[n,p,r][i]=v
    if not marker or set(raw)!={(n,p,r) for n,p in profiles for r in range(32)} or any(len(v)!=9 for v in raw.values()):raise ValueError("coverage")
    out=[]
    for n,p in sorted(profiles):
        v=[statistics.median(raw[n,p,r].values()) for r in range(32)]
        out.append(dict(n=n,profile=p,median_ns=v,accounting=meta[n,p,31],v178=v[29]/v[31],matched=v[30]/v[31],external=min(v[21:24])/v[31],strongest=min(v[:31])/v[31],winner=min(range(31),key=v.__getitem__)))
    return dict(samples=sum(map(len,raw.values())),profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
