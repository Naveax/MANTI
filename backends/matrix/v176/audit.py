import csv,sys,statistics,math,json
from collections import defaultdict
from itertools import product
def audit(lines):
    it=csv.reader(lines)
    if next(it,None)!=["n","profile","route","rep","ns","rows","cols","products","isa","mode","checks","probes","exhausted"]:raise ValueError("header")
    raw=defaultdict(dict);meta={};marker=False
    profiles=set(product((16,64,128,256),range(20)))
    for row in it:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if len(row)!=13:raise ValueError("width")
        n,p,r,i=map(int,row[:4]);v=float(row[4]);a,b,c,isa,mode,checks,probes,ex=map(int,row[5:])
        if (n,p) not in profiles or not 0<=r<27 or not 0<=i<9 or not math.isfinite(v) or v<=0 or i in raw[n,p,r]:raise ValueError("sample")
        if r>=24:
            if not (1<=a<=n and 1<=b<=n and c==a*n*b and 1<=isa<=12):raise ValueError("dedup")
            if r==24 and (mode or checks or probes or ex or isa==12):raise ValueError("v174")
            if r>=25:
                if not (0<=mode<=2 and 0<=checks<=16*n*n and 0<=probes<=16*n+2048 and 0<=ex<=2):raise ValueError("budget")
                if mode in (0,1) and (a,b)!=(n,n):raise ValueError("identity")
                if mode==0 and (r!=26 or n**3>32768 or checks or probes or ex):raise ValueError("bypass")
                if mode==2 and c>=n**3:raise ValueError("reduction")
                if r==26 and mode==2 and c*8>n**3*7:raise ValueError("admission")
                if r==26 and n**3<=32768 and mode!=0:raise ValueError("small admission")
            val=(a,b,c,isa,mode,checks,probes,ex)
            if meta.setdefault((n,p,r),val)!=val:raise ValueError("unstable accounting")
        elif (a,b,c,isa,mode,checks,probes,ex)!=(0,)*8:raise ValueError("control accounting")
        raw[n,p,r][i]=v
    if not marker or set(raw)!={(n,p,r) for n,p in profiles for r in range(27)} or any(len(v)!=9 for v in raw.values()):raise ValueError("coverage")
    out=[]
    for n,p in sorted(profiles):
        v=[statistics.median(raw[n,p,r].values()) for r in range(27)]
        out.append(dict(n=n,profile=p,median_ns=v,accounting=meta[n,p,26],v174=v[24]/v[26],matched=v[25]/v[26],external=min(v[21:24])/v[26],strongest=min(v[:26])/v[26],winner=min(range(26),key=v.__getitem__)))
    return dict(samples=sum(map(len,raw.values())),profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
