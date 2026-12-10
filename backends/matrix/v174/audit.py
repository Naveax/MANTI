import csv,sys,statistics,math,json
from collections import defaultdict
from itertools import product
def audit(lines):
    it=csv.reader(lines)
    if next(it,None)!=["n","profile","route","rep","ns","rows","cols","products","isa"]:raise ValueError("header")
    raw=defaultdict(dict);meta={};marker=False
    profiles=set(product((16,64,128,256),range(12)))
    for row in it:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if len(row)!=9:raise ValueError("width")
        n,p,r,i=map(int,row[:4]);v=float(row[4]);a,b,c,isa=map(int,row[5:])
        if (n,p) not in profiles or not 0<=r<25 or not 0<=i<9 or not math.isfinite(v) or v<=0 or i in raw[n,p,r]:raise ValueError("sample")
        if r==24:
            mode=p%6;nr=(n,1,n,4,n//2,4)[mode];nc=(n,n,1,4,n//2,n//2)[mode]
            if not (1<=a<=nr and 1<=b<=nc and c==a*n*b and 1<=isa<=11):raise ValueError("dedup")
            if meta.setdefault((n,p),(a,b,c,isa))!=(a,b,c,isa):raise ValueError("unstable accounting")
        elif (a,b,c,isa)!=(0,0,0,0):raise ValueError("control accounting")
        raw[n,p,r][i]=v
    if not marker or set(raw)!={(n,p,r) for n,p in profiles for r in range(25)} or any(len(v)!=9 for v in raw.values()):raise ValueError("coverage")
    out=[]
    for n,p in sorted(profiles):
        v=[statistics.median(raw[n,p,r].values()) for r in range(25)]
        out.append(dict(n=n,profile=p,median_ns=v,accounting=meta[n,p],prior=min(v[:21])/v[24],external=min(v[21:24])/v[24],strongest=min(v[:24])/v[24],winner=min(range(24),key=v.__getitem__)))
    return dict(samples=sum(map(len,raw.values())),profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
