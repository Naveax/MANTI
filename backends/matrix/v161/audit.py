import csv,math,statistics,json,sys
from collections import defaultdict
from itertools import product
PROFILES=set(product((16,64,128,256),range(7)))
ROUTES=set(range(6))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines);require(next(it,None)==["n","profile","route","rep","ns","products"],"header")
    raw=defaultdict(dict);counts=defaultdict(dict);profiles=set();marker=False
    for row in it:
        require(row and not marker,"record after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="PROFILE":
            require(len(row)==3,"profile width");p=tuple(map(int,row[1:]))
            require(p in PROFILES and p not in profiles,"profile");profiles.add(p);continue
        require(len(row)==6,"record width")
        p=tuple(map(int,row[:2]));r,i=map(int,row[2:4]);v=float(row[4]);c=int(row[5])
        require(p in profiles and r in ROUTES and 0<=i<9 and i not in raw[p,r] and math.isfinite(v) and v>0,"timing")
        n,profile=p
        require(0<=c<=2*n**3 and (r>2 or c==n**3),"products")
        if profile==0 and r>=3:require(c==0,"unchanged products")
        raw[p,r][i]=v;counts[p,r][i]=c
    require(marker and profiles==PROFILES,"incomplete profiles")
    require(set(raw)=={(p,r) for p in PROFILES for r in ROUTES} and all(set(x)==set(range(9)) for x in raw.values()),"missing timings")
    out=[]
    for p in sorted(PROFILES):
        v=[statistics.median(raw[p,r].values()) for r in sorted(ROUTES)]
        out.append(dict(profile=p,median_ns=v,products=[statistics.median(counts[p,r].values()) for r in sorted(ROUTES)],delta_best=min(v[:4])/v[4],adaptive_best=min(v[:4])/v[5]))
    return dict(samples=sum(map(len,raw.values())),results=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),allow_nan=False))
