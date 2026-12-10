import csv,math,statistics,json,sys
from collections import defaultdict
from itertools import product
PROFILES=set(product((16,64,128,256),range(15)))
ROUTES=set(range(11))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines);require(next(it,None)==["n","profile","route","rep","ns","products","structured","sum_terms","residual_a","residual_b","hybrid"],"header")
    raw=defaultdict(dict);counts=defaultdict(dict);profiles=set();marker=False
    for row in it:
        require(row and not marker,"record after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="PROFILE":
            require(len(row)==3,"profile width");p=tuple(map(int,row[1:]))
            require(p in PROFILES and p not in profiles,"profile");profiles.add(p);continue
        require(len(row)==11,"record width")
        p=tuple(map(int,row[:2]));r,i=map(int,row[2:4]);v=float(row[4]);c=int(row[5]);selected=int(row[6]);sums=int(row[7]);ra,rb,hybrid=map(int,row[8:])
        require(p in profiles and r in ROUTES and 0<=i<9 and i not in raw[p,r] and math.isfinite(v) and v>0,"timing")
        n,profile=p
        require(0<=c<=2*n**3 and (r not in (0,1,2,6) or c==n**3),"products")
        if profile==0 and r in (3,4,5,7,8,9,10):require(c==0,"unchanged products")
        require(selected in (0,1) and 0<=sums<=2*n*n and (r in (8,9,10) or (selected==0 and sums==0)),"structured accounting")
        if r in (8,9,10) and profile in (0,5,7,8,9):require(selected==1 and c<=2*n*n,"structured route")
        if selected==0:require(sums==0,"fallback sums")
        require(hybrid in (0,1) and 0<=ra<=n*n and 0<=rb<=n*n,"residual accounting")
        require((r==10 and hybrid==1 and selected==1) or (hybrid==0 and ra==rb==0),"residual route")
        if r==10 and profile in (0,11,12):require(hybrid==1,"hybrid expected")
        if hybrid:require(c>=n*(ra+rb) and c<=n**3//2,"hybrid cost")
        raw[p,r][i]=v;counts[p,r][i]=c
    require(marker and profiles==PROFILES,"incomplete profiles")
    require(set(raw)=={(p,r) for p in PROFILES for r in ROUTES} and all(set(x)==set(range(9)) for x in raw.values()),"missing timings")
    out=[]
    for p in sorted(PROFILES):
        v=[statistics.median(raw[p,r].values()) for r in sorted(ROUTES)]
        out.append(dict(profile=p,median_ns=v,products=[statistics.median(counts[p,r].values()) for r in sorted(ROUTES)],hybrid_best=min(v[:9])/v[10],matched=v[9]/v[10],v162_ratio=v[8]/v[10]))
    return dict(samples=sum(map(len,raw.values())),results=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),allow_nan=False))
