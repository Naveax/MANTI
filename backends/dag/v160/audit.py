import csv,math,statistics,json,sys
from collections import defaultdict
from itertools import product
PROFILES=set(product((128,4096),range(3),range(6)))
ROUTES=set(range(12))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines);require(next(it,None)==["n","kind","profile","route","rep","us","native","gmp","reduced"],"header")
    raw=defaultdict(dict);ops={};marker=False
    for row in it:
        require(row and not marker,"record after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="OPS":
            require(len(row)==14,"ops width");k,*v=map(int,row[1:])
            require(k in range(3) and k not in ops and all(x>=0 for x in v),"ops")
            require(v[2]<=v[4]<=v[0] and v[3]<=v[5]<=v[1],"slot bounds")
            require(v[8]<=v[10] and v[9]<=v[11],"native slot bounds");ops[k]=v;continue
        require(len(row)==9,"record width")
        p=tuple(map(int,row[:3]));r,i=map(int,row[3:5]);v=float(row[5]);native,gmp,reduced=map(int,row[6:])
        require(p in PROFILES and p[1] in ops and r in ROUTES and 0<=i<9 and i not in raw[p,r] and math.isfinite(v) and v>0,"invalid timing")
        require(native>=0 and gmp>=0 and (native+gmp==p[0] if r>=10 else native+gmp==0),"row accounting")
        require(0<=reduced<=native and (r==11 or reduced==0),"reduction accounting");raw[p,r][i]=v
    require(marker and set(ops)==set(range(3)),"incomplete")
    require(set(raw)=={(p,r) for p in PROFILES for r in ROUTES} and all(set(x)==set(range(9)) for x in raw.values()),"missing timings")
    rows=[]
    for p in sorted(PROFILES):
        v=[statistics.median(raw[p,r].values()) for r in sorted(ROUTES)]
        rows.append(dict(profile=p,median_us=v,best_ratio=min(v[:10])/v[11],matched_ratio=v[10]/v[11],v159_ratio=v[9]/v[11]))
    return dict(samples=sum(map(len,raw.values())),ops=ops,results=rows)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),allow_nan=False))
