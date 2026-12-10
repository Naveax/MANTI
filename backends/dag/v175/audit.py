import csv,math,statistics,json,sys
from collections import defaultdict
from itertools import product
PROFILES=set(product((128,4096),range(3),range(6)))
ROUTES=set(range(14))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines);require(next(it,None)==["n","kind","profile","route","rep","us","native","gmp","reduced","wide_reduced","gmp_word_reduced"],"header")
    raw=defaultdict(dict);ops=set();marker=False;account={}
    for row in it:
        require(row and not marker,"record after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="OPS":
            require(len(row)==14,"ops width");k,*v=map(int,row[1:]);require(k in range(3) and k not in ops and all(x>=0 for x in v),"ops");ops.add(k);continue
        require(len(row)==11,"record width")
        p=tuple(map(int,row[:3]));r,i=map(int,row[3:5]);v=float(row[5]);native,gmp,reduced,wide,word=map(int,row[6:])
        require(p in PROFILES and p[1] in ops and r in ROUTES and 0<=i<9 and i not in raw[p,r] and math.isfinite(v) and v>0,"timing")
        require(native>=0 and gmp>=0 and native+gmp==(p[0] if r in (10,11,12) else 0),"row accounting")
        require(0<=reduced<=native and (r in (11,12) or reduced==0),"word")
        require(0<=wide<=native-reduced and 0<=word<=gmp and (r==12 or wide==word==0),"wide accounting")
        require(account.setdefault((p,r),(native,gmp,reduced,wide,word))==(native,gmp,reduced,wide,word),"unstable accounting")
        raw[p,r][i]=v
    require(marker and ops==set(range(3)),"incomplete")
    require(set(raw)=={(p,r) for p in PROFILES for r in ROUTES} and all(set(x)==set(range(9)) for x in raw.values()),"coverage")
    out=[]
    for p in sorted(PROFILES):
        v=[statistics.median(raw[p,r].values()) for r in sorted(ROUTES)]
        out.append(dict(profile=p,median_us=v,prior=min(v[:12])/v[12],v160=v[11]/v[12],direct_gmp=v[13]/v[12],strongest=min(*v[:12],v[13])/v[12],accounting=account[p,12]))
    return dict(samples=sum(map(len,raw.values())),results=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
