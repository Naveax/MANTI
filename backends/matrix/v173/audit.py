import csv,sys,statistics,math,json
from collections import defaultdict
from itertools import product
def audit(lines):
    it=csv.reader(lines)
    if next(it,None)!=["n","profile","route","rep","ns","isa"]:raise ValueError("header")
    raw=defaultdict(dict); marker=False
    profiles=set(product((16,64,128,256),range(8)))
    for row in it:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if len(row)!=6:raise ValueError("width")
        n,p,r,i=map(int,row[:4]);v=float(row[4]);isa=int(row[5])
        if (n,p) not in profiles or not 0<=r<22 or not 0<=i<9 or not math.isfinite(v) or v<=0 or i in raw[n,p,r]:raise ValueError("sample")
        if not 0<=isa<=12 or (isa==12 and r!=20):raise ValueError("ISA")
        if r==20 and isa==12:
            mag=(63,1023,2047,4095,8191,16383,32767,2**20)[p]
            if mag>32767 or (n//2)*2*mag*mag>2**31-1:raise ValueError("four-row bound")
        raw[n,p,r][i]=v
    if not marker or set(raw)!={(n,p,r) for n,p in profiles for r in range(22)} or any(len(v)!=9 for v in raw.values()):raise ValueError("coverage")
    out=[]
    for n,p in sorted(profiles):
        v=[statistics.median(raw[n,p,r].values()) for r in range(22)]
        out.append(dict(n=n,profile=p,median_ns=v,prior_best=min(v[:19])/v[20],matched=v[19]/v[20],openblas=v[21]/v[20],strongest=min(*v[:19],v[19],v[21])/v[20]))
    return dict(samples=sum(map(len,raw.values())),profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
