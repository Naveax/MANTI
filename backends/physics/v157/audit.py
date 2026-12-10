import csv,math,statistics,json,sys
from collections import defaultdict
from itertools import product
PROFILES=set(product((512,4096),(4,16,64,256),(1,8,64),(0,1,2,3,4)))
ROUTES=("v99","v105","v111_delta","v111_adaptive","v115_indexed","v115_adaptive","v116_patched","v116_adaptive","v116_rebuild_index","v154_coherent","v154_rigid","v154_matched","v155_frame","v155_fixed","v157_sparse","v157_matched")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines);require(next(it,None)==["n","spacing","dirty","motion","route","rep","ns"],"header")
    raw=defaultdict(dict);init={};marker=False
    for row in it:
        require(row and not marker,"unexpected record")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="INIT":
            require(len(row)==6,"initial width");p=tuple(map(int,row[1:5]));v=float(row[5])
            require(p in PROFILES and p not in init and math.isfinite(v) and v>0,"initial");init[p]=v;continue
        require(len(row)==7,"record width")
        p=tuple(map(int,row[:4]));r=row[4];i=int(row[5]);v=float(row[6])
        require(p in init and r in ROUTES and 0<=i<9 and i not in raw[p,r] and math.isfinite(v) and v>0,"invalid timing")
        raw[p,r][i]=v
    require(marker and set(init)==PROFILES,"incomplete profile set")
    require(set(raw)=={(p,r) for p in PROFILES for r in ROUTES} and all(set(x)==set(range(9)) for x in raw.values()),"incomplete timings")
    out=[]
    for p in sorted(PROFILES):
        v={r:statistics.median(raw[p,r].values()) for r in ROUTES}
        base=min(v[r] for r in ROUTES[:14])
        out.append(dict(profile=p,median_ns=v,best_ratio=base/v["v157_sparse"],matched_ratio=v["v157_matched"]/v["v157_sparse"],v155_ratio=v["v155_frame"]/v["v157_sparse"],rigid_break_ratio=raw[p,"v155_frame"][4]/raw[p,"v157_sparse"][4] if p[3]==2 else None,rigid_break_best_ratio=min(raw[p,r][4] for r in ROUTES[:14])/raw[p,"v157_sparse"][4] if p[3]==2 else None))
    return dict(samples=sum(map(len,raw.values())),profiles=len(out),results=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),allow_nan=False))
