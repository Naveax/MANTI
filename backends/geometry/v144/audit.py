import csv,json,math,statistics,sys
from itertools import product
from collections import defaultdict
PROFILES=set(product((128,4096,16384),(0,1,2,3,4,5,6,7),(1,8,32,128)))
ROUTES=("v136_byte_full","v137_byte_full","v141_full","v142_plain_full","v142_repeat_full","v142_plain_prepared","v142_repeat_prepared","v143_tree_full","v143_tree_prepared","v143_sorted_full","v143_sorted_prepared","v143_both_full","v143_both_prepared","v144_adaptive_full","v144_always_full","v144_off_full","v144_adaptive_prepared","v144_always_prepared","v144_off_prepared")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines)
    require(next(it,None)==["n","profile","triangles","route","rep","ns"],"header")
    profiles=set();raw=defaultdict(dict);marker=False
    for row in it:
        require(not marker and bool(row),"unexpected record")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="PROFILE":
            require(len(row)==5,"profile width")
            p=tuple(map(int,row[1:4]))
            require(p in PROFILES and p not in profiles and int(row[4])==len(ROUTES),"profile")
            profiles.add(p);continue
        require(len(row)==6,"record")
        p=tuple(map(int,row[:3]));r=row[3];rep=int(row[4]);ns=float(row[5])
        require(p in profiles and r in ROUTES and 0<=rep<9 and rep not in raw[p,r],"unknown or duplicate")
        require(math.isfinite(ns) and ns>0,"timing")
        raw[p,r][rep]=ns
    require(marker and profiles==PROFILES,"incomplete")
    require(set(raw)=={(p,r) for p in profiles for r in ROUTES},"missing route")
    require(all(set(v)==set(range(9)) for v in raw.values()),"missing trial")
    result=[]
    for p in sorted(profiles):
        v={r:statistics.median(raw[p,r].values()) for r in ROUTES}
        full=min(v[r] for r in ("v136_byte_full","v137_byte_full","v141_full","v142_plain_full","v142_repeat_full","v143_sorted_full","v143_tree_full","v143_both_full"))
        prepared=min(v[r] for r in ("v142_plain_prepared","v142_repeat_prepared","v143_sorted_prepared","v143_tree_prepared","v143_both_prepared"))
        result.append(dict(profile=p,median_ns=v,
            full_ratio=full/v["v144_adaptive_full"],
            prepared_ratio=prepared/v["v144_adaptive_prepared"],
            vs_sorted_full=v["v143_sorted_full"]/v["v144_adaptive_full"],
            vs_sorted_prepared=v["v143_sorted_prepared"]/v["v144_adaptive_prepared"],
            vs_off=v["v144_off_full"]/v["v144_adaptive_full"],
            vs_always=v["v144_always_full"]/v["v144_adaptive_full"]))
    return dict(samples=sum(map(len,raw.values())),profiles=len(result),results=result)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),indent=2,allow_nan=False))
