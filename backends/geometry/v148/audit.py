import csv,json,math,statistics,sys
from itertools import product
from collections import defaultdict
PROFILES=set(product((8,128,4096,65536),(0,1,2,3,4,5,6,7,8,9),(1,8,32)))
ROUTES=("byte_scalar_resident","byte_adaptive_resident","plane_resident","v136_byte_full","v137_byte_full","v139_plane_full","v139_decode_full","v141_resident","v141_plane_full","v141_fused_full","v141_fused_scalar","v141_prepared","v142_full","v142_prepared","v145_off_full","v145_cached_full","v145_off_prepared","v145_cached_prepared","v146_direct_full","v146_block_full","v146_direct_prepared","v146_block_prepared","v147_early_full","v147_direct_full","v147_early_prepared","v147_direct_prepared","v148_accum_full","v148_direct_full","v148_accum_prepared","v148_direct_prepared")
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
        result.append(dict(profile=p,median_ns=v,
            full_ratio=min(v[r] for r in ("v136_byte_full","v137_byte_full","v139_plane_full","v141_plane_full","v141_fused_full","v142_full","v145_off_full","v145_cached_full","v146_direct_full","v146_block_full","v147_early_full","v147_direct_full"))/v["v148_accum_full"],
            prepared_ratio=min(v[r] for r in ("v141_prepared","v142_prepared","v145_off_prepared","v145_cached_prepared","v146_direct_prepared","v146_block_prepared","v147_early_prepared","v147_direct_prepared"))/v["v148_accum_prepared"],
            matched_full=v["v148_direct_full"]/v["v148_accum_full"],
            matched_prepared=v["v148_direct_prepared"]/v["v148_accum_prepared"]))
    return dict(samples=sum(map(len,raw.values())),profiles=len(result),results=result)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),indent=2,allow_nan=False))
