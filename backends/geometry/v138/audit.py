import csv,json,math,statistics,sys
from itertools import product
from collections import defaultdict
PROFILES=set(product((128,4096,65536),(0,1,2,3,4,5,6,7,8),(1,2,4,8,32)))
ROUTES=tuple(f"v{version}_{kind}_{stage}" for version,stage in ((132,"full"),(133,"direct"),(134,"shared"),(135,"blocked"),(136,"min"),(137,"bounds"),(138,"adaptive"),(138,"always"),(138,"never")) for kind in ("enum","byte"))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines)
    require(next(it,None)==["n","profile","triangles","route","rep","ns"],"header")
    profiles=set();raw=defaultdict(dict);marker=False
    for row in it:
        require(not marker,"after parity")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        require(bool(row),"empty row")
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
        ratios={f"{kind}_ratio":min(v[f"v132_{kind}_full"],v[f"v133_{kind}_direct"],v[f"v134_{kind}_shared"],v[f"v135_{kind}_blocked"],v[f"v136_{kind}_min"],v[f"v137_{kind}_bounds"])/v[f"v138_{kind}_adaptive"] for kind in ("enum","byte")}
        for kind in ("enum","byte"):
            ratios[f"{kind}_vs_always"]=v[f"v138_{kind}_always"]/v[f"v138_{kind}_adaptive"]
            ratios[f"{kind}_vs_never"]=v[f"v138_{kind}_never"]/v[f"v138_{kind}_adaptive"]
            ratios[f"{kind}_vs_best_fixed"]=min(v[f"v138_{kind}_always"],v[f"v138_{kind}_never"])/v[f"v138_{kind}_adaptive"]
        result.append(dict(profile=p,median_ns=v,**ratios))
    return dict(samples=sum(map(len,raw.values())),profiles=len(result),results=result)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),indent=2,allow_nan=False))
