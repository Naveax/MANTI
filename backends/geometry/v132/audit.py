import csv,json,math,statistics,sys
from itertools import product
from collections import defaultdict
PROFILES=set(product((128,4096,65536),(0,1,2,3),(1,8)))
BASE=tuple(f"v{version}_{kind}_{stage}" for version in (126,127,128,129,130) for kind in ("enum","byte") for stage in ("full","resident"))
ROUTES=BASE+tuple(f"v132_{kind}_{stage}" for kind in ("enum","byte") for stage in ("full","resident"))+("v132_enum_scalar_pack_full","v132_byte_scalar_pack_full","v132_pack_scalar","v132_pack_adaptive")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines)
    require(next(it,None)==["n","profile","triangles","route","rep","ns"],"header")
    profiles={};raw=defaultdict(dict);marker=False
    for row in it:
        require(not marker,"after parity")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="PROFILE":
            require(len(row)==5,"profile width")
            p=tuple(map(int,row[1:4]));count=int(row[4])
            require(p in PROFILES and p not in profiles and count==len(ROUTES),"profile")
            profiles[p]=ROUTES
            continue
        require(len(row)==6,"record")
        p=tuple(map(int,row[:3]));r=row[3];rep=int(row[4]);ns=float(row[5])
        require(p in profiles and r in profiles[p] and 0<=rep<9 and rep not in raw[p,r],"unknown or duplicate")
        require(math.isfinite(ns) and ns>0,"timing")
        raw[p,r][rep]=ns
    require(marker and set(profiles)==PROFILES,"incomplete")
    require(len(set(map(len,profiles.values())))==1,"inconsistent ISA catalog")
    require(set(raw)=={(p,r) for p,rs in profiles.items() for r in rs},"missing route")
    require(all(set(v)==set(range(9)) for v in raw.values()),"missing trial")
    result=[]
    for p in sorted(profiles):
        v={r:statistics.median(raw[p,r].values()) for r in profiles[p]}
        ratios={f"{kind}_{stage}_ratio":min(v[f"v{version}_{kind}_{stage}"] for version in (126,127,128,129,130))/v[f"v132_{kind}_{stage}"] for kind in ("enum","byte") for stage in ("full","resident")}
        ratios["pack_ratio"]=v["v132_pack_scalar"]/v["v132_pack_adaptive"]
        for kind in ("enum","byte"):ratios[f"{kind}_matched_full_ratio"]=v[f"v132_{kind}_scalar_pack_full"]/v[f"v132_{kind}_full"]
        result.append(dict(profile=p,median_ns=v,**ratios))
    return dict(samples=sum(map(len,raw.values())),profiles=len(result),results=result)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),indent=2,allow_nan=False))
