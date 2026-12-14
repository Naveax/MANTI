"""Strict held-out V240 tiny-exact raw evidence; no estimates."""
import csv,itertools,json,statistics,sys
SHAPES=((8,9,16),(9,12,24),(12,16,16),(15,17,32),(16,24,24),(17,8,16),(19,31,24),(23,15,32),(24,24,24),(29,32,16),(31,23,32),(32,32,32))
FIXTURES=tuple(itertools.product(range(len(SHAPES)),(4,8),(0,1),(63,1048576)))
CALLS=(0,1,4,16,64)
HEADER="fixture,period,dense,mag,route,calls,rep,ns,prep_ns,isa,bytes_right,bytes_workspace,checksum,avx2,avx512".split(",")
def repeats(c):return range(9 if c==0 else 3)
def audit(f):
    rd=csv.reader(f)
    if next(rd,None)!=HEADER:raise ValueError("header")
    expected={(*fixture,r,c,i) for fixture in FIXTURES for r in (0,1,2) for c in CALLS for i in repeats(c)}
    rows={}; checks={};marker=False;caps=None
    for row in rd:
        if marker:raise ValueError("trailing")
        if row==["ALL_TINY_PARITY_PASS"]:marker=True;continue
        if len(row)!=len(HEADER):raise ValueError("width")
        values=tuple(map(int,row));key=values[:7]
        t,prep,isa,right,work,ck,avx2,avx512=values[7:]
        if key not in expected or key in rows or t<=0 or not 0<=prep<=t or min(isa,right,work)<0 or not 0<=ck<2**64 or avx2 not in (0,1) or avx512 not in (0,1) or avx512>avx2 or (key[-2]==0 and prep):raise ValueError("domain")
        if caps is None:caps=(avx2,avx512)
        if caps!=(avx2,avx512):raise ValueError("mixed ISA capability")
        fixture,period,dense,mag,route,calls,rep=key
        if avx2 and isa!=(97 if avx512 and route!=1 and period==8 and dense else 66 if period==4 else 67):raise ValueError("ISA receipt")
        if not avx2 and isa==97:raise ValueError("unsupported ISA")
        ckey=(fixture,period,dense,mag,calls,rep)
        if checks.setdefault(ckey,ck)!=ck:raise ValueError("checksum")
        rows[key]=(t,prep,isa,right,work)
    if not marker or set(rows)!=expected:raise ValueError("incomplete")
    profiles=[]
    for fix in FIXTURES:
        for c in CALLS:
            med=lambda r,i:statistics.median(rows[(*fix,r,c,j)][i] for j in repeats(c))
            times=[med(r,0) for r in (0,1,2)]
            profiles.append(dict(fixture=fix[0],shape=SHAPES[fix[0]],period=fix[1],dense=fix[2],mag=fix[3],calls=c,median_ns=times,speedup=min(times[1:])/times[0],speedup_vs_v239=times[2]/times[0],prep_ns=[med(r,1) for r in (0,1,2)],payload_bytes=[med(r,3) for r in (0,1,2)],workspace_bytes=[med(r,4) for r in (0,1,2)],observed_isa=[sorted({rows[(*fix,r,c,j)][2] for j in repeats(c)}) for r in (0,1,2)]))
    summary={}
    for c in CALLS:
        for name,selected in (("all",lambda p:True),("target",lambda p:p["period"]==8 and p["dense"]==1),("fallback",lambda p:p["period"]!=8 or p["dense"]==0)):
            gains=[p["speedup"] for p in profiles if p["calls"]==c and selected(p)]
            summary[f"{c}_{name}"]=dict(profiles=len(gains),wins=sum(g>1 for g in gains),median=statistics.median(gains),worst=min(gains),best=max(gains))
    return dict(schema="manti.tiny-audit.v1",route_versions=[240,238,239],samples=len(rows),preflight_expected=len(FIXTURES)*3*64,avx2=bool(caps[0]),avx512=bool(caps[1]),profiles=profiles,summary=summary)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
