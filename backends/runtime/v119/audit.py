"""V119 fail-closed audit: independently reconstruct frozen decisions."""
import csv, math, json, sys
from itertools import product
from collections import defaultdict
ROUTES=("control_row_incremental","v99_full","v105_full","v110_full","v111_delta","v115_indexed","v115_adaptive","v116_patched","v116_adaptive","v111_adaptive")
BASE="v111_adaptive"
PROFILES=tuple(product((512,2048),(4,64,128),(1,8,64)))
PHASES={"train":3,"validation":3,"blind":5}
def require(ok,msg):
    if not ok: raise ValueError(msg)
def median(a):
    return sorted(a)[(len(a)-1)//2]
def audit(lines):
    raw=defaultdict(dict); decisions={}; parity=False
    for row in csv.reader(lines):
        require(not parity,"record after parity")
        if row==["ALL_PARITY_PASS"]: parity=True;continue
        require(len(row)==10,"record width")
        p=tuple(map(int,row[1:4]));require(p in PROFILES,"profile")
        if row[0]=="DECISION":
            require(p not in decisions,"duplicate decision")
            b,w,s,accepted,cal,horizon=row[4:]
            cal=float(cal)
            require(b==BASE and w in ROUTES and s in ROUTES and accepted in ("0","1") and math.isfinite(cal) and cal>=0 and horizon=="1000","decision")
            require(all(len(raw[p,phase,r])==PHASES[phase] for phase in ("train","validation") for r in ROUTES),"premature decision")
            decisions[p]=(b,w,s,accepted,cal)
        else:
            require(row[0]=="RAW","record type")
            phase,r,rep,cold,warm,total=row[4:]
            require(phase in PHASES and r in ROUTES and ((phase=="blind")== (p in decisions)),"phase/order")
            rep=int(rep);key=(p,phase,r)
            require(0<=rep<PHASES[phase] and rep not in raw[key],"trial")
            cold,warm,total=map(float,(cold,warm,total))
            require(all(math.isfinite(v) and v>0 for v in (cold,warm,total)) and math.isclose(cold+warm,total,rel_tol=1e-12,abs_tol=1e-6),"timing")
            raw[key][rep]=total
    require(parity and set(decisions)==set(PROFILES),"incomplete decisions")
    require(set(raw)=={(p,ph,r) for p in PROFILES for ph in PHASES for r in ROUTES},"incomplete routes")
    require(all(set(v)==set(range(PHASES[k[1]])) for k,v in raw.items()),"incomplete trials")
    result=[]
    for p in PROFILES:
        b,w,s,a,cal=decisions[p]
        vals=lambda phase,r:list(raw[p,phase,r].values())
        winner=min((b,)+tuple(r for r in ROUTES if r!=b),key=lambda r:median(vals("train",r)))
        accepted=winner!=b and median(vals("validation",winner))+cal/1000<=median(vals("validation",b))*.95 and max(vals("validation",winner))/max(vals("validation",b))<=1.05
        require(w==winner and a==str(int(accepted)) and s==(winner if accepted else b),"policy mismatch")
        blind={r:median(vals("blind",r)) for r in ROUTES}
        result.append(dict(profile=p,selected=s,accepted=accepted,blind_speedup=blind[b]/blind[s],amortized_speedup=blind[b]/(blind[s]+cal/1000),retrospective_regret=blind[s]/min(blind.values())))
    return dict(profiles=len(result),samples=sum(map(len,raw.values())),results=result)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f: print(json.dumps(audit(f),indent=2,allow_nan=False))
