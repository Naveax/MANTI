"""Audit V121 admission, reconstruct selection and costs."""
import csv, json, math, sys
from collections import defaultdict
from itertools import product
ROUTES=("control_row_incremental","v99_full","v105_full","v110_full","v111_delta","v115_indexed","v115_adaptive","v116_patched","v116_adaptive","v111_adaptive")
BASE="v111_adaptive"
PROFILES=tuple(product((512,1024,2048,3072),(16,96),(4,16,64)))
FAMILIES=("staged","gated")
def admitted(p):return p[0]>=1024 and p[2]>=8
def require(ok,msg):
    if not ok: raise ValueError(msg)
def median(a):return sorted(a)[(len(a)-1)//2]
def audit(lines):
    raw=defaultdict(dict);decisions={};parity=False
    for row in csv.reader(lines):
        require(not parity,"record after parity")
        if row==["ALL_PARITY_PASS"]:parity=True;continue
        require(len(row) in (10,11),"width")
        p=tuple(map(int,row[1:4]));require(p in PROFILES,"profile")
        f=row[4]
        if row[0]=="DECISION":
            require(len(row)==10 and f in FAMILIES and (p,f) not in decisions,"decision")
            w,s,a,cost,count=row[5:];cost=float(cost)
            require(w in ROUTES and s in ROUTES and a in ("0","1") and math.isfinite(cost) and cost>=0,"decision fields")
            # All train records must precede decision; validation checked below.
            require(all(len(raw.get((p,f,"train",r),{}))==(0 if f=="gated" and not admitted(p) else 3) for r in ROUTES),"premature decision")
            decisions[p,f]=(w,s,a,cost,int(count))
        else:
            require(row[0]=="RAW" and len(row)==11,"raw")
            ph,r,rep,c,w,t=row[5:]
            require(r in ROUTES and ((f in FAMILIES and ph in ("train","validation") and (p,f) not in decisions) or (f==ph=="blind" and all((p,k) in decisions for k in FAMILIES))),"phase order")
            rep=int(rep);key=(p,f,ph,r)
            require(0<=rep<(5 if f=="blind" else 3) and rep not in raw[key],"trial")
            c,w,t=map(float,(c,w,t))
            require(all(math.isfinite(x) and x>0 for x in (c,w,t)) and math.isclose(c+w,t,rel_tol=1e-12,abs_tol=1e-6),"timing")
            raw[key][rep]=t
    require(parity and set(decisions)=={(p,f) for p in PROFILES for f in FAMILIES},"incomplete decisions")
    expected=set();result=[]
    for p in PROFILES:
        record={"profile":p}
        for f in FAMILIES:
            if f=="gated" and not admitted(p):
                w,s,a,cost,count=decisions[p,f]
                require(w==s==BASE and a=="0" and count==0,"bypass mismatch")
                record[f]={"selected":s,"accepted":False,"calibration_ns":cost,"trials":0}
                continue
            def vals(ph,r):
                key=(p,f,ph,r);expected.add(key)
                require(set(raw.get(key,{}))==set(range(3)),"missing samples")
                return list(raw[key].values())
            train={r:median(vals("train",r)) for r in ROUTES}
            winner=min((BASE,)+tuple(r for r in ROUTES if r!=BASE),key=train.get)
            validation=() if winner==BASE else (BASE,winner)
            v={r:vals("validation",r) for r in validation}
            w,s,a,cost,count=decisions[p,f]
            accepted=winner!=BASE and median(v[winner])+cost/1000<=median(v[BASE])*.95 and max(v[winner])/max(v[BASE])<=1.05
            require(w==winner and s==(winner if accepted else BASE) and a==str(int(accepted)) and count==30+3*len(validation),"selection mismatch")
            record[f]={"selected":s,"accepted":accepted,"calibration_ns":cost,"trials":count}
        blind={}
        for r in ROUTES:
            key=(p,"blind","blind",r);expected.add(key)
            require(set(raw.get(key,{}))==set(range(5)),"blind missing")
            blind[r]=median(list(raw[key].values()))
        for f in FAMILIES:
            d=record[f];t=blind[d["selected"]]
            d.update(blind_ns=t,blind_speedup=blind[BASE]/t,amortized_speedup=blind[BASE]/(t+d["calibration_ns"]/1000),regret=t/min(blind.values()))
        record["calibration_saved_ns"]=record["staged"]["calibration_ns"]-record["gated"]["calibration_ns"]
        record["gated_vs_staged_amortized"]= (record["staged"]["blind_ns"]+record["staged"]["calibration_ns"]/1000)/(record["gated"]["blind_ns"]+record["gated"]["calibration_ns"]/1000)
        result.append(record)
    require(set(raw)==expected,"unexpected samples")
    return {"profiles":len(result),"samples":sum(map(len,raw.values())),"results":result}
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),indent=2,allow_nan=False))
