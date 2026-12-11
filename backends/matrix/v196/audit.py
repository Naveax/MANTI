"""V196 strict fixed-route raw benchmark audit, no retrospective routing."""
import csv
import json
import math
import statistics
import sys

HEADER=[
    "n","profile","route","rep","ns",
    "prep196_ns","prep195_ns","prep194_ns","prep193_ns",
    "prep192_ns","prep191_ns","prep190_ns","first196_ns",
    "chosen","exact_unique","bytes_right","bytes_workspace","stage",
]
SIZES=(16,64,128,256)
PROFILES=12
ROUTES=18
REPEATS=9
BATCH=(1,4,16,64)

def median(values):
    return statistics.median(values)

def audit(stream):
    records=csv.reader(stream)
    if next(records,None)!=HEADER:
        raise ValueError("V196 header mismatch")
    samples={}
    fixture={}
    parity=False
    for row in records:
        if parity:
            raise ValueError("trailing rows after parity")
        if row==["ALL_PARITY_PASS"]:
            parity=True
            continue
        if len(row)!=len(HEADER):
            raise ValueError("V196 CSV width mismatch")
        try:
            n,p,r,rep,ns,p196,p195,p194,p193,p192,p191,p190,first,chosen,unique,rb,wb,stage=map(int,row)
        except (TypeError,ValueError) as exc:
            raise ValueError("V196 noninteger timing") from exc
        key=n,p,r,rep
        stage_expected=0 if p<4 else 1 if p<8 else 2
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or ns<=0 or
            min(p196,p195,p194,p193,p192,p191,p190,first)<=0 or
            chosen not in (0,1) or unique<0 or unique>n or
            (chosen==0 and unique!=4) or rb<0 or wb<0 or
            stage!=stage_expected or key in samples):
            raise ValueError("invalid, missing-domain or duplicate sample")
        meta=(p196,p195,p194,p193,p192,p191,p190,first,chosen,unique,rb,wb,stage)
        if fixture.setdefault((n,p),meta)!=meta:
            raise ValueError("inconsistent per-B preparation/metadata")
        samples[key]=ns
    need=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not parity or len(samples)!=need:
        raise ValueError(f"incomplete sample matrix {len(samples)}/{need}")
    profiles=[]
    for n in SIZES:
        for p in range(PROFILES):
            times=[
                median(samples[n,p,r,rep] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p196,p195,p194,p193,p192,p191,p190,first,chosen,unique,rb,wb,stage=fixture[n,p]
            control=min(times[3:])
            external=min(times[15:])
            details={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "selected":"periodic4_direct" if chosen==0 else "v195_fallback",
                "exact_unique_columns":unique,
                "retained_B_vector_payload_bytes":rb,
                "caller_workspace_vector_capacity_bytes":wb,
                "prep196_ns":p196,"prep195_ns":p195,"prep194_ns":p194,
                "prep193_ns":p193,"prep192_ns":p192,"prep191_ns":p191,
                "prep190_ns":p190,"measured_first196_ns":first,
                "measured_prep_plus_first196_ns":p196+first,
                "median_ns":times,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda t:times[3+t]),
            }
            for r,name in ((0,"direct_workspace"),(1,"owning"),
                           (2,"forced_scalar")):
                cur=times[r]
                details[name]={
                    "warm_strongest":control/cur,
                    "warm_external":external/cur,
                    "prep_plus_warm_estimate":control/(p196+cur),
                    "break_even_calls_estimate":(
                        max(1,math.ceil(p196/(control-cur)))
                        if control>cur else None),
                    "batch_vs_strongest_warm_control_estimate":{
                        str(q):q*control/(p196+q*cur) for q in BATCH
                    },
                    "batch_vs_v195_prepared_estimate":{
                        str(q):(p195+q*times[3])/(p196+q*cur)
                        for q in BATCH
                    },
                    "batch_vs_v194_prepared_estimate":{
                        str(q):(p194+q*times[4])/(p196+q*cur)
                        for q in BATCH
                    },
                }
            profiles.append(details)
    summary={}
    for name in ("train","validation","blind"):
        part=[x for x in profiles if x["stage"]==name]
        summary[name]={
            "profiles":len(part),
            "periodic4_selected":sum(
                x["selected"]=="periodic4_direct" for x in part),
            "v195_fallback_selected":sum(
                x["selected"]=="v195_fallback" for x in part),
            "median_retained_B_bytes":median(
                x["retained_B_vector_payload_bytes"] for x in part),
            "median_workspace_bytes":median(
                x["caller_workspace_vector_capacity_bytes"] for x in part),
        }
        for route in ("direct_workspace","owning","forced_scalar"):
            vals=[x[route] for x in part]
            summary[name][route]={
                "warm_median":median(x["warm_strongest"] for x in vals),
                "warm_wins":sum(x["warm_strongest"]>1 for x in vals),
                "warm_external_median":median(
                    x["warm_external"] for x in vals),
                "worst_warm":min(x["warm_strongest"] for x in vals),
                "prep_plus_warm_estimate_median":median(
                    x["prep_plus_warm_estimate"] for x in vals),
                "batch64_strongest_estimate_median":median(
                    x["batch_vs_strongest_warm_control_estimate"]["64"]
                    for x in vals),
                "batch64_v195_prepared_estimate_median":median(
                    x["batch_vs_v195_prepared_estimate"]["64"]
                    for x in vals),
            }
    return {"samples":len(samples),"profiles":profiles,"summary":summary}

if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:
        print(json.dumps(audit(f),allow_nan=False))
