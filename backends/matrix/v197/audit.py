"""V197 strict exact-source fixed 19-route benchmark audit."""
import csv
import json
import math
import statistics
import sys

HEADER=[
    "n","profile","route","rep","ns",
    "prep197_ns","prep196_ns","prep195_ns","prep194_ns",
    "prep193_ns","prep192_ns","prep191_ns","prep190_ns",
    "first197_ns","chosen","active","bytes_right","bytes_workspace","stage"
]
SIZES=(16,64,128,256)
PROFILES=12
ROUTES=19
REPEATS=9
BATCH=(1,4,16,64)

def median(values):
    return statistics.median(values)

def audit(stream):
    reader=csv.reader(stream)
    if next(reader,None)!=HEADER:
        raise ValueError("V197 CSV header mismatch")
    samples={}
    fixtures={}
    parity=False
    for record in reader:
        if parity:
            raise ValueError("data after final parity marker")
        if record==["ALL_PARITY_PASS"]:
            parity=True
            continue
        if len(record)!=len(HEADER):
            raise ValueError("invalid timing CSV width")
        try:
            n,p,r,rep,ns,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,active,rb,wb,stage=map(int,record)
        except (TypeError,ValueError) as exc:
            raise ValueError("invalid noninteger timing") from exc
        key=n,p,r,rep
        stage_expected=0 if p<4 else 1 if p<8 else 2
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or
            ns<=0 or min(p197,p196,p195,p194,p193,p192,p191,p190,first)<=0 or
            chosen not in (0,1,2,3) or not 0<=active<=n or
            (chosen==0 and active!=0) or
            (chosen==1 and active!=1) or
            (chosen==2 and (active<2 or 2*active>n)) or
            rb<0 or wb<0 or stage!=stage_expected or key in samples):
            raise ValueError("invalid, duplicate or out-of-domain sample")
        meta=(p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,active,rb,wb,stage)
        if fixtures.setdefault((n,p),meta)!=meta:
            raise ValueError("inconsistent per-B preparation/metadata")
        samples[key]=ns
    expected=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not parity or len(samples)!=expected:
        raise ValueError(f"incomplete records: {len(samples)}/{expected}")
    profiles=[]
    for n in SIZES:
        for p in range(PROFILES):
            times=[
                median(samples[n,p,r,rep] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,active,rb,wb,stage=fixtures[n,p]
            best=min(times[3:])
            external=min(times[16:])
            obj={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "selected":("zero_b","singleton_b","sparse_stream","previous196")[chosen],
                "original_nonzero_B_rows":active,
                "retained_B_payload_bytes":rb,
                "workspace_capacity_bytes":wb,
                "prep197_ns":p197,"prep196_ns":p196,"prep195_ns":p195,
                "prep194_ns":p194,"prep193_ns":p193,
                "prep192_ns":p192,"prep191_ns":p191,
                "prep190_ns":p190,
                "measured_first197_ns":first,
                "observed_prep_plus_first197_ns":p197+first,
                "median_ns":times,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda i:times[i+3]),
            }
            for r,name in ((0,"exact_workspace"),(1,"owning"),(2,"forced_scalar")):
                cur=times[r]
                obj[name]={
                    "warm_strongest":best/cur,
                    "warm_external":external/cur,
                    "prep_plus_warm_estimate":best/(p197+cur),
                    "break_even_calls_estimate":(
                        max(1,math.ceil(p197/(best-cur)))
                        if best>cur else None),
                    "batch_vs_strongest_warm_control_estimate":{
                        str(q):q*best/(p197+q*cur) for q in BATCH},
                    "batch_vs_v196_prepared_estimate":{
                        str(q):(p196+q*times[3])/(p197+q*cur)
                        for q in BATCH},
                    "batch_vs_v195_prepared_estimate":{
                        str(q):(p195+q*times[4])/(p197+q*cur)
                        for q in BATCH},
                }
            profiles.append(obj)
    summary={}
    for stage in ("train","validation","blind"):
        part=[x for x in profiles if x["stage"]==stage]
        summary[stage]={
            "profiles":len(part),
            "zero_selected":sum(x["selected"]=="zero_b" for x in part),
            "singleton_selected":sum(x["selected"]=="singleton_b" for x in part),
            "sparse_selected":sum(x["selected"]=="sparse_stream" for x in part),
            "legacy_selected":sum(x["selected"]=="previous196" for x in part),
            "median_retained_B_bytes":median(x["retained_B_payload_bytes"] for x in part),
            "median_workspace_bytes":median(x["workspace_capacity_bytes"] for x in part),
        }
        for name in ("exact_workspace","owning","forced_scalar"):
            vals=[x[name] for x in part]
            summary[stage][name]={
                "warm_median":median(x["warm_strongest"] for x in vals),
                "warm_wins":sum(x["warm_strongest"]>1 for x in vals),
                "warm_external_median":median(x["warm_external"] for x in vals),
                "worst_warm":min(x["warm_strongest"] for x in vals),
                "prep_plus_warm_estimate_median":median(
                    x["prep_plus_warm_estimate"] for x in vals),
                "batch64_strongest_estimate_median":median(
                    x["batch_vs_strongest_warm_control_estimate"]["64"]
                    for x in vals),
                "batch64_v196_prepared_estimate_median":median(
                    x["batch_vs_v196_prepared_estimate"]["64"]
                    for x in vals),
            }
    return {"samples":len(samples),"profiles":profiles,"summary":summary}

if __name__=="__main__":
    with open(sys.argv[1],newline="") as stream:
        print(json.dumps(audit(stream),allow_nan=False))
