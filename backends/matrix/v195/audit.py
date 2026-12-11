"""Strict exact-source V195 profile audit, no retrospective route picking."""
import csv
import json
import math
import statistics
import sys

HEADER=[
    "n","profile","route","rep","ns","prep195_ns","prep194_ns",
    "prep193_ns","prep192_ns","prep191_ns","prep190_ns","first195_ns",
    "chosen","exact_unique","bytes_right","bytes_workspace","stage"
]
SIZES=(16,64,128,256)
PROFILES=12
ROUTES=17
REPEATS=9
BATCH=(1,4,16,64)
def med(values):
    return statistics.median(values)

def audit(stream):
    reader=csv.reader(stream)
    if next(reader,None)!=HEADER:
        raise ValueError("V195 CSV header mismatch")
    rows={}
    fixture={}
    marker=False
    for line in reader:
        if marker:
            raise ValueError("rows after final parity")
        if line==["ALL_PARITY_PASS"]:
            marker=True
            continue
        if len(line)!=len(HEADER):
            raise ValueError("invalid V195 row width")
        try:
            n,p,r,rep,ns,p195,p194,p193,p192,p191,p190,first,chosen,unique,rb,wb,stage=map(int,line)
        except (TypeError,ValueError) as exc:
            raise ValueError("noninteger CSV timing") from exc
        key=(n,p,r,rep)
        stage_expected=0 if p<4 else 1 if p<8 else 2
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or
            ns<=0 or min(p195,p194,p193,p192,p191,p190,first)<=0 or
            chosen not in (0,1) or unique<0 or unique>n or
            (chosen==0 and unique==0) or
            (chosen==1 and unique!=0) or
            rb<0 or wb<0 or stage!=stage_expected or key in rows):
            raise ValueError("invalid/duplicate/out-of-domain record")
        metadata=(p195,p194,p193,p192,p191,p190,first,chosen,unique,rb,wb,stage)
        if fixture.setdefault((n,p),metadata)!=metadata:
            raise ValueError("inconsistent exact-B fixture metadata")
        rows[key]=ns
    count=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not marker or len(rows)!=count:
        raise ValueError(f"incomplete: {len(rows)}/{count}")
    profiles=[]
    for n in SIZES:
        for p in range(PROFILES):
            medians=[
                med(rows[n,p,r,rep] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p195,p194,p193,p192,p191,p190,first,chosen,unique,rb,wb,stage=fixture[n,p]
            strongest=min(medians[3:])
            external=min(medians[14:])
            record={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "selected":"compact_exact" if chosen==0 else "v194_exact",
                "exact_unique_columns":unique,
                "retained_right_payload_bytes":rb,
                "workspace_capacity_bytes":wb,
                "prep195_ns":p195,"prep194_ns":p194,"prep193_ns":p193,
                "prep192_ns":p192,"prep191_ns":p191,"prep190_ns":p190,
                "measured_first195_ns":first,
                "observed_prep_plus_first195_ns":p195+first,
                "median_ns":medians,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda v:medians[3+v]),
            }
            for r,label in ((0,"exact_workspace"),(1,"owning"),(2,"no_avx2")):
                duration=medians[r]
                record[label]={
                    "warm_strongest":strongest/duration,
                    "warm_external":external/duration,
                    "prep_plus_warm_estimate":strongest/(p195+duration),
                    "batch_vs_strongest_warm_control_estimate":{
                        str(q):q*strongest/(p195+q*duration) for q in BATCH
                    },
                    "batch_vs_v194_prepared_estimate":{
                        str(q):(p194+q*medians[3])/(p195+q*duration)
                        for q in BATCH
                    },
                    "batch_vs_v193_prepared_estimate":{
                        str(q):(p193+q*medians[4])/(p195+q*duration)
                        for q in BATCH
                    },
                    "batch_vs_v192_prepared_estimate":{
                        str(q):(p192+q*medians[5])/(p195+q*duration)
                        for q in BATCH
                    },
                    "batch_vs_v191_prepared_estimate":{
                        str(q):(p191+q*medians[6])/(p195+q*duration)
                        for q in BATCH
                    },
                    "break_even_calls_vs_strongest_estimate":(
                        max(1,math.ceil(p195/(strongest-duration)))
                        if strongest>duration else None
                    ),
                }
            profiles.append(record)
    summary={}
    for name in ("train","validation","blind"):
        group=[x for x in profiles if x["stage"]==name]
        summary[name]={
            "profiles":len(group),
            "compact_selected":sum(x["selected"]=="compact_exact" for x in group),
            "fallback_selected":sum(x["selected"]=="v194_exact" for x in group),
            "retained_right_bytes_median":med(
                x["retained_right_payload_bytes"] for x in group),
            "workspace_bytes_median":med(
                x["workspace_capacity_bytes"] for x in group),
        }
        for route in ("exact_workspace","owning","no_avx2"):
            vals=[x[route] for x in group]
            summary[name][route]={
                "warm_median":med(x["warm_strongest"] for x in vals),
                "wins":sum(x["warm_strongest"]>1 for x in vals),
                "warm_external_median":med(x["warm_external"] for x in vals),
                "worst_warm":min(x["warm_strongest"] for x in vals),
                "prep_plus_warm_estimate_median":med(
                    x["prep_plus_warm_estimate"] for x in vals),
                "prep_plus_warm_estimate_wins":sum(
                    x["prep_plus_warm_estimate"]>1 for x in vals),
                "batch64_vs_strongest_warm_median":med(
                    x["batch_vs_strongest_warm_control_estimate"]["64"]
                    for x in vals),
                "batch64_vs_v194_prepared_median":med(
                    x["batch_vs_v194_prepared_estimate"]["64"]
                    for x in vals),
                "batch64_vs_v192_prepared_median":med(
                    x["batch_vs_v192_prepared_estimate"]["64"]
                    for x in vals),
            }
    return {"samples":len(rows),"profiles":profiles,"summary":summary}

if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:
        print(json.dumps(audit(f),allow_nan=False))
