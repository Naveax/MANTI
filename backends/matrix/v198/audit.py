"""V198 independent fixed-route, same-run timing audit. No hindsight dispatch."""
import csv
import json
import math
import statistics
import sys

HEADER=[
    "n","profile","route","rep","ns","prep198_ns","prep197_ns",
    "prep196_ns","prep195_ns","prep194_ns","prep193_ns",
    "prep192_ns","prep191_ns","prep190_ns","first198_ns",
    "chosen","active","bytes_right","bytes_workspace","stage",
]
SIZES=(16,64,128,256)
PROFILES=12
ROUTES=20
REPEATS=9
BATCH=(1,4,16,64)

def med(values):
    return statistics.median(values)

def audit(stream):
    reader=csv.reader(stream)
    if next(reader,None)!=HEADER:
        raise ValueError("V198 header mismatch")
    data={}
    meta={}
    marker=False
    for row in reader:
        if marker:
            raise ValueError("records after final parity")
        if row==["ALL_PARITY_PASS"]:
            marker=True
            continue
        if len(row)!=len(HEADER):
            raise ValueError("V198 timing CSV width")
        try:
            n,p,r,rep,ns,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,active,rb,wb,stage=map(int,row)
        except (TypeError,ValueError) as exc:
            raise ValueError("non-integer timing") from exc
        key=(n,p,r,rep)
        expected_stage=0 if p<4 else 1 if p<8 else 2
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or
            ns<=0 or min(p198,p197,p196,p195,p194,p193,p192,p191,p190,first)<=0 or
            chosen not in (0,1,2,3,4,5) or not 0<=active<=n or
            (chosen in (0,1,2) and active!=n) or
            (chosen==3 and not 1<=active<n) or
            rb<0 or wb<0 or stage!=expected_stage or key in data):
            raise ValueError("invalid, duplicate or out-of-domain V198 row")
        per_B=(p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,active,rb,wb,stage)
        if meta.setdefault((n,p),per_B)!=per_B:
            raise ValueError("inconsistent B fixture and prep")
        data[key]=ns
    target=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not marker or len(data)!=target:
        raise ValueError(f"missing records {len(data)}/{target}")
    profiles=[]
    for n in SIZES:
        for p in range(PROFILES):
            times=[
                med(data[n,p,r,rep] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,active,rb,wb,stage=meta[n,p]
            fastest=min(times[3:])
            external=min(times[17:])
            obj={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "chosen":("tiny32_direct","narrow191_direct","wide194_direct",
                          "reduced190_direct","previous197","periodic4_direct")[chosen],
                "active_B_rows":active,
                "B_payload_bytes":rb,
                "workspace_capacity_bytes":wb,
                "prep198_ns":p198,"prep197_ns":p197,"prep196_ns":p196,
                "prep195_ns":p195,"prep194_ns":p194,"prep193_ns":p193,
                "prep192_ns":p192,"prep191_ns":p191,"prep190_ns":p190,
                "measured_first198_ns":first,
                "observed_prep_plus_first198_ns":p198+first,
                "median_ns":times,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda j:times[j+3])
            }
            for r,label in ((0,"workspace"),(1,"owning"),(2,"simd_disabled")):
                cur=times[r]
                obj[label]={
                    "warm_strongest":fastest/cur,
                    "warm_external":external/cur,
                    "prep_plus_warm_estimate":fastest/(p198+cur),
                    "break_even_calls_estimate":(
                        max(1,math.ceil(p198/(fastest-cur)))
                        if fastest>cur else None),
                    "batch_vs_fastest_warm_control_estimate":{
                        str(q):q*fastest/(p198+q*cur) for q in BATCH},
                    "batch_vs_v197_prepared_estimate":{
                        str(q):(p197+q*times[3])/(p198+q*cur)
                        for q in BATCH},
                    "batch_vs_v194_prepared_estimate":{
                        str(q):(p194+q*times[6])/(p198+q*cur)
                        for q in BATCH},
                }
            profiles.append(obj)
    summary={}
    for stage in ("train","validation","blind"):
        part=[p for p in profiles if p["stage"]==stage]
        routes=("tiny32_direct","narrow191_direct","wide194_direct",
                "reduced190_direct","previous197","periodic4_direct")
        summary[stage]={
            "profiles":len(part),
            "chosen":{r:sum(x["chosen"]==r for x in part) for r in routes},
            "median_B_payload_bytes":med(x["B_payload_bytes"] for x in part),
            "median_workspace_bytes":med(x["workspace_capacity_bytes"] for x in part)
        }
        for label in ("workspace","owning","simd_disabled"):
            values=[x[label] for x in part]
            summary[stage][label]={
                "warm_median":med(x["warm_strongest"] for x in values),
                "warm_wins":sum(x["warm_strongest"]>1 for x in values),
                "warm_external_median":med(x["warm_external"] for x in values),
                "worst_warm":min(x["warm_strongest"] for x in values),
                "prep_plus_warm_estimate_median":med(
                    x["prep_plus_warm_estimate"] for x in values),
                "batch64_fastest_estimate_median":med(
                    x["batch_vs_fastest_warm_control_estimate"]["64"]
                    for x in values),
                "batch64_v197_prepared_estimate_median":med(
                    x["batch_vs_v197_prepared_estimate"]["64"]
                    for x in values),
            }
    return {"samples":len(data),"profiles":profiles,"summary":summary}

if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:
        print(json.dumps(audit(f),allow_nan=False))
