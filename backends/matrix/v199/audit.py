"""V199 strict exact-source 21-route randomized warm timing audit."""
import csv
import json
import math
import statistics
import sys

HEADER=[
    "n","profile","route","rep","ns",
    "prep199_ns","prep198_ns","prep197_ns","prep196_ns",
    "prep195_ns","prep194_ns","prep193_ns","prep192_ns",
    "prep191_ns","prep190_ns","first199_ns",
    "chosen","bytes_right","bytes_workspace","stage"
]
SIZES=(16,64,128,256)
PROFILES=12
ROUTES=21
REPEATS=9
BATCH=(1,4,16,64)
def median(xs):
    return statistics.median(xs)

def audit(stream):
    reader=csv.reader(stream)
    if next(reader,None)!=HEADER:
        raise ValueError("V199 raw CSV header mismatch")
    raw={}
    fixtures={}
    marker=False
    for row in reader:
        if marker:
            raise ValueError("trailing row after terminal parity")
        if row==["ALL_PARITY_PASS"]:
            marker=True
            continue
        if len(row)!=len(HEADER):
            raise ValueError("V199 raw CSV width")
        try:
            n,p,r,rep,ns,p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage=map(int,row)
        except (TypeError,ValueError) as ex:
            raise ValueError("V199 noninteger field") from ex
        key=(n,p,r,rep)
        expected_stage=0 if p<4 else 1 if p<8 else 2
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or ns<=0 or
            min(p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first)<=0 or
            chosen not in (0,1) or rb<0 or wb<0 or
            stage!=expected_stage or key in raw):
            raise ValueError("V199 invalid/duplicate/out-of-domain timing")
        meta=(p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage)
        if fixtures.setdefault((n,p),meta)!=meta:
            raise ValueError("V199 inconsistent B fixture metadata")
        raw[key]=ns
    count=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not marker or len(raw)!=count:
        raise ValueError(f"V199 incomplete raw records {len(raw)}/{count}")
    profiles=[]
    for n in SIZES:
        for p in range(PROFILES):
            times=[
                median(raw[n,p,r,rep] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage=fixtures[n,p]
            best=min(times[3:])
            external=min(times[18:])
            obj={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "route":"panel8_wide" if chosen==0 else "previous198",
                "retained_B_payload_bytes":rb,
                "workspace_capacity_bytes":wb,
                "prep199_ns":p199,"prep198_ns":p198,"prep197_ns":p197,
                "prep196_ns":p196,"prep195_ns":p195,"prep194_ns":p194,
                "prep193_ns":p193,"prep192_ns":p192,"prep191_ns":p191,
                "prep190_ns":p190,
                "first199_ns":first,
                "observed_prep_plus_first199_ns":p199+first,
                "median_ns":times,
                "fastest_valid_route":3+min(range(ROUTES-3),
                    key=lambda j:times[j+3])
            }
            for r,label in ((0,"workspace"),(1,"owning"),(2,"forced_scalar")):
                dur=times[r]
                obj[label]={
                    "warm_strongest":best/dur,
                    "warm_external":external/dur,
                    "prep_plus_warm_estimate":best/(p199+dur),
                    "batch64_vs_best_warm_estimate":64*best/(p199+64*dur),
                    "batch64_vs_v198_prepared_estimate":(
                        p198+64*times[3])/(p199+64*dur),
                    "break_even_calls_estimate":(
                        max(1,math.ceil(p199/(best-dur))) if best>dur else None)
                }
            profiles.append(obj)
    summary={}
    for stage in ("train","validation","blind"):
        p=[x for x in profiles if x["stage"]==stage]
        summary[stage]={
            "profiles":len(p),
            "panels":sum(x["route"]=="panel8_wide" for x in p),
            "fallbacks":sum(x["route"]=="previous198" for x in p),
            "median_B_payload_bytes":median(
                x["retained_B_payload_bytes"] for x in p),
            "median_workspace_bytes":median(
                x["workspace_capacity_bytes"] for x in p),
        }
        for route in ("workspace","owning","forced_scalar"):
            vals=[x[route] for x in p]
            summary[stage][route]={
                "warm_median":median(x["warm_strongest"] for x in vals),
                "warm_wins":sum(x["warm_strongest"]>1 for x in vals),
                "warm_external_median":median(
                    x["warm_external"] for x in vals),
                "worst_warm":min(x["warm_strongest"] for x in vals),
                "batch64_estimated_best_warm_median":median(
                    x["batch64_vs_best_warm_estimate"] for x in vals),
                "batch64_estimated_v198_prepared_median":median(
                    x["batch64_vs_v198_prepared_estimate"] for x in vals)
            }
    return {"samples":len(raw),"profiles":profiles,"summary":summary}

if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:
        print(json.dumps(audit(f),allow_nan=False))
