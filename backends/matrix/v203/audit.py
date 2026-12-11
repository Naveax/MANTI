"""Strict V203 exact 25-route same-run, per-B signed20 audit."""
import csv
import json
import statistics
import sys

HEADER=[
    "n","profile","route","rep","ns",
    "prep203_ns","prep202_ns","prep201_ns","prep200_ns","prep199_ns","prep198_ns","prep197_ns",
    "prep196_ns","prep195_ns","prep194_ns","prep193_ns",
    "prep192_ns","prep191_ns","prep190_ns","first203_ns",
    "chosen","bytes_right","bytes_workspace","stage"
]
SIZES=(16,64,128,256)
PROFILES=12
ROUTES=25
REPEATS=9

def med(xs):
    return statistics.median(xs)

def audit(stream):
    reader=csv.reader(stream)
    if next(reader,None)!=HEADER:
        raise ValueError("V203 exact warm header mismatch")
    timings={}
    facts={}
    parity=False
    for row in reader:
        if parity:
            raise ValueError("V203 trailing data after parity")
        if row==["ALL_PARITY_PASS"]:
            parity=True
            continue
        if len(row)!=len(HEADER):
            raise ValueError("V203 warm CSV row width")
        try:
            n,p,r,rep,ns,p203,p202,p201,p200,p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage=map(int,row)
        except (TypeError,ValueError) as exc:
            raise ValueError("V203 noninteger warm data") from exc
        key=(n,p,r,rep)
        fixture=(n,p)
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or
            ns<=0 or min(p203,p202,p201,p200,p199,p198,p197,p196,p195,
                         p194,p193,p192,p191,p190,first)<=0 or
            chosen not in (0,1) or rb<0 or wb<0 or
            stage!=(0 if p<4 else 1 if p<8 else 2) or
            key in timings):
            raise ValueError("V203 invalid/out-of-domain/duplicate timing")
        meta=(p203,p202,p201,p200,p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage)
        if facts.setdefault(fixture,meta)!=meta:
            raise ValueError("V203 per-B preparation inconsistency")
        timings[key]=ns
    expected=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not parity or len(timings)!=expected:
        raise ValueError(f"V203 incomplete warm samples {len(timings)}/{expected}")
    profiles=[]
    route_names=("support_fma_panel","previous202")
    for n in SIZES:
        for p in range(PROFILES):
            times=[
                med(timings[n,p,r,rep] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p203,p202,p201,p200,p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage=facts[n,p]
            strongest=min(times[3:])
            external=min(times[22:])
            obj={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "route":route_names[chosen],
                "B_payload_bytes":rb,
                "workspace_capacity_bytes":wb,
                "prep203_ns":p203,"prep202_ns":p202,"prep201_ns":p201,"prep200_ns":p200,"prep199_ns":p199,
                "prep198_ns":p198,"prep197_ns":p197,"prep196_ns":p196,
                "prep195_ns":p195,"prep194_ns":p194,"prep193_ns":p193,
                "prep192_ns":p192,"prep191_ns":p191,"prep190_ns":p190,
                "first203_ns":first,
                "observed_prep_plus_first203_ns":p203+first,
                "median_ns":times,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda x:times[3+x])
            }
            for r,label in ((0,"workspace"),(1,"owning"),(2,"forced_scalar")):
                current=times[r]
                obj[label]={
                    "warm_strongest":strongest/current,
                    "warm_external":external/current,
                    "prep_plus_warm_estimate":strongest/(p203+current),
                    "batch64_warm_estimate":64*strongest/(p203+64*current),
                    "batch64_v202_prepared_estimate":(
                        p202+64*times[3])/(p203+64*current)
                }
            profiles.append(obj)
    summary={}
    for stage in ("train","validation","blind"):
        subset=[x for x in profiles if x["stage"]==stage]
        summary[stage]={
            "profiles":len(subset),
            "selected":{name:sum(x["route"]==name for x in subset)
                        for name in route_names},
            "median_B_bytes":med(x["B_payload_bytes"] for x in subset),
            "median_workspace_bytes":med(
                x["workspace_capacity_bytes"] for x in subset)
        }
        for name in ("workspace","owning","forced_scalar"):
            d=[x[name] for x in subset]
            summary[stage][name]={
                "warm_median":med(x["warm_strongest"] for x in d),
                "warm_wins":sum(x["warm_strongest"]>1 for x in d),
                "external_median":med(x["warm_external"] for x in d),
                "worst_warm":min(x["warm_strongest"] for x in d),
                "batch64_estimated_warm_median":med(
                    x["batch64_warm_estimate"] for x in d),
                "batch64_estimated_v202_median":med(
                    x["batch64_v202_prepared_estimate"] for x in d)
            }
    return {"samples":len(timings),"profiles":profiles,"summary":summary}

if __name__=="__main__":
    with open(sys.argv[1],newline="") as stream:
        print(json.dumps(audit(stream),allow_nan=False))
