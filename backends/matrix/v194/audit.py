"""V194 raw independent fixed-route matrix audit, exact-shape and provenance."""
import csv
import json
import math
import statistics
import sys

HEADER = [
    "n","profile","route","rep","ns",
    "prep194_ns","prep193_ns","prep192_ns","prep191_ns",
    "prep190_ns","first194_ns","chosen","bytes_right",
    "bytes_workspace","wide_avx2","stage",
]
SIZES = (16,64,128,256)
PROFILES = 12
ROUTES = 16
REPEATS = 9
BATCH = (1,4,16,64)

def median(values):
    return statistics.median(values)

def audit(reader):
    rows=csv.reader(reader)
    if next(rows,None)!=HEADER:
        raise ValueError("V194 raw CSV header mismatch")
    samples={}
    fixture_meta={}
    parity=False
    for record in rows:
        if parity:
            raise ValueError("extra rows after final parity marker")
        if record==["ALL_PARITY_PASS"]:
            parity=True
            continue
        if len(record)!=len(HEADER):
            raise ValueError("invalid V194 CSV width")
        try:
            n,p,r,rep,ns,p194,p193,p192,p191,p190,first,chosen,rb,wb,wide,stage=map(int,record)
        except (TypeError,ValueError) as exc:
            raise ValueError("non-integer timing field") from exc
        key=(n,p,r,rep)
        want_stage=0 if p<4 else 1 if p<8 else 2
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or
            ns<=0 or min(p194,p193,p192,p191,p190,first)<=0 or
            chosen not in (0,1,2) or rb<0 or wb<0 or
            stage!=want_stage or key in samples or
            ((r in (0,1) and wide not in (0,1)) or
             (r==2 and wide!=0) or
             (r>2 and wide!=2))):
            raise ValueError("invalid, duplicated, or untrusted timing")
        info=(p194,p193,p192,p191,p190,first,chosen,rb,wb,stage)
        if fixture_meta.setdefault((n,p),info)!=info:
            raise ValueError("inconsistent B preparation or memory metadata")
        samples[key]=(ns,wide)
    expected=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not parity or len(samples)!=expected:
        raise ValueError(f"incomplete benchmark: {len(samples)}/{expected}")

    profiles=[]
    for n in SIZES:
        for p in range(PROFILES):
            ms=[
                median(samples[n,p,r,rep][0] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p194,p193,p192,p191,p190,first,chosen,rb,wb,stage=fixture_meta[n,p]
            cache=sum(samples[n,p,0,rep][1] for rep in range(REPEATS))
            if cache not in (0,REPEATS):
                raise ValueError("unstable AVX2 fixed-route eligibility")
            if any(samples[n,p,1,rep][1]!=samples[n,p,0,rep][1]
                   for rep in range(REPEATS)):
                raise ValueError("owning/workspace ISA mismatch")
            if chosen!=2 and cache!=0:
                raise ValueError("wide SIMD outside wide engine")
            best=min(ms[3:])
            external=min(ms[13:])
            profile={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "selected_engine":("exact_reduction","narrow_cached","wide32_cached")[chosen],
                "wide_avx2_samples":cache,
                "retained_right_payload_bytes_lower_bound":rb,
                "caller_workspace_capacity_bytes":wb,
                "prep194_ns":p194,"prep193_ns":p193,"prep192_ns":p192,
                "prep191_ns":p191,"prep190_ns":p190,
                "measured_first194_ns":first,
                "measured_prep_plus_first194_ns":p194+first,
                "median_ns":ms,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda t:ms[3+t]),
            }
            for r,name in ((0,"wide_dispatch_workspace"),
                           (1,"wide_dispatch_owning"),
                           (2,"forced_no_avx2")):
                cur=ms[r]
                profile[name]={
                    "warm_strongest":best/cur,
                    "warm_external":external/cur,
                    "prep_plus_warm_estimate":best/(p194+cur),
                    "batch_vs_strongest_warm_control_estimate":{
                        str(q):q*best/(p194+q*cur) for q in BATCH
                    },
                    "batch_vs_v193_prepared_estimate":{
                        str(q):(p193+q*ms[3])/(p194+q*cur) for q in BATCH
                    },
                    "batch_vs_v192_prepared_estimate":{
                        str(q):(p192+q*ms[4])/(p194+q*cur) for q in BATCH
                    },
                    "batch_vs_v191_prepared_estimate":{
                        str(q):(p191+q*ms[5])/(p194+q*cur) for q in BATCH
                    },
                    "break_even_calls_vs_fastest_control_estimate":(
                        max(1,math.ceil(p194/(best-cur)))
                        if best>cur else None
                    ),
                }
            profiles.append(profile)
    summary={}
    for stage in ("train","validation","blind"):
        part=[p for p in profiles if p["stage"]==stage]
        summary[stage]={
            "profiles":len(part),
            "exact_reduction":sum(x["selected_engine"]=="exact_reduction"
                                  for x in part),
            "narrow_cached":sum(x["selected_engine"]=="narrow_cached"
                                for x in part),
            "wide32_cached":sum(x["selected_engine"]=="wide32_cached"
                                for x in part),
            "wide_avx2_active":sum(x["wide_avx2_samples"]==REPEATS
                                   for x in part),
            "right_payload_median_bytes":median(
                x["retained_right_payload_bytes_lower_bound"] for x in part),
            "workspace_median_bytes":median(
                x["caller_workspace_capacity_bytes"] for x in part),
        }
        for name in ("wide_dispatch_workspace","wide_dispatch_owning",
                     "forced_no_avx2"):
            vals=[x[name] for x in part]
            summary[stage][name]={
                "warm_median":median(v["warm_strongest"] for v in vals),
                "warm_wins":sum(v["warm_strongest"]>1 for v in vals),
                "external_median":median(v["warm_external"] for v in vals),
                "prep_plus_warm_median":median(
                    v["prep_plus_warm_estimate"] for v in vals),
                "prep_plus_warm_wins":sum(
                    v["prep_plus_warm_estimate"]>1 for v in vals),
                "worst_warm":min(v["warm_strongest"] for v in vals),
                "batch64_vs_strongest_median":median(
                    v["batch_vs_strongest_warm_control_estimate"]["64"]
                    for v in vals),
                "batch64_vs_v193_median":median(
                    v["batch_vs_v193_prepared_estimate"]["64"]
                    for v in vals),
                "batch64_vs_v192_median":median(
                    v["batch_vs_v192_prepared_estimate"]["64"]
                    for v in vals),
                "batch64_vs_v191_median":median(
                    v["batch_vs_v191_prepared_estimate"]["64"]
                    for v in vals),
            }
    return {"samples":len(samples),"profiles":profiles,"summary":summary}

if __name__=="__main__":
    with open(sys.argv[1],newline="") as stream:
        print(json.dumps(audit(stream),allow_nan=False))
