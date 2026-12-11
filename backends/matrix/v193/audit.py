"""Exact fixed-route V193 benchmark audit. No hindsight best-of-route selection."""
import csv
import json
import math
import statistics
import sys

HEADER = [
    "n", "profile", "route", "rep", "ns",
    "prep193_ns", "prep192_ns", "prep191_ns", "prep190_ns",
    "first193_ns", "right_bytes", "workspace_bytes", "cache", "stage",
]
SIZES = (16, 64, 128, 256)
PROFILES = 12
ROUTES = 15
REPEATS = 9
BATCH = (1, 4, 16, 64)

def median(values):
    return statistics.median(values)

def audit(stream):
    reader = csv.reader(stream)
    if next(reader, None) != HEADER:
        raise ValueError("V193 header mismatch")
    samples = {}
    details = {}
    marker = False
    for row in reader:
        if marker:
            raise ValueError("trailing data after parity marker")
        if row == ["ALL_PARITY_PASS"]:
            marker = True
            continue
        if len(row) != len(HEADER):
            raise ValueError("invalid CSV width")
        try:
            n, p, route, rep, ns, p193, p192, p191, p190, first, br, bw, cache, stage = map(int, row)
        except (ValueError, TypeError) as exc:
            raise ValueError("V193 noninteger measurement") from exc
        key = (n, p, route, rep)
        expected_stage = 0 if p < 4 else 1 if p < 8 else 2
        if (n not in SIZES or not 0 <= p < PROFILES or
            not 0 <= route < ROUTES or not 0 <= rep < REPEATS or
            ns <= 0 or min(p193, p192, p191, p190, first) <= 0 or
            br < 0 or bw < 0 or
            stage != expected_stage or key in samples or
            ((route in (0, 1) and cache not in (0, 1)) or
             (route == 2 and cache != 0) or
             (route > 2 and cache != 2))):
            raise ValueError("invalid, duplicate or unsupported sample")
        meta = (p193, p192, p191, p190, first, br, bw, stage)
        saved = details.setdefault((n, p), meta)
        if saved != meta:
            raise ValueError("inconsistent preparation or retained bytes")
        samples[key] = (ns, cache)
    want = len(SIZES)*PROFILES*ROUTES*REPEATS
    if not marker or len(samples) != want:
        raise ValueError(f"incomplete timing matrix {len(samples)}/{want}")

    profiles = []
    for n in SIZES:
        for p in range(PROFILES):
            times = [
                median(samples[n, p, route, rep][0]
                       for rep in range(REPEATS))
                for route in range(ROUTES)
            ]
            cache_hits = sum(samples[n, p, 0, rep][1]
                             for rep in range(REPEATS))
            if cache_hits not in (0, REPEATS):
                raise ValueError("unstable fixed cache eligibility")
            if any(samples[n, p, 1, rep][1] !=
                   samples[n, p, 0, rep][1]
                   for rep in range(REPEATS)):
                raise ValueError("owning/cache status mismatch")
            p193,p192,p191,p190,first,right_bytes,workspace_bytes,stage = details[n,p]
            baseline = min(times[3:])
            external = min(times[12:])
            row = {
                "n":n, "profile":p,
                "stage":("train" if p<4 else
                         "validation" if p<8 else "blind"),
                "cache_hits":cache_hits,
                "retained_right_bytes":right_bytes,
                "workspace_output_bytes":workspace_bytes,
                "prep193_ns":p193, "prep192_ns":p192,
                "prep191_ns":p191, "prep190_ns":p190,
                "first193_ns":first,
                "measured_prep_plus_first193_ns":p193+first,
                "median_ns":times,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda x:times[3+x]),
            }
            for route,name in ((0,"stack_workspace"),
                               (1,"stack_owning"),
                               (2,"no_avx2")):
                cur = times[route]
                saving = baseline-cur
                row[name]={
                    "warm_strongest":baseline/cur,
                    "warm_external":external/cur,
                    "prep_plus_warm_estimate":baseline/(p193+cur),
                    "break_even_calls_estimate":(
                        max(1,math.ceil(p193/saving))
                        if saving>0 else None),
                    "batch_strongest_warm_control_estimate":{
                        str(q):q*baseline/(p193+q*cur)
                        for q in BATCH},
                    "batch_vs_v192_prepared_estimate":{
                        str(q):(p192+q*times[3])/(p193+q*cur)
                        for q in BATCH},
                    "batch_vs_v191_prepared_estimate":{
                        str(q):(p191+q*times[4])/(p193+q*cur)
                        for q in BATCH},
                    "batch_vs_v190_prepared_estimate":{
                        str(q):(p190+q*times[5])/(p193+q*cur)
                        for q in BATCH},
                }
            profiles.append(row)
    summary={}
    for stage in ("train","validation","blind"):
        part=[x for x in profiles if x["stage"]==stage]
        summary[stage]={
            "profiles":len(part),
            "cache_eligible":sum(x["cache_hits"]==REPEATS for x in part),
            "right_bytes_median":median(x["retained_right_bytes"]
                                        for x in part),
            "workspace_bytes_median":median(x["workspace_output_bytes"]
                                            for x in part),
        }
        for name in ("stack_workspace","stack_owning","no_avx2"):
            values=[x[name] for x in part]
            summary[stage][name]={
                "warm_strongest_median":median(v["warm_strongest"]
                                               for v in values),
                "warm_strongest_wins":sum(v["warm_strongest"]>1
                                           for v in values),
                "warm_external_median":median(v["warm_external"]
                                              for v in values),
                "prep_plus_warm_estimate_median":median(
                    v["prep_plus_warm_estimate"] for v in values),
                "prep_plus_warm_wins":sum(
                    v["prep_plus_warm_estimate"]>1 for v in values),
                "worst_warm":min(v["warm_strongest"] for v in values),
                "batch64_strongest_control_median":median(
                    v["batch_strongest_warm_control_estimate"]["64"]
                    for v in values),
                "batch64_vs_v191_prepared_median":median(
                    v["batch_vs_v191_prepared_estimate"]["64"]
                    for v in values),
                "batch64_vs_v192_prepared_median":median(
                    v["batch_vs_v192_prepared_estimate"]["64"]
                    for v in values),
            }
    return {"samples":len(samples),"profiles":profiles,"summary":summary}

if __name__ == "__main__":
    with open(sys.argv[1],newline="") as handle:
        print(json.dumps(audit(handle),allow_nan=False))
