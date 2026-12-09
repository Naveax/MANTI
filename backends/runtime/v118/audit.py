"""Strict audit of complete V118 stage-3 trajectory evidence."""
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from itertools import product

HEADER = ["n","spacing","dirty","route","rep","cold_ns","warm_ns","total_ns"]
ROUTES = ("control_row_incremental","v99_full","v105_full","v110_full",
          "v111_delta","v111_adaptive","v115_indexed","v115_adaptive","v116_patched","v116_adaptive")
PROFILES = tuple(product((512,2048),(4,16,64,128),(1,8,64)))
REPS = set(range(9))

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def audit(lines):
    rows = csv.reader(lines)
    require(next(rows, None) == HEADER, "wrong header")
    groups = defaultdict(dict)
    marker = False
    expected = {(*p,r) for p in PROFILES for r in ROUTES}
    for row in rows:
        require(not marker, "record after parity marker")
        if row == ["ALL_PARITY_PASS"]:
            marker = True
            continue
        require(len(row) == 8, "record width")
        n,s,d = map(int,row[:3])
        key = (n,s,d,row[3])
        rep = int(row[4])
        require(key in expected and rep in REPS, "unknown profile, route or trial")
        require(rep not in groups[key], "duplicate trial")
        cold,warm,total = map(float,row[5:])
        require(all(math.isfinite(v) and v > 0 for v in (cold,warm,total)), "invalid timing")
        require(math.isclose(cold+warm,total,rel_tol=1e-12,abs_tol=1e-6), "total mismatch")
        groups[key][rep] = (cold,warm,total)
    require(marker and set(groups)==expected, "missing profile or parity marker")
    require(all(set(v)==REPS for v in groups.values()), "missing trials")
    result=[]
    for p in PROFILES:
        summaries={}
        for r in ROUTES:
            vals=list(groups[(*p,r)].values())
            c,w,t=(statistics.median(v[i] for v in vals) for i in range(3))
            summaries[r]={"cold_ns":c,"warm_ns":w,"total_ns":t,
                          "p95_total_ns":max(v[2] for v in vals)}
        prior=min(summaries[r]["total_ns"] for r in ROUTES[:6])
        indexed=min(summaries[r]["total_ns"] for r in ROUTES[6:8])
        patched=min(summaries[r]["total_ns"] for r in ROUTES[8:])
        result.append({"n":p[0],"spacing":p[1],"dirty":p[2],"routes":summaries,
                       "indexed_vs_best_prior_total":prior/indexed,
                       "patched_vs_best_prior_total":min(prior,indexed)/patched})
    return {"profiles":len(PROFILES),"routes":len(ROUTES),"samples":len(expected)*len(REPS),"results":result}

if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:
        print(json.dumps(audit(f),indent=2,allow_nan=False))
