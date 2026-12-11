"""Strict cold/warm prepared-matrix benchmark audit (no timing oracle routing)."""
import csv,json,math,statistics,sys
from collections import defaultdict
from pathlib import Path

HEADER=["n","profile","route","rep","ns","prepare_ns","rows","isa","stage"]
SIZES=(16,64,128,256)
ROUTES=19
REPEATS=9
PROFILES=12

def audit(lines):
    reader=csv.reader(lines)
    if next(reader,None)!=HEADER:
        raise ValueError("CSV header")
    samples={}
    marker=False
    for row in reader:
        if marker:
            raise ValueError("data after final marker")
        if row==["ALL_PARITY_PASS"]:
            marker=True
            continue
        if len(row)!=len(HEADER):
            raise ValueError("CSV width")
        n,p,r,k=map(int,row[:4])
        ns,prepare_ns=map(float,row[4:6])
        rows,isa,stage=map(int,row[6:])
        key=(n,p,r,k)
        if (n not in SIZES or not 0<=p<PROFILES or not 0<=r<ROUTES or
            not 0<=k<REPEATS or not math.isfinite(ns) or ns<=0 or
            not math.isfinite(prepare_ns) or prepare_ns<0 or
            key in samples or stage!=(0 if p<4 else 1 if p<8 else 2)):
            raise ValueError("invalid or duplicate sample")
        expected_rows=n if p<4 else (1,4,n//4,n//2,2,4,n//4,n//2)[p-4]
        if r<6 or r>=8:
            if rows or prepare_ns or isa:raise ValueError("legacy metadata")
        else:
            if rows!=expected_rows or isa not in (1,3,11,12):
                raise ValueError("prepared metadata")
            if (r==6 and prepare_ns) or (r==7 and prepare_ns>ns):
                raise ValueError("preparation timing")
        samples[key]=(ns,prepare_ns)
    if not marker or len(samples)!=len(SIZES)*PROFILES*ROUTES*REPEATS:
        raise ValueError("sample coverage")
    results=[]
    for n in SIZES:
        for p in range(PROFILES):
            med=[statistics.median(samples[n,p,r,k][0] for k in range(REPEATS))
                 for r in range(ROUTES)]
            cost=statistics.median(samples[n,p,7,k][1] for k in range(REPEATS))
            control=min(med[:6]+med[8:])
            external=min(med[3:6])
            warm=med[6];cold=med[7]
            calls={}
            for count in (1,8,32):
                calls[str(count)]=count*control/(cost+count*warm)
            breakeven=None if warm>=control else math.floor(cost/(control-warm))+1
            results.append(dict(n=n,profile=p,stage=("train" if p<4 else
                                "validation" if p<8 else "blind"),
                                median_ns=med,prep_ns=cost,external=external/warm,
                                strongest=control/warm,cold_vs_strongest=control/cold,
                                amortized_vs_strongest=calls,break_even_calls=breakeven))
    summary={}
    for stage in ("train","validation","blind"):
        selected=[x for x in results if x["stage"]==stage]
        summary[stage]=dict(
            profiles=len(selected),
            warm_median=statistics.median(x["strongest"] for x in selected),
            cold_median=statistics.median(x["cold_vs_strongest"] for x in selected),
            wins_warm=sum(x["strongest"]>1 for x in selected),
            wins_cold=sum(x["cold_vs_strongest"]>1 for x in selected),
            amortized_32_median=statistics.median(
                x["amortized_vs_strongest"]["32"] for x in selected))
    return dict(samples=len(samples),profiles=results,summary=summary)

if __name__=="__main__":
    with open(sys.argv[1],newline="") as file:
        print(json.dumps(audit(file),allow_nan=False))
