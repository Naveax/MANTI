"""Strict same-run non-oracle runtime dispatcher audit."""
import csv,json,math,statistics,sys
from collections import Counter

HEADER=["n","profile","route","rep","ns","selected","probes","stage"]
SIZES=(16,64,128,256)
ROUTES=14
REPEATS=9
PROFILES=12

def audit(lines):
    reader=csv.reader(lines)
    if next(reader,None)!=HEADER:raise ValueError("CSV header")
    samples={}
    marker=False
    for row in reader:
        if marker:raise ValueError("after parity marker")
        if row==["ALL_PARITY_PASS"]:
            marker=True;continue
        if len(row)!=len(HEADER):raise ValueError("width")
        n,p,r,k=map(int,row[:4]);duration=float(row[4])
        selected,probes,stage=map(int,row[5:])
        key=(n,p,r,k)
        if (n not in SIZES or not 0<=p<PROFILES or not 0<=r<ROUTES or
            not 0<=k<REPEATS or not math.isfinite(duration) or duration<=0 or
            key in samples or stage!=(0 if p<4 else 1 if p<8 else 2)):
            raise ValueError("missing/invalid/duplicate timing sample")
        if r==0:
            if selected not in (0,1) or not 0<=probes<=64:
                raise ValueError("dispatcher accounting")
            if n==16 and (selected or probes):
                raise ValueError("small shape bypass")
        elif selected or probes:raise ValueError("unexpected control metadata")
        samples[key]=(duration,selected,probes)
    if not marker or len(samples)!=len(SIZES)*PROFILES*ROUTES*REPEATS:
        raise ValueError("sample coverage")
    profiles=[]
    for n in SIZES:
        for p in range(PROFILES):
            med=[statistics.median(samples[n,p,r,i][0] for i in range(REPEATS))
                 for r in range(ROUTES)]
            strongest=min(med[1:]);external=min(med[7:10])
            # Repetitions may deliberately change B. A runtime dispatcher
            # must be allowed to choose a different correct route per input.
            decisions=Counter(samples[n,p,0,i][1] for i in range(REPEATS))
            probes=[samples[n,p,0,i][2] for i in range(REPEATS)]
            profiles.append(dict(n=n,profile=p,stage=("train" if p<4 else
                 "validation" if p<8 else "blind"),median_ns=med,
                 route_counts={str(k):v for k,v in decisions.items()},
                 sampled_reads_median=statistics.median(probes),
                 strongest=strongest/med[0],external=external/med[0],
                 best_control=1+min(range(ROUTES-1),key=lambda i:med[i+1])))
    summary={}
    for name in ("train","validation","blind"):
        subset=[x for x in profiles if x["stage"]==name]
        summary[name]=dict(profiles=len(subset),
            strongest_median=statistics.median(x["strongest"] for x in subset),
            external_median=statistics.median(x["external"] for x in subset),
            wins_strongest=sum(x["strongest"]>1 for x in subset),
            wins_external=sum(x["external"]>1 for x in subset),
            route_counts=dict(sum((Counter(x["route_counts"]) for x in subset),Counter())),
            worst=min(x["strongest"] for x in subset),
            best=max(x["strongest"] for x in subset))
    return dict(samples=len(samples),profiles=profiles,summary=summary)

if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:
        print(json.dumps(audit(f),allow_nan=False))
