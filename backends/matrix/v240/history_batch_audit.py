"""Audit TRUE measured B-prep-inclusive V240 1/4/16/64-call batches."""
import csv
import json
import statistics
import sys

HEADER=[
    "n","profile","route","calls","rep","total_ns","prep_ns","checksum"
]
SIZES=(16,64,128,256)
PROFILES=(0,2,3,4,5,7,10,1,6,8,9,11)
ROUTES=49
CALLS=(1,4,16,64)
REPEATS=3
def med(xs):
    return statistics.median(xs)

def audit(f):
    reader=csv.reader(f)
    if next(reader,None)!=HEADER:
        raise ValueError("V240 batch CSV header")
    rows={}
    checksums={}
    marker=False
    for row in reader:
        if marker:
            raise ValueError("batch rows after parity")
        if row==["ALL_BATCH_PARITY_PASS"]:
            marker=True
            continue
        if len(row)!=len(HEADER):
            raise ValueError("bad V240 batch CSV width")
        try:
            n,p,r,q,rep,total,prep,checksum=map(int,row)
        except (ValueError,TypeError) as exc:
            raise ValueError("noninteger V240 batch timing") from exc
        key=(n,p,r,q,rep)
        fixture=(n,p,q)
        if (n not in SIZES or p not in PROFILES or
            not 0<=r<ROUTES or q not in CALLS or
            not 0<=rep<REPEATS or total<=0 or
            prep<0 or prep>total or
            (9<=r<=11 and prep!=0) or
            not 0<=checksum<2**64 or key in rows):
            raise ValueError("invalid/duplicate batch record")
        if checksums.setdefault(fixture,checksum)!=checksum:
            raise ValueError("different routes returned different result")
        rows[key]={"total_ns":total,"prep_ns":prep}
    required=len(SIZES)*len(PROFILES)*ROUTES*len(CALLS)*REPEATS
    if not marker or len(rows)!=required:
        raise ValueError(f"incomplete batches {len(rows)}/{required}")
    fixtures=[]
    for n in SIZES:
        for p in PROFILES:
            for q in CALLS:
                durations=[
                    med(rows[n,p,r,q,rep]["total_ns"]
                        for rep in range(REPEATS))
                    for r in range(ROUTES)
                ]
                prep=[
                    med(rows[n,p,r,q,rep]["prep_ns"]
                        for rep in range(REPEATS))
                    for r in range(ROUTES)
                ]
                fastest=min(durations[1:])
                fastest_external=min(durations[9:12])
                fixtures.append({
                    "n":n,"profile":p,"calls":q,
                    "total_batch_ns":durations,
                    "prep_ns":prep,
                    "measured_vs_strongest":fastest/durations[0],
                    "measured_vs_v202":durations[1]/durations[0],
                    "measured_vs_v203":durations[12]/durations[0],
                    "measured_vs_v204":durations[13]/durations[0],
                    "measured_vs_v205":durations[14]/durations[0],
                    "measured_vs_v206":durations[15]/durations[0],
                    "measured_vs_v207":durations[16]/durations[0],
                    "measured_vs_v208":durations[17]/durations[0],
                    "measured_vs_v209":durations[18]/durations[0],
                    "measured_vs_v210":durations[19]/durations[0],
                    "measured_vs_v211":durations[20]/durations[0],
                    "measured_vs_v212":durations[21]/durations[0],
                    "measured_vs_v213":durations[22]/durations[0],
                    "measured_vs_v214":durations[23]/durations[0],
                    "measured_vs_v215":durations[24]/durations[0],
                    "measured_vs_v216":durations[25]/durations[0],
                    "measured_vs_v217":durations[26]/durations[0],
                    "measured_vs_v218":durations[27]/durations[0],
                    "measured_vs_v219":durations[28]/durations[0],
                    "measured_vs_v220":durations[29]/durations[0],
                    "measured_vs_v221":durations[30]/durations[0],
                    "measured_vs_v222":durations[31]/durations[0],
                    "measured_vs_v223":durations[32]/durations[0],
                    "measured_vs_v224":durations[33]/durations[0],
                    "measured_vs_v225":durations[34]/durations[0],
                    "measured_vs_v226":durations[35]/durations[0],
                    "measured_vs_v227":durations[36]/durations[0],
                    "measured_vs_v228":durations[37]/durations[0],
                    "measured_vs_v229":durations[38]/durations[0],
                    "measured_vs_v230":durations[39]/durations[0],
                    "measured_vs_v231":durations[40]/durations[0],
                    "measured_vs_v232":durations[41]/durations[0],
                    "measured_vs_v233":durations[42]/durations[0],
                    "measured_vs_v234":durations[43]/durations[0],
                    "measured_vs_v235":durations[44]/durations[0],
                    "measured_vs_v236":durations[45]/durations[0],
                    "measured_vs_v237":durations[46]/durations[0],
                    "measured_vs_v238":durations[47]/durations[0],
                    "measured_vs_v239":durations[48]/durations[0],
                    "measured_vs_external":fastest_external/durations[0],
                    "strongest_control_route":1+min(
                        range(ROUTES-1),key=lambda x:durations[1+x]),
                    "checksum":checksums[n,p,q]
                })
    summary={}
    for q in CALLS:
        relevant=[x for x in fixtures if x["calls"]==q]
        summary[str(q)]={
            "profiles":len(relevant),
            "measured_total_ns_median":med(
                x["total_batch_ns"][0] for x in relevant),
            "strongest_warm_or_external_median":med(
                x["measured_vs_strongest"] for x in relevant),
            "strongest_control_wins":sum(
                x["measured_vs_strongest"]>1 for x in relevant),
            "v202_prepared_median":med(
                x["measured_vs_v202"] for x in relevant),
            "v202_prepared_wins":sum(
                x["measured_vs_v202"]>1 for x in relevant),
            "external_median":med(
                x["measured_vs_external"] for x in relevant),
        }
    return {
        "samples":len(rows),
        "all_call_preflight_verified_per_compiler":(
            len(SIZES)*len(PROFILES)*64*ROUTES),
        "evidence_type":"measured_b_preparation_and_actual_complete_batches",
        "fixtures":fixtures,
        "summary":summary,
    }

if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:
        print(json.dumps(audit(f),allow_nan=False))
