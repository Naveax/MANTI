"""Strict V240 exact 62-route same-run, per-B signed20 audit."""
import csv
import json
import statistics
import sys

HEADER=[
    "n","profile","route","rep","ns",
    "prep240_ns","prep202_ns","prep201_ns","prep200_ns","prep199_ns","prep198_ns","prep197_ns",
    "prep196_ns","prep195_ns","prep194_ns","prep193_ns",
    "prep192_ns","prep191_ns","prep190_ns","first240_ns",
    "chosen","bytes_right","bytes_workspace","stage","prep203_control_ns","first_isa","prep204_control_ns","prep205_control_ns","prep206_control_ns","prep207_control_ns","prep208_control_ns","prep209_control_ns","prep210_control_ns","prep211_control_ns","prep212_control_ns","prep213_control_ns","prep214_control_ns","prep215_control_ns","prep216_control_ns","prep217_control_ns","prep218_control_ns","prep219_control_ns","prep220_control_ns","prep221_control_ns","prep222_control_ns","prep223_control_ns","prep224_control_ns","prep225_control_ns","prep226_control_ns","prep227_control_ns","prep228_control_ns","prep229_control_ns","prep230_control_ns","prep231_control_ns","prep232_control_ns","prep233_control_ns","prep234_control_ns","prep235_control_ns","prep236_control_ns","prep237_control_ns","prep238_control_ns","prep239_control_ns"
]
SIZES=(16,64,128,256)
PROFILES=12
ROUTES=62
REPEATS=9

def med(xs):
    return statistics.median(xs)

def audit(stream):
    reader=csv.reader(stream)
    if next(reader,None)!=HEADER:
        raise ValueError("V240 exact warm header mismatch")
    timings={}
    facts={}
    parity=False
    for row in reader:
        if parity:
            raise ValueError("V240 trailing data after parity")
        if row==["ALL_PARITY_PASS"]:
            parity=True
            continue
        if len(row)!=len(HEADER):
            raise ValueError("V240 warm CSV row width")
        try:
            n,p,r,rep,ns,p240,p202,p201,p200,p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage,p203c,first_isa,p204c,p205c,p206c,p207c,p208c,p209c,p210c,p211c,p212c,p213c,p214c,p215c,p216c,p217c,p218c,p219c,p220c,p221c,p222c,p223c,p224c,p225c,p226c,p227c,p228c,p229c,p230c,p231c,p232c,p233c,p234c,p235c,p236c,p237c,p238c,p239c=map(int,row)
        except (TypeError,ValueError) as exc:
            raise ValueError("V240 noninteger warm data") from exc
        key=(n,p,r,rep)
        fixture=(n,p)
        if (n not in SIZES or not 0<=p<PROFILES or
            not 0<=r<ROUTES or not 0<=rep<REPEATS or
            ns<=0 or min(p240,p202,p201,p200,p199,p198,p197,p196,p195,
                         p194,p193,p192,p191,p190,first,p203c,p204c,p205c,p206c,p207c,p208c,p209c,p210c,p211c,p212c,p213c,p214c,p215c,p216c,p217c,p218c,p219c,p220c,p221c,p222c,p223c,p224c,p225c,p226c,p227c,p228c,p229c,p230c,p231c,p232c,p233c,p234c,p235c,p236c,p237c,p238c,p239c)<=0 or
            chosen not in (0,1,2,3,4,5,6) or rb<0 or wb<0 or first_isa<0 or
            stage!=(0 if p<4 else 1 if p<8 else 2) or
            key in timings):
            raise ValueError("V240 invalid/out-of-domain/duplicate timing")
        meta=(p240,p202,p201,p200,p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage,p203c,first_isa,p204c,p205c,p206c,p207c,p208c,p209c,p210c,p211c,p212c,p213c,p214c,p215c,p216c,p217c,p218c,p219c,p220c,p221c,p222c,p223c,p224c,p225c,p226c,p227c,p228c,p229c,p230c,p231c,p232c,p233c,p234c,p235c,p236c,p237c,p238c,p239c)
        if facts.setdefault(fixture,meta)!=meta:
            raise ValueError("V240 per-B preparation inconsistency")
        timings[key]=ns
    expected=len(SIZES)*PROFILES*ROUTES*REPEATS
    if not parity or len(timings)!=expected:
        raise ValueError(f"V240 incomplete warm samples {len(timings)}/{expected}")
    profiles=[]
    route_names=("integer_panel","previous202","fma_panel","exact_zero","exact_singleton","tiny_exact","periodic_exact")
    for n in SIZES:
        for p in range(PROFILES):
            times=[
                med(timings[n,p,r,rep] for rep in range(REPEATS))
                for r in range(ROUTES)
            ]
            p240,p202,p201,p200,p199,p198,p197,p196,p195,p194,p193,p192,p191,p190,first,chosen,rb,wb,stage,p203c,first_isa,p204c,p205c,p206c,p207c,p208c,p209c,p210c,p211c,p212c,p213c,p214c,p215c,p216c,p217c,p218c,p219c,p220c,p221c,p222c,p223c,p224c,p225c,p226c,p227c,p228c,p229c,p230c,p231c,p232c,p233c,p234c,p235c,p236c,p237c,p238c,p239c=facts[n,p]
            strongest=min(times[3:])
            external=min(times[22:25])
            obj={
                "n":n,"profile":p,
                "stage":"train" if p<4 else "validation" if p<8 else "blind",
                "route":route_names[chosen],
                "B_payload_bytes":rb,
                "workspace_capacity_bytes":wb,
                "prep240_ns":p240,"prep202_ns":p202,"prep201_ns":p201,"prep200_ns":p200,"prep199_ns":p199,
                "prep198_ns":p198,"prep197_ns":p197,"prep196_ns":p196,
                "prep195_ns":p195,"prep194_ns":p194,"prep193_ns":p193,
                "prep192_ns":p192,"prep191_ns":p191,"prep190_ns":p190,
                "first240_ns":first,
                "observed_prep_plus_first240_ns":p240+first,
                "median_ns":times,"prep203_control_ns":p203c,"first_isa":first_isa,"prep204_control_ns":p204c,"prep205_control_ns":p205c,"prep206_control_ns":p206c,"prep207_control_ns":p207c,"prep208_control_ns":p208c,"prep209_control_ns":p209c,"prep210_control_ns":p210c,"prep211_control_ns":p211c,"prep212_control_ns":p212c,"prep213_control_ns":p213c,"prep214_control_ns":p214c,"prep215_control_ns":p215c,"prep216_control_ns":p216c,"prep217_control_ns":p217c,"prep218_control_ns":p218c,"prep219_control_ns":p219c,"prep220_control_ns":p220c,"prep221_control_ns":p221c,"prep222_control_ns":p222c,"prep223_control_ns":p223c,"prep224_control_ns":p224c,"prep225_control_ns":p225c,"prep226_control_ns":p226c,"prep227_control_ns":p227c,"prep228_control_ns":p228c,"prep229_control_ns":p229c,"prep230_control_ns":p230c,"prep231_control_ns":p231c,"prep232_control_ns":p232c,"prep233_control_ns":p233c,"prep234_control_ns":p234c,"prep235_control_ns":p235c,"prep236_control_ns":p236c,"prep237_control_ns":p237c,"prep238_control_ns":p238c,"prep239_control_ns":p239c,
                "fastest_control_route":3+min(
                    range(ROUTES-3),key=lambda x:times[3+x])
            }
            for r,label in ((0,"workspace"),(1,"owning"),(2,"forced_scalar")):
                current=times[r]
                obj[label]={
                    "warm_strongest":strongest/current,
                    "warm_external":external/current,"warm_v203":times[25]/current,"warm_v204":times[26]/current,"warm_v205":times[27]/current,"warm_v206":times[28]/current,"warm_v207":times[29]/current,"warm_v208":times[30]/current,"warm_v209":times[31]/current,"warm_v210":times[32]/current,"warm_v211":times[33]/current,"warm_v212":times[34]/current,"warm_v213":times[35]/current,"warm_v214":times[36]/current,"warm_v215":times[37]/current,"warm_v216":times[38]/current,"warm_v217":times[39]/current,"warm_v218":times[40]/current,"warm_v219":times[41]/current,"warm_v220":times[42]/current,"warm_v221":times[43]/current,"warm_v222":times[44]/current,"warm_v223":times[45]/current,"warm_v224":times[46]/current,"warm_v225":times[47]/current,"warm_v226":times[48]/current,"warm_v227":times[49]/current,"warm_v228":times[50]/current,"warm_v229":times[51]/current,"warm_v230":times[52]/current,"warm_v231":times[53]/current,"warm_v232":times[54]/current,"warm_v233":times[55]/current,"warm_v234":times[56]/current,"warm_v235":times[57]/current,"warm_v236":times[58]/current,"warm_v237":times[59]/current,"warm_v238":times[60]/current,"warm_v239":times[61]/current,
                    "prep_plus_warm_estimate":strongest/(p240+current),
                    "batch64_warm_estimate":64*strongest/(p240+64*current),
                    "batch64_v202_prepared_estimate":(
                        p202+64*times[3])/(p240+64*current)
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
