"""Independent domain and median replay of the recorded MANTI pilot."""
import csv,json,pathlib,statistics,sys
root=pathlib.Path(sys.argv[1])
for kind,shapes,repeats,field in (
    ("process",((8,0),(8,4),(16,0),(16,4),(16,8),(32,0),(32,4),(32,8)),21,"process_ns"),
    ("clock",((8,0),(8,4),(16,0),(16,4),(16,8)),41,"body_ns")):
    p=root/kind;report=json.loads((p/"report.json").read_text())
    expected={(n,period,mag,i,r) for n,period in shapes for mag in (63,1048576) for i in range(repeats) for r in ("stc","cpp","manti")}
    records={}
    with (p/"raw.csv").open(newline="") as f:
        for x in csv.DictReader(f):
            k=tuple(int(x[a]) for a in ("n","period","mag","rep"))+(x["route"],)
            assert k in expected and k not in records
            v=int(x[field]);assert v>0
            records[k]=v
    assert records.keys()==expected and report["samples"]==len(records)
    wins=0;ratios=[];vs_manti=[]
    for profile in report["profiles"]:
        f=tuple(profile[k] for k in ("n","period","mag"))
        times={r:statistics.median(records[f+(i,r)] for i in range(repeats)) for r in ("stc","cpp","manti")}
        assert times==profile["process_ns" if kind=="process" else "med_ns"]
        ratio=min(times["cpp"],times["manti"])/times["stc"]
        ratios.append(ratio);vs_manti.append(times["manti"]/times["stc"])
        wins+=ratio>1
        if kind=="clock":assert profile["ratio"]==ratio
    assert len(report["profiles"])==len(shapes)*2
    print(json.dumps(dict(kind=kind,samples=len(records),profiles=len(ratios),wins=wins,median=statistics.median(ratios),worst=min(ratios),best=max(ratios),manti_wins=sum(x>1 for x in vs_manti),fivefold=sum(x>=5 for x in ratios))))
