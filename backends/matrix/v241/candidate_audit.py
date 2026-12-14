import csv, itertools, json, statistics, sys
from pathlib import Path
def audit(path):
    lines=Path(path).read_text().splitlines()
    if not lines or lines[-1]!="ALL_V241_CANDIDATE_PARITY_PASS":
        raise ValueError("missing completion marker")
    fields="m,k,n,groups,density,style,mag,route,calls,rep,ns,prep_ns,isa,payload,workspace,checksum".split(",")
    rd=csv.DictReader(lines[:-1])
    if rd.fieldnames!=fields:
        raise ValueError("header")
    fixtures={shape+params for shape in ((128,128,128),(129,256,144),(133,512,160)) for params in itertools.product((3,7),(50,100),(0,1),(63,1048576))}
    calls=(0,1,4,16,64)
    expected={f+(r,c,i) for f in fixtures for r in range(4) for c in calls for i in range(9 if c==0 else 3)}
    data={}
    checks={}
    for row in rd:
        if None in row or any(row[x] is None for x in fields):
            raise ValueError("width")
        values=tuple(int(row[x]) for x in fields)
        key=values[:10]
        t,p,isa,rb,wb,ck=values[10:]
        if key not in expected or key in data or t<=0 or not 0<=p<=t or min(isa,rb,wb)<0 or not 0<=ck<2**64:
            raise ValueError("invalid record")
        if key[-2]==0 and p!=0:
            raise ValueError("warm prep")
        route=key[-3]
        base={0:113,2:125,3:131}.get(route)
        if base is not None and not base<=isa<=base+5:
            raise ValueError("wrong route receipt")
        if checks.setdefault(key[:-3]+key[-2:],ck)!=ck:
            raise ValueError("checksum mismatch")
        data[key]=(t,p,isa,rb,wb)
    if data.keys()!=expected:
        raise ValueError("incomplete domain")
    profiles=[]
    for f in sorted(fixtures):
        for c in calls:
            rep=range(9 if c==0 else 3)
            med=lambda r,i:statistics.median(data[f+(r,c,j)][i] for j in rep)
            profiles.append({"fixture":f,"calls":c,"median_ns":[med(r,0) for r in range(4)],"prep_ns":[med(r,1) for r in range(4)],"payload_bytes":[med(r,3) for r in range(4)],"workspace_bytes":[med(r,4) for r in range(4)]})
    def stats(v):
        return {"median":statistics.median(v),"wins":sum(x>1 for x in v),"profiles":len(v),"worst":min(v),"best":max(v)}
    summary={}
    for c in calls:
        ps=[p for p in profiles if p["calls"]==c]
        for r,name in ((2,"cache"),(3,"factor")):
            summary[f"{c}_{name}"]={
                "vs_v240":stats([p["median_ns"][0]/p["median_ns"][r] for p in ps]),
                "vs_v239":stats([p["median_ns"][1]/p["median_ns"][r] for p in ps]),
                "vs_strongest":stats([min(p["median_ns"][i] for i in range(4) if i!=r)/p["median_ns"][r] for p in ps]),
                "paired_prep_saved_ns":statistics.median(p["prep_ns"][0]-p["prep_ns"][r] for p in ps)}
    return {"schema":"manti.v241-candidates.v1","versions":["v240","v239","cache241","factor241"],"samples":len(data),"preflight_expected":len(fixtures)*4*64,"profiles":profiles,"summary":summary}
if __name__=="__main__":
    print(json.dumps(audit(sys.argv[1]),allow_nan=False))
