"""Versioned structured benchmark schema. One registry for domain, routes and labels.

No sampled records, missing rows, duplicated keys, invalid ISA, stale labels,
or estimated speedups qualify. Version identifiers are explicit integers.
"""
import csv,itertools,json,statistics,sys
CALLS=(0,1,4,16,64)
def repeats(c):return range(9 if c==0 else 3)
def domain(kind):
    if kind=="sparse":
        return ("n","active","pattern"),{(n,n*d//8+p,p) for n in (64,128,256) for d in (1,2,4) for p in (0,1) if n*d//8+p<=n//2},"ALL_SPARSE_PARITY_PASS"
    if kind=="group":
        return ("n","groups","pattern","mag"),set(itertools.product((128,256),(3,7),(0,1),(63,32767,1048576))),"ALL_GROUP_PARITY_PASS"
    if kind=="signed":
        return ("n","groups","pattern","mag","cancel"),set(itertools.product((128,256),(3,7),(0,1),(63,32767,1048576),(0,1))),"ALL_SIGNED_PARITY_PASS"
    raise ValueError("unknown domain")
def audit(f,kind,versions):
    if len(versions)<2 or any(type(v) is not int or v<=0 for v in versions) or len(set(versions))!=len(versions):
        raise ValueError("invalid route registry")
    names,fixtures,terminal=domain(kind)
    rd=csv.reader(f)
    header=[*names,"route","calls","rep","ns","prep_ns","isa","bytes_right","bytes_workspace"]
    if next(rd,None)!=header:raise ValueError("header")
    expected={(*fixture,r,c,rep) for fixture in fixtures for r in range(len(versions)) for c in CALLS for rep in repeats(c)}
    rows={};marker=False
    for row in rd:
        if marker:raise ValueError("trailing rows")
        if row==[terminal]:marker=True;continue
        if len(row)!=len(header):raise ValueError("row width")
        values=tuple(map(int,row));key=values[:-5];t,prep,isa,rb,wb=values[-5:]
        if key not in expected or key in rows or t<=0 or not 0<=prep<=t or min(isa,rb,wb)<0 or (key[-2]==0 and prep!=0):raise ValueError("invalid row")
        rows[key]=(t,prep,isa,rb,wb)
    if not marker or rows.keys()!=expected:raise ValueError("incomplete domain")
    profiles=[]
    for fixture in sorted(fixtures):
        for c in CALLS:
            med=lambda r,i:statistics.median(rows[(*fixture,r,c,rep)][i] for rep in repeats(c))
            m=[med(r,0) for r in range(len(versions))]
            out=dict(zip(names,fixture));out["calls"]=c
            out["median_ns"]=dict((str(v),m[r]) for r,v in enumerate(versions))
            out["speedup_vs"]=dict((str(v),m[r]/m[0]) for r,v in enumerate(versions) if r)
            out["strongest_control_version"]=versions[min(range(1,len(versions)),key=m.__getitem__)]
            out["speedup_vs_strongest"]=min(m[1:])/m[0]
            for label,i in (("prep_ns",1),("payload_bytes",3),("workspace_bytes",4)):
                out[label]=dict((str(v),med(r,i)) for r,v in enumerate(versions))
            out["observed_isa"]=dict((str(v),sorted({rows[(*fixture,r,c,rep)][2] for rep in repeats(c)})) for r,v in enumerate(versions))
            profiles.append(out)
    return dict(schema="manti.structured-audit.v1",domain=kind,route_versions=list(versions),samples=len(rows),preflight_expected=len(fixtures)*64*len(versions),profiles=profiles)
def main(kind,versions):
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f,kind,versions),allow_nan=False))
