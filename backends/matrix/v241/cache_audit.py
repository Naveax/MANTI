"""Strict same-run V240 three-wrapper audit, including route-specific ISA proof."""
import csv,itertools,json,statistics,sys
HEADER="m,k,n,mode,mag,route,calls,rep,ns,prep_ns,isa,payload,workspace,selected,checksum".split(",")
SHAPES=((128,128,128),(129,256,144),(16,16,16))
FIXTURES={sh+(mode,mag) for sh in SHAPES for mode in range(10 if sh[0]>=128 else 8) for mag in (63,1048576)}
CALLS=(0,1,4,16,64)
def reps(c):return range(9 if not c else 3)
def audit(stream,kind):
    if kind not in ("full","fast","cache","factor"):raise ValueError("kind")
    rd=csv.reader(stream)
    if next(rd,None)!=HEADER:raise ValueError("header")
    expected={f+(r,c,i) for f in FIXTURES for r in range(3) for c in CALLS for i in reps(c)}
    data={};checks={};selection={};end=False
    for row in rd:
        if end:raise ValueError("trailing")
        if row==["ALL_WRAPPER_PARITY_PASS"]:end=True;continue
        if len(row)!=len(HEADER):raise ValueError("width")
        v=tuple(map(int,row));k=v[:8];t,p,isa,payload,work,sel,ck=v[8:]
        if k not in expected or k in data or t<=0 or not 0<=p<=t or min(isa,payload,work)<0 or not 0<=ck<2**64 or sel not in (0,1) or (not k[-2] and p):raise ValueError("domain")
        route=k[-3];base=(131 if kind=="factor" else 125 if kind=="cache" else 119 if kind=="fast" else 113) if route==2 else 113
        if sel and (k[3]<8 or route==1 or not base<=isa<=base+5):raise ValueError("false admission or ISA")
        if not sel and 113<=isa<=136:raise ValueError("unreported candidate")
        if selection.setdefault(k[:-2],sel)!=sel:raise ValueError("unstable admission")
        if checks.setdefault(k[:5]+k[-2:],ck)!=ck:raise ValueError("checksum")
        data[k]=(t,p,isa,payload,work)
    if not end or data.keys()!=expected:raise ValueError("incomplete domain")
    profiles=[]
    for f in sorted(FIXTURES):
        for c in CALLS:
            med=lambda r,i:statistics.median(data[f+(r,c,j)][i] for j in reps(c))
            t=[med(r,0) for r in range(3)]
            profiles.append(dict(fixture=f,calls=c,selected=[bool(selection[f+(r,)]) for r in range(3)],median_ns=t,prep_ns=[med(r,1) for r in range(3)],payload_bytes=[med(r,3) for r in range(3)],workspace_bytes=[med(r,4) for r in range(3)],observed_isa=[sorted({data[f+(r,c,j)][2] for j in reps(c)}) for r in range(3)],speedup_vs_v239=t[1]/t[2],speedup_vs_original=t[0]/t[2],speedup_vs_strongest=min(t[:2])/t[2]))
    summary={}
    for c in CALLS:
        for label,sel in (("selected",True),("fallback",False)):
            subset=[p for p in profiles if p["calls"]==c and p["selected"][2]==sel]
            for control in ("v239","original","strongest"):
                v=[p["speedup_vs_"+control] for p in subset]
                summary[f"{c}_{label}_{control}"]=dict(median=statistics.median(v),wins=sum(x>1 for x in v),worst=min(v),best=max(v),profiles=len(v)) if v else dict(profiles=0)
    return dict(schema="manti.extended-wrapper-audit.v1",kind=kind,versions=["full240","v239",kind+"241"],samples=len(data),preflight_expected=len(FIXTURES)*3*64,profiles=profiles,summary=summary)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f,sys.argv[2]),allow_nan=False))
