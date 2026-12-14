"""Strict separate held-out grouping domain, with measured V235 control."""
import csv,json,statistics,sys
def audit(f):
    rd=csv.reader(f)
    if next(rd,None)!=["n","groups","pattern","mag","route","calls","rep","ns","prep_ns","isa","bytes_right","bytes_workspace"]:
        raise ValueError("group header")
    fixtures={(n,g,p,m) for n in (128,256) for g in (3,7) for p in (0,1) for m in (63,32767,1048576)}
    expected={(n,g,p,m,r,c,rep) for n,g,p,m in fixtures for r in (0,1) for c in (0,1,4,16,64) for rep in range(9 if c==0 else 3)}
    rows={};marker=False
    for row in rd:
        if marker:raise ValueError("trailing group data")
        if row==["ALL_GROUP_PARITY_PASS"]:marker=True;continue
        if len(row)!=12:raise ValueError("group row width")
        n,g,p,m,r,c,rep,t,prep,isa,rb,wb=map(int,row);key=(n,g,p,m,r,c,rep)
        if key not in expected or key in rows or t<=0 or not 0<=prep<=t or min(isa,rb,wb)<0 or (c==0 and prep!=0):raise ValueError("invalid group row")
        rows[key]=(t,prep,isa,rb,wb)
    if not marker or rows.keys()!=expected:raise ValueError("incomplete group domain")
    out=[]
    for n,g,p,m in sorted(fixtures):
        for c in (0,1,4,16,64):
            med=lambda r,i:statistics.median(rows[n,g,p,m,r,c,rep][i] for rep in range(9 if c==0 else 3))
            x,y=med(0,0),med(1,0)
            out.append(dict(n=n,groups=g,pattern=p,mag=m,calls=c,v236_ns=x,v235_ns=y,speedup=y/x,prep236_ns=med(0,1),prep235_ns=med(1,1),payload236=med(0,3),payload235=med(1,3),workspace236=med(0,4),workspace235=med(1,4)))
    return dict(samples=len(rows),preflight_expected=len(fixtures)*128,profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
