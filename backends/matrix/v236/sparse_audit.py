"""Strict independent sparse fixture domain; same-run V235 control only."""
import csv,json,statistics,sys
def audit(f):
    rd=csv.reader(f)
    if next(rd,None)!=["n","active","pattern","route","calls","rep","ns","prep_ns","isa","bytes_right","bytes_workspace"]:
        raise ValueError("sparse header")
    fixtures={(n,n*d//8+p,p) for n in (64,128,256) for d in (1,2,4) for p in (0,1) if n*d//8+p<=n//2}
    expected={(n,a,p,r,c,rep) for n,a,p in fixtures for r in (0,1) for c in (0,1,4,16,64) for rep in range(9 if c==0 else 3)}
    rows={};marker=False
    for row in rd:
        if marker:raise ValueError("trailing sparse rows")
        if row==["ALL_SPARSE_PARITY_PASS"]:marker=True;continue
        if len(row)!=11:raise ValueError("sparse row width")
        n,a,p,r,c,rep,t,prep,isa,rb,wb=map(int,row);key=(n,a,p,r,c,rep)
        if key not in expected or key in rows or t<=0 or not 0<=prep<=t or min(isa,rb,wb)<0 or (c==0 and prep!=0):raise ValueError("invalid sparse row")
        rows[key]=(t,prep,isa,rb,wb)
    if not marker or rows.keys()!=expected:raise ValueError("incomplete sparse domain")
    out=[]
    for n,a,p in sorted(fixtures):
        for c in (0,1,4,16,64):
            med=lambda r,i:statistics.median(rows[n,a,p,r,c,rep][i] for rep in range(9 if c==0 else 3))
            x,y=med(0,0),med(1,0)
            out.append(dict(n=n,active=a,pattern=p,calls=c,v236_ns=x,v235_ns=y,speedup=y/x,prep236_ns=med(0,1),prep234_ns=med(1,1),payload236=med(0,3),payload234=med(1,3),workspace236=med(0,4),workspace234=med(1,4)))
    return dict(samples=len(rows),preflight_expected=len(fixtures)*128,profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
