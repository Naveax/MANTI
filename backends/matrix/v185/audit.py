"""Compare V185 against all 40 V183 market routes, preserving prior audit."""
import csv,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"v183"))
from audit import audit as previous_audit
def audit(lines):
    reader=csv.reader(lines);header=next(reader,None)
    if not header:raise ValueError("header")
    old,new=io.StringIO(),io.StringIO()
    ow,nw=csv.writer(old),csv.writer(new)
    ow.writerow(header);nw.writerow(header)
    count=0;marker=False
    for row in reader:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:
            marker=True;ow.writerow(row);nw.writerow(row);continue
        if len(row)!=60:raise ValueError("width")
        n,p,r,rep=map(int,row[:4])
        if not 0<=r<42:raise ValueError("route")
        if r<40:ow.writerow(row)
        if r<38:nw.writerow(row)
        if r>=40:
            expected=0 if r==41 and n**3<=32768 else 2*n*n
            if int(row[15])!=expected:raise ValueError("fused scan accounting")
            row[2]=str(r-2);nw.writerow(row)
        count+=1
    if not marker or count!=4*68*42*9:raise ValueError("coverage")
    old.seek(0);new.seek(0)
    a,b=previous_audit(old),previous_audit(new)
    out=[]
    for x,y in zip(a["profiles"],b["profiles"]):
        if (x["n"],x["profile"])!=(y["n"],y["profile"]):raise ValueError("profile")
        v=x["median_ns"]+y["median_ns"][38:]
        out.append(dict(n=x["n"],profile=x["profile"],median_ns=v,
                        v183=v[39]/v[41],matched=v[40]/v[41],
                        external=min(v[21:24])/v[41],strongest=min(v[:41])/v[41]))
    return dict(samples=count,profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
