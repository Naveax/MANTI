"""Audit V184 through the unchanged V183 contract, then compare all 42 routes."""
import csv,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"v183"))
from audit import audit as previous_audit

def audit(lines):
    reader=csv.reader(lines)
    header=next(reader,None)
    if not header or header[-2:]!=["packed_a","packed_b"]:raise ValueError("packing header")
    old=io.StringIO();new=io.StringIO()
    ow=csv.writer(old);nw=csv.writer(new)
    ow.writerow(header[:-2]);nw.writerow(header[:-2])
    count=0;marker=False
    for row in reader:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:
            marker=True;ow.writerow(row);nw.writerow(row);continue
        if len(row)!=62:raise ValueError("width")
        r=int(row[2]);pa,pb=map(int,row[-2:])
        if not 0<=r<42:raise ValueError("route")
        if r<40:
            if pa or pb:raise ValueError("legacy packing")
            ow.writerow(row[:-2])
        if r<38:nw.writerow(row[:-2])
        if r>=40:
            cm,cr,cc=map(int,row[50:53]);active=int(row[13])
            if cm:
                if pa!=cr*active or pb!=cc*active:raise ValueError("final-only packing")
            elif pa or pb:raise ValueError("packing on bypass")
            row[2]=str(r-2);nw.writerow(row[:-2])
        count+=1
    if not marker or count!=4*68*42*9:raise ValueError("coverage")
    old.seek(0);new.seek(0)
    a=previous_audit(old);b=previous_audit(new)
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
