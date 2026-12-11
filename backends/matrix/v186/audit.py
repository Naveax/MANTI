"""Audit all V185 routes plus V184 and V186 in the same randomized run."""
import csv,io,json,sys,math,statistics,runpy
from pathlib import Path

# The V185 audit imports V183's module named "audit". Importing V185 as
# "audit" would shadow that dependency and create a circular import.
# Execute the prior auditor under its own module namespace instead.
previous_audit=runpy.run_path(str(Path(__file__).resolve().parent.parent/"v185"/"audit.py"))["audit"]

def audit(lines):
    reader=csv.reader(lines); header=next(reader,None)
    if not header:raise ValueError("header")
    old=io.StringIO(); writer=csv.writer(old);writer.writerow(header)
    data={}; marker=False
    for row in reader:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:
            marker=True;writer.writerow(row);continue
        if len(row)!=60:raise ValueError("width")
        n,p,r,rep=map(int,row[:4]); ns=float(row[4]);key=(n,p,r,rep)
        if n not in (16,64,128,256) or not 0<=p<68 or not 0<=r<46 or not 0<=rep<9 or not math.isfinite(ns) or ns<=0 or key in data:raise ValueError("sample")
        data[key]=ns
        if r<42:writer.writerow(row)
        if r>=44 and int(row[15])!=(0 if r==45 and n**3<=32768 else 2*n*n):raise ValueError("fused scan")
    if not marker or len(data)!=4*68*46*9:raise ValueError("coverage")
    old.seek(0);previous_audit(old)
    profiles=[]
    for n in (16,64,128,256):
        for p in range(68):
            v=[statistics.median(data[n,p,r,k] for k in range(9)) for r in range(46)]
            profiles.append(dict(n=n,profile=p,median_ns=v,v184=v[43]/v[45],v185=v[41]/v[45],matched=v[44]/v[45],external=min(v[21:24])/v[45],strongest=min(v[:45])/v[45]))
    return dict(samples=len(data),profiles=profiles)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
