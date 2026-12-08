import csv,json
from pathlib import Path
D=[{(int(r['bits']),int(r['width'])):{k:float(v) for k,v in r.items()} for r in csv.DictReader(open(f+'.csv'))} for f in ['train','holdout','holdout2']]
rows=[]
for b in range(64,256):
    a=(b+63)//64;o=(b+64)//64
    ks=[(b,w) for w in range(b+1,257) if 3*D[0][b,w]['packed_bytes'] <= (2*a+o)*1027*8]
    fastest=min(D[0][k]['packed_ns'] for k in ks)
    k=min((k for k in ks if D[0][k]['packed_ns']<=1.03*fastest),key=lambda k:k[1])
    speed=[min(d[k]['native_ns'],d[k]['gmp_ns'])/d[k]['packed_ns'] for d in D]
    rows.append({'bits':b,'width':k[1],'initial_speedups':speed,'accepted_initial':min(speed)>=1.05})
Path('selected.csv').write_text(''.join(f"{r['bits']},{r['width']}\n" for r in rows));Path('initial.json').write_text(json.dumps(rows,indent=2))
