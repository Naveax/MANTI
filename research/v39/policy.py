import csv,json,statistics
from pathlib import Path
D=[{(int(r['bits']),int(r['n'])):{k:float(v) for k,v in r.items()} for r in csv.DictReader(open(f'strong{i}.csv'))} for i in range(1,4)]
rows=[]
for k in sorted(D[0]):
    b,n=k; v=[d[k] for d in D]; w=int(v[0]['width']); packed=int(v[0]['packed_total']); typed=int(v[0]['typed_total'])
    speed=[min(r['native_ns'],r['gmp_ns'],r['soa_ns'])/r['packed_ns'] for r in v]
    ref=min(('native','gmp','soa'),key=lambda m:statistics.median(r[m+'_ns'] for r in v))
    rows.append(dict(bits=b,n=n,width=w,packed_bytes=packed,typed_bytes=typed,speedups=speed,accepted=min(speed)>=1.05 and packed<=typed,reference=ref))
Path('policy.json').write_text(json.dumps(rows,indent=2))
print('accepted',sum(r['accepted'] for r in rows),'of',len(rows),'larger widths',sum(r['accepted'] and r['width']>r['bits']+1 for r in rows))
