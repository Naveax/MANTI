from bench import create,measure
from machine import fingerprint
import json,math
from pathlib import Path
P=Path(__file__).parent; j=json.loads((P/'bench.json').read_text());n=j['n'];rows=[];checks=0
for r in j['rows']:
 b,rounds,need=r['input_bits'],r['rounds'],r['min_safe_bits'];h=r['holdout']['resident']; w=h['width'];row={'input_bits':b,'rounds':rounds,'min_safe_bits':need,'selected_width':None,'speedup':1.0,'reason':'native was preferred in screening'}
 if w!='native':
  # Same lane count runs identical arithmetic kernel on same number of words.
  # Choose smallest safe width in equivalence class; do not overfit timing noise.
  k=64//w;w=max(need,64//(k+1)+1);assert 64//w==k
  native,cand,nb=create(b,rounds,n,20261209+b*43+rounds);meta,res,e2e=cand(w);checks+=3*n
  med,samples=measure({'native':native,'resident':res,'e2e':e2e},21,b*71+rounds)
  # Conservative repeated timing: speed improvement >=5% and 16/21 paired measurements.
  wins=sum(a*.95>v for a,v in zip(samples['native'],samples['resident']))
  accept=med['resident']<med['native']*.95 and wins>=16
  row.update(candidate_width=w,selected_width=w if accept else None,speedup=med['native']/med['resident'] if accept else 1.0,medians_ms=med,samples=samples,paired_wins=wins,reason='confirmed resident advantage' if accept else 'not reliably faster',packed_bytes=meta['bytes'],native_bytes=nb)
 rows.append(row)
(P/'profile.json').write_text(json.dumps({'n':n,'hardware':fingerprint(),'rows':rows,'comparisons':checks,'policy':'resident only; independent third seed; canonical width by lane count; >=5% median and 16/21 paired wins; otherwise native'},indent=2));print('screened',len(rows),'accepted',sum(r['selected_width'] is not None for r in rows),'checks',checks);print('best',[(r['input_bits'],r['rounds'],r['selected_width'],round(r['speedup'],3)) for r in sorted(rows,key=lambda r:-r['speedup'])[:10]])
