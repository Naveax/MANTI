import json
from pathlib import Path
from bench import case,N
import wide
from machine import fingerprint
small=json.loads(Path('bench.json').read_text());big=json.loads(Path('wide.json').read_text());sr=[];wr=[];checks=0
for row in small['rows']:
 if row['selected']:
  b,r=row['b'],row['r'];d,c=case(b,r,88991+b,[row['selected']['w']],21);checks+=c;d=d[0]
  sr.append(dict(b=b,r=r,selected=d if d['packed_ns']<=.95*d['native_ns'] and d['wins']>=16 else None,retest=d))
for row in big['rows']:
 bits=row['bits'];z=dict(bits=bits,resident=None,end_to_end=None)
 for name in ('resident','end_to_end'):
  old=row[name]
  if old:
   d=wide.trial(bits,old['w'],old['k'],11999+bits,21);checks+=2*wide.N
   accept=d['ns']<=.95*d['base'] and d['wins']>=16 if name=='resident' else d['e2e']<=.95*d['base'] and d['e2e_wins']>=16
   z[name]=d if accept else None;z[name+'_retest']=d
 wr.append(z)
Path('profile.json').write_text(json.dumps(dict(hardware=fingerprint(),small_n=N,wide_n=wide.N,small=sr,wide=wr,comparisons=checks),indent=2))
print('confirmed',sum(bool(x['selected']) for x in sr),sum(bool(x['resident']) for x in wr),sum(bool(x['end_to_end']) for x in wr),'comparisons',checks)
