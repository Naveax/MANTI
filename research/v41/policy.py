import csv,json
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).parent

def records(prefix,seeds):
    grouped=defaultdict(list)
    for seed in seeds:
        with (ROOT/f'{prefix}{seed}.csv').open() as f:
            for raw in csv.DictReader(f):
                r={k:float(v) for k,v in raw.items()}
                key=tuple(int(r[k]) for k in ('bits','width','div','n'))
                r['speed']=min(r[k] for k in ('native_ns','gmp_ns','soa_ns'))/r['packed_ns']
                grouped[key].append(r)
    assert all(len(v)==len(seeds) for v in grouped.values())
    return grouped

def choose():
    result={}
    for prefix,seeds in [('hold',[4121,4122,4123]),('compact',[4124,4125,4126])]:
        for (b,w,d,n),rs in records(prefix,seeds).items():
            if prefix=='hold' and d: continue
            gain=min(r['speed'] for r in rs)
            if gain<1.05 or rs[0]['packed_bytes']>rs[0]['typed_bytes']: continue
            key=(b,d,n)
            candidate=dict(bits=b,width=w,div=d,n=n,gain=gain,bytes=int(rs[0]['packed_bytes']),native_bytes=int(rs[0]['typed_bytes']),compact=bool(d))
            if key not in result or (gain,-w)>(result[key]['gain'],-result[key]['width']):result[key]=candidate
    return result

def save_candidates():
    r=choose()
    with (ROOT/'frozen.txt').open('w') as f:
        for k,v in sorted(r.items()):f.write(f"{v['bits']} {v['width']} {v['div']} {v['n']}\n")

def final():
    r=choose(); checked=records('final',[4127]); out={}
    assert len(checked)==len(r)
    for (b,w,d,n),rs in checked.items():
        v=r[b,d,n]; assert v['width']==w
        v['gain']=min(v['gain'],rs[0]['speed'])
        if v['gain']>=1.05 and rs[0]['packed_bytes']<=rs[0]['typed_bytes']:out[f'{b}:{d}:{n}']=v
    (ROOT/'policy.json').write_text(json.dumps(out,indent=2))
    return out

def dispatch(bits,div,n,budget,resident,policy):
    if not isinstance(bits,int) or bits<0 or n<0 or budget<0 or div not in (0,1):raise ValueError('invalid request')
    if bits==0 or n==0:return {'method':'constant'}
    a=(bits+63)//64; o=(max(0,bits-7)+63)//64 if div else (bits+2+63)//64
    fallback={'method':'native','bytes':n*(a+o)*8}
    v=policy.get(f'{bits}:{div}:{n}')
    if resident and v and v['bytes']<=budget:return {'method':'packed','width':v['width'],'bytes':v['bytes'],'compact':v['compact']}
    if fallback['bytes']>budget:return {'method':'budget_review','bytes':fallback['bytes']}
    return fallback

if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='freeze':save_candidates()
    else:
        p=final();checks=0
        for v in p.values():
            for resident in (False,True):
                for budget in (0,v['bytes']-1,v['bytes'],v['native_bytes']):
                    x=dispatch(v['bits'],v['div'],v['n'],budget,resident,p)
                    assert (x['method']=='packed')==(resident and budget>=v['bytes'])
                    if x['method']=='packed':assert x['width']>=v['bits']+(0 if v['div'] else 2)
                    checks+=1
        print(json.dumps({'accepted':len(p),'selector_checks':checks}))
