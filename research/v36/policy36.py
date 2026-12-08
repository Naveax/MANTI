import csv,json
from pathlib import Path
BASE=Path(__file__).parent
N=4099*16
keys=('profile','shape','edits')
def read(name,kind):
    rows={}
    with (BASE/(name+'.csv')).open() as f:
        for row in csv.DictReader(f):
            key=tuple(int(row[k]) for k in keys)
            mode=(kind if int(row['block']) else 'v35',int(row['block']),int(row['quantum']),int(row['threads']))
            val={k:float(row[k]) for k in ('ns','init_ns','bytes')}
            val['scratch']=int(row.get('scratch_bytes',0)); val['checks']=int(row['checks'])
            # Keep V35 observations per benchmark separate for conservative best reference.
            rows.setdefault(key,{})[mode]=val
    return rows
runs=[]
for label in ['train','holdout','holdout2']:
    a=read(label,'heap');b=read('level_'+label,'level')
    for key in a:
        for mode,v in b[key].items():
            if mode in a[key]:
                a[key][mode]=min((a[key][mode],v),key=lambda x:x['ns'])
            else:a[key][mode]=v
    runs.append(a)
def baseline(r):return min(v['ns'] for m,v in r.items() if m[0]=='v35')
def select(rows,cap,slowdown):
    good=[(m,v) for m,v in rows.items() if v['bytes']+v['scratch']<=cap and v['ns']<=baseline(rows)*slowdown]
    return min(good,key=lambda p:(p[1]['ns'],p[1]['bytes']+p[1]['scratch'],p[0]))[0] if good else None
profiles=[]
for k,rows in runs[0].items():
    entry={'key':k,'policies':{}}
    for name,cap,limit in [('speed',N,1.0),('75pct_3x',int(N*.75),3.0),('50pct_5x',N//2,5.0),('25pct_10x',N//4,10.0)]:
        m=select(rows,cap,limit)
        # Validate fixed training choice; no substitute using holdout ranking.
        checks=[]
        if m:
            for run in runs:
                v=run[k][m];checks.append({'ns':v['ns'],'base_ns':baseline(run[k]),'bytes':v['bytes'],'scratch':v['scratch'],'speedup':baseline(run[k])/v['ns'],'memory_ratio':N/(v['bytes']+v['scratch'])})
        accepted=bool(m and all(c['bytes']+c['scratch']<=cap and c['speedup']>=1/limit for c in checks))
        # speed mode requires real advantage before recommending packed
        if name=='speed' and m and m[0]!='v35':accepted=accepted and all(c['speedup']>=1.05 for c in checks)
        entry['policies'][name]={'candidate':m,'accepted':accepted,'cap':cap,'max_slowdown':limit,'runs':checks}
    profiles.append(entry)
(BASE/'policy36.json').write_text(json.dumps(profiles,indent=2))
for name in profiles[0]['policies']:
    ps=[x['policies'][name] for x in profiles];ok=[x for x in ps if x['accepted']]; packed=[x for x in ok if x['candidate'][0]!='v35'];print(name,'accepted',len(ok),'packed',len(packed),'best conservative memory',max((min(c['memory_ratio'] for c in x['runs']) for x in packed),default=0),'best conservative speed',max((min(c['speedup'] for c in x['runs']) for x in packed),default=0))
