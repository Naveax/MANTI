import csv,json
from pathlib import Path

def read(path,keys):
    with open(path) as f: return {tuple(int(r[k]) for k in keys):float(r['ns']) for r in csv.DictReader(f)}
ks=['profile','shape','edits','threads','cutoff']; ds=[read(f,ks) for f in ['train.csv','holdout.csv','holdout2.csv']]; rows=[]
for p,s,k in sorted({x[:3] for x in ds[0]}):
    b=(p,s,k,0,0); a=min((x for x in ds[0] if x[:3]==b[:3]),key=ds[0].get); speeds=[d[b]/d[a] for d in ds]; accept=a[-2]>0 and min(speeds)>=1.05
    rows.append(dict(profile=p,shape=s,edits=k,threads=a[-2] if accept else 0,cutoff=a[-1] if accept else 0,accepted=accept,candidate=list(a[-2:]),speed=speeds,parallel_only=[d[(p,s,k,1,64)]/d[a] for d in ds]))
bs=[read(f,['min','width']) for f in ['bits_train.csv','bits_holdout.csv']]; opts={}
for b in range(65):
    # Select by training time for each allowed width cap; holdout must confirm gain.
    arr=[]
    for limit in range(b,65):
        w=min(range(b,limit+1),key=lambda w:bs[0][(b,w)]); speeds=[d[b,b]/d[b,w] for d in bs]; arr.append(w if min(speeds)>=1.05 else b)
    opts[b]=arr
Path('policy.json').write_text(json.dumps({'dag':rows,'width_choices':opts},indent=2))
with open('profile35.hpp','w') as f:
    f.write('#pragma once\n#include <stdexcept>\nnamespace u35 {\nstruct Policy {int threads;unsigned cutoff;};\ninline Policy profile(int p,int s,unsigned edits){\n')
    for r in rows:
        if r['accepted']: f.write(f'if(p=={r["profile"]}&&s=={r["shape"]}&&edits=={r["edits"]})return {{{r["threads"]},{r["cutoff"]}}};\n')
    f.write('return {0,0};}\ninline unsigned width_choice(unsigned b,unsigned cap){if(b>64||cap>64||cap<b)throw std::invalid_argument("width");static constexpr unsigned char w[65][65]={\n')
    for b,arr in opts.items():f.write('{'+','.join(map(str,[0]*b+arr))+'},\n')
    f.write('};return w[b][cap];}\n}\n')
print('Accepted',sum(r['accepted'] for r in rows),'width budgets improved',sum(w!=b for b,arr in opts.items() for w in arr),'width categories improved',sum(any(w!=b for w in arr) for b,arr in opts.items()))
