import csv,json
seeds=(4602,4603,4604)
D=[{tuple(int(r[k]) for k in ('profile','n','mode','factor')):r for r in csv.DictReader(open(f'bench{s}.csv'))} for s in seeds]
profiles=[]
for p,n in sorted({k[:2] for k in D[0]}):
    keys=[k for k in D[0] if k[:2]==(p,n)]
    grid=min((k for k in keys if k[2]==4),key=lambda k:float(D[0][k]['us']))
    sweep=min((k for k in keys if k[2]<4),key=lambda k:float(D[0][k]['us']))
    ratios=[min(float(d[k]['us']) for k in keys if k[2]<4)/float(d[grid]['us']) for d in D]
    chosen=grid if min(ratios)>=1.05 else sweep
    profiles.append(dict(profile=p,n=n,mode=chosen[2],factor=chosen[3],grid_factor=grid[3],grid_ratio_min=min(ratios),grid_accepted=chosen==grid))
with open('policy46.json','w') as f:json.dump(profiles,f,indent=2)
with open('profiles46.hpp','w') as f:
    f.write('#pragma once\n#include <array>\n#include <cstddef>\nnamespace contact46 {\ninline constexpr std::array<std::array<size_t,4>,8> profiles46={{\n')
    for r in profiles:f.write('    {{%d,%d,%d,%d}},\n'%(r['profile'],r['n'],r['mode'],r['factor']))
    f.write('}};\n}\n')
print(json.dumps(profiles,indent=2))
