import csv,json,sys
from pathlib import Path
keys=('profile','points','depth','update')
def load(seed,prefix='bench'):
 return {tuple(int(r[k]) for k in keys):r for r in csv.DictReader(open(f'{prefix}{seed}.csv'))}
D=[load(s) for s in (4402,4403,4404)]
def ratio(r):return min(float(r['unfused_ns']),float(r['fused_ns']))/float(r['hybrid_ns'])
shapes=sorted({k[:3] for k in D[0]})
accepted=[k for k in shapes if all(ratio(x[k+(u,)])>=1.05 for x in D for u in range(3)) and k[0]<2]
if '--final' in sys.argv:
 E=[load(s,'public') for s in (4411,4412)]
 accepted=[k for k in accepted if all(ratio(x[k+(u,)])>=1.05 for x in E for u in range(3))]
Path('profiles44.hpp').write_text('#pragma once\n#include <array>\nnamespace u44 {\ninline constexpr std::array<std::array<unsigned,3>,'+str(len(accepted))+'> profiles44={{'+','.join('{{'+','.join(map(str,k))+'}}' for k in accepted)+'}};\n}\n')
print('accepted',accepted)
Path('policy44.json').write_text(json.dumps({'accepted':accepted,'threshold':1.05,'training_seeds':[4402,4403,4404],'public_seeds':[4411,4412] if '--final' in sys.argv else []},indent=2))
