import json
p=json.load(open('policy_final.json'))
with open('profiles42.hpp','w') as f:
 f.write('#pragma once\n#include <cstddef>\nnamespace u42 { struct Profile { unsigned b; size_t n; unsigned d,w; int mode; size_t bytes; };\n')
 for name,k in [('narrow_profiles','resident'),('wide_profiles','wide_resident')]:
  f.write(f'inline constexpr Profile {name}[]={{\n')
  for r in p[k]:
   if r['strong_accepted']:f.write('{'+','.join(map(str,(r['b'],r['n'],r['depth'],r['width'],int(r['mode']) if k=='resident' else 0,r['packed_bytes'])))+'},\n')
  f.write('};\n')
 f.write('}\n')
