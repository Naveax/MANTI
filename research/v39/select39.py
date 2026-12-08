"""Offline dispatch guidance, not a native kernel or an automatic layout converter."""
import json
from pathlib import Path
P={(r['bits'],r['n']):r for r in json.loads(Path(__file__).with_name('policy.json').read_text())}
def choose(bits,n,budget,resident_width=None,profile_verified=False):
    if not isinstance(bits,int) or not isinstance(n,int) or not isinstance(budget,int) or bits<64 or n<0 or budget<0: raise ValueError('unsupported input')
    r=P.get((bits,n))
    if bits>255: return {'engine':'gmp_fallback_requires_budget_check'}
    typed=(2*((bits+63)//64)+(bits+64)//64)*n*8
    # Budget is total three array payload, excludes allocator/metadata and conversions.
    if profile_verified and r and r['accepted'] and resident_width==r['width'] and r['packed_bytes']<=budget:
        return {'engine':'packed','width':r['width']}
    if typed<=budget:
        return {'engine':r['reference'] if profile_verified and r else 'native','conversion_may_be_required':resident_width is not None}
    return {'engine':'no_validated_candidate_within_budget'}
if __name__=='__main__':
    checks=0
    for (b,n),r in P.items():
        assert choose(b,n,r['typed_bytes'],None,True)['engine']!='packed';checks+=1
        assert choose(b,n,r['typed_bytes'],r['width'],False)['engine']!='packed';checks+=1
        c=choose(b,n,r['typed_bytes'],r['width'],True);assert (c['engine']=='packed')==r['accepted'];checks+=1
        assert choose(b,n,0,r['width'],True)['engine']=='no_validated_candidate_within_budget';checks+=1
    assert choose(256,1027,1000000)['engine'].startswith('gmp');checks+=1
    print(json.dumps({'checks':checks,'mismatches':0}))
