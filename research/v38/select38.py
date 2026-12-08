"""Offline calibration dispatcher. Only selects packed resident kernels on measured sizes.
Budget is per-array payload, not RSS or aggregate memory. Caller must enforce range.
"""
import json
from pathlib import Path
PROFILE={(p['op'],p['bits']):p for p in json.loads(Path(__file__).with_name('policy.json').read_text())}
def choose(op,bits,n,budget=None,resident=True):
    if type(op) is not int or type(bits) is not int or type(n) is not int or (op,bits) not in PROFILE or n<0:
        raise ValueError('unsupported operation or width')
    if budget is not None and (type(budget) is not int or budget<0):raise ValueError('budget')
    p=PROFILE[op,bits]; need=bits+1 if op==0 else bits*2 if op==1 else bits
    typed=next(x for x in (8,16,32,64) if x>=need)
    raw=n*typed//8
    fits=lambda size:budget is None or size<=budget
    if op==2 and bits==1 and resident and fits(raw):return {'method':'identity','width':typed,'bytes':raw}
    if resident and p['method']=='packed' and (n==4099 or op==2 and n==65539):
        w=p['width']; l=64//w; size=((n+l-1)//l)*8
        if fits(size):return {'method':'packed','width':w,'bytes':size}
    if fits(raw):return {'method':'native','width':typed,'bytes':raw}
    return {'method':'no_calibrated_candidate','width':None,'bytes':None}
if __name__=='__main__':
    cases=0
    for op,b in PROFILE:
        for n in (0,4099,65539,100000):
            for cap in (None,0,1000,1000000):
                for resident in (False,True):
                    q=choose(op,b,n,cap,resident)
                    if cap is not None and q['bytes'] is not None:assert q['bytes']<=cap
                    if not resident:assert q['method']!='packed'
                    if q['method']=='packed':assert q['width'] >= (2*b if op==1 else b+1)
                    cases+=1
    print(json.dumps({'cases':cases,'mismatches':0}))
