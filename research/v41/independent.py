import random, subprocess, json
from pathlib import Path
r=random.Random(4138); cases=[]; expected=[]
for b in list(range(1,1025))+[2048,4096,16384,65536,1048576]:
    x=r.getrandbits(b)*r.choice([-1,1]);y=r.getrandbits(b)*r.choice([-1,1]);
    for d in (0,1):
        cases.append(f'{d} {x:x} {y:x}\n'); expected.append('ZERO' if d and not y else format((abs(x)//abs(y)*(-1 if (x<0)!=(y<0) else 1)) if d else x*y,'x'))
res=subprocess.run([str(Path(__file__).resolve().parent/'signed_cli')],input=''.join(cases),text=True,capture_output=True,check=True).stdout.splitlines();assert res==expected
print(json.dumps({'cases':len(cases),'zero_divisors':expected.count('ZERO'),'mismatches':0}))
