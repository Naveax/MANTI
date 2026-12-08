import hashlib,platform,sys,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
def fingerprint():
 info={}
 q=Path('/proc/cpuinfo')
 if q.exists():
  for s in q.read_text().split('\n\n')[0].splitlines():
   if ':' in s:
    k,v=s.split(':',1);info[k.strip()]=v.strip()
 return dict(arch=platform.machine(),system=platform.system(),model=info.get('model name',platform.processor()),flags=sorted(info.get('flags','').split()),python=sys.version,numpy=np.__version__,hashes={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('libpacked.so','wide.py','bench.py','selector.py')})
