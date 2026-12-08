import hashlib,platform
from pathlib import Path
def fingerprint():
 p=Path('/proc/cpuinfo');info={}
 if p.exists():
  for line in p.read_text().split('\n\n')[0].splitlines():
   if ':' in line:
    a,b=line.split(':',1);info[a.strip()]=b.strip()
 return {'arch':platform.machine(),'system':platform.system(),'model':info.get('model name',platform.processor()),'flags':sorted(info.get('flags','').split()),'binary_sha256':hashlib.sha256((Path(__file__).parent/'libruntime.so').read_bytes()).hexdigest()}
