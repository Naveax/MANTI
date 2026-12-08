"""Run only after both physical GPU CSVs have completed successfully."""
import csv,json,math

def load(path):
 out={}
 with open(path) as f:
  for r in csv.DictReader(f):
   p=tuple(int(r[k]) for k in ('bits','logical_values','depth'))
   c=(r['format'],int(r['width']),int(r['block']),int(r['mode']))
   if c in out.setdefault(p,{}):raise ValueError('duplicate')
   for k in ('kernel_ms','full_transfer_ms'):
    if not math.isfinite(float(r[k])) or float(r[k])<=0:raise ValueError('invalid time')
   out[p][c]=r
 if len(out)!=66:raise ValueError('incomplete GPU benchmark')
 return out
train,hold=load('gpu_train.csv'),load('gpu_hold.csv')
if train.keys()!=hold.keys():raise ValueError('profile mismatch')
result={}
for field in ('kernel_ms','full_transfer_ms'):
 choices=[]
 for p,t in sorted(train.items()):
  h=hold[p]
  if t.keys()!=h.keys():raise ValueError('candidate mismatch')
  def best_native(rows):return min(float(r[field]) for c,r in rows.items() if c[0]=='native')
  base_t,base_h=best_native(t),best_native(h)
  budget=min(int(r['buffer_bytes']) for c,r in t.items() if c[0]=='native')
  eligible=[c for c,r in t.items() if c[0]=='packed' and int(r['buffer_bytes'])<=budget]
  if not eligible:continue
  c=min(eligible,key=lambda c:float(t[c][field])); ratios=[base_t/float(t[c][field]),base_h/float(h[c][field])]
  choices.append({'profile':p,'candidate':c,'ratios':ratios,'accepted':min(ratios)>=1.05})
 result[field]=choices
with open('gpu_policy.json','w') as f:json.dump(result,f,indent=2)
