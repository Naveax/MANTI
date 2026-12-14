import csv,itertools,json,statistics,sys
path,kind=sys.argv[1:3]
wrapper=kind=="wrapper"
versions={"weighted":["weighted","v239"],"segmented":["weighted","v239","segmented"],"hybrid":["weighted","v239","hybrid"],"wrapper":["v240","v239"]}[kind]
fields=("m,k,n,mode,mag" if wrapper else "m,k,n,groups,density,style,mag").split(",")
header=fields+("route,calls,rep,ns,prep_ns,isa,payload,workspace,selected,checksum" if wrapper else "route,calls,rep,ns,prep_ns,isa,payload,workspace,checksum").split(",")
shapes=((128,128,128),(129,256,144))
fixtures=({sh+(mode,mag) for sh in shapes+((16,16,16),) for mode in range(10 if sh[0]>=128 else 8) for mag in (63,1048576)} if wrapper else {sh+v for sh in shapes for v in itertools.product((3,7),(50,100),(0,1),(63,1048576))})
calls=(0,1,4,16,64)
def reps(c):return range(9 if not c else 3)
expected={f+(r,c,i) for f in fixtures for r in range(len(versions)) for c in calls for i in reps(c)}
data={};checks={};selection={};end=False
with open(path,newline="") as f:
 rd=csv.reader(f)
 if next(rd,None)!=header:raise ValueError("header")
 for row in rd:
  if end:raise ValueError("trailing data")
  if row==["ALL_WRAPPER_PARITY_PASS" if wrapper else "ALL_RATIO_PARITY_PASS"]:end=True;continue
  if len(row)!=len(header):raise ValueError("row width")
  v=tuple(map(int,row));k=v[:len(fields)+3];t,p,isa,payload,work=v[len(k):len(k)+5];ck=v[-1]
  if k not in expected or k in data or t<=0 or not 0<=p<=t or min(isa,payload,work)<0 or not 0<=ck<2**64 or (not k[-2] and p):raise ValueError("domain")
  if wrapper:
   sel=v[-2]
   if sel not in (0,1) or (sel and (k[3]<8 or k[-3]!=0 or not 113<=isa<=118)) or (not sel and 113<=isa<=118):raise ValueError("selection or ISA")
   if selection.setdefault(k[:-2],sel)!=sel:raise ValueError("unstable admission")
  else:
   engine=versions[k[-3]]
   if engine!="v239":
    base={"weighted":101,"segmented":107,"hybrid":113}[engine]
    if not base<=isa<=base+5:raise ValueError("candidate ISA")
  if checks.setdefault(k[:-3]+k[-2:],ck)!=ck:raise ValueError("checksum")
  data[k]=(t,p,isa,payload,work)
if not end or data.keys()!=expected:raise ValueError("incomplete domain")
profiles=[]
for f in sorted(fixtures):
 for c in calls:
  med=lambda r,i:statistics.median(data[f+(r,c,j)][i] for j in reps(c))
  t=[med(r,0) for r in range(len(versions))]
  profiles.append(dict(fixture=f,calls=c,selected=bool(selection.get(f+(0,),0)),median_ns=t,prep_ns=[med(r,1) for r in range(len(versions))],payload_bytes=[med(r,3) for r in range(len(versions))],workspace_bytes=[med(r,4) for r in range(len(versions))],observed_isa=[sorted({data[f+(r,c,j)][2] for j in reps(c)}) for r in range(len(versions))],speedup_vs_v239=[t[1]/x for x in t],speedup_vs_strongest_other=[min(t[j] for j in range(len(t)) if j!=r)/x for r,x in enumerate(t)]))
summary={}
for c in calls:
 for r,name in enumerate(versions):
  for label,sel in ([("selected",True),("fallback",False)] if wrapper else [("all",None)]):
   v=[p["speedup_vs_v239"][r] for p in profiles if p["calls"]==c and (sel is None or p["selected"]==sel)]
   summary[f"{c}_{name}_{label}"]=dict(median=statistics.median(v),wins=sum(x>1 for x in v),worst=min(v),best=max(v),profiles=len(v)) if v else dict(profiles=0)
print(json.dumps(dict(schema="manti.ratio-audit.v1",versions=versions,samples=len(data),preflight_expected=len(fixtures)*len(versions)*64,profiles=profiles,summary=summary),allow_nan=False))
