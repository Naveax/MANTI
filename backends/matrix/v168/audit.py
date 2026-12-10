import csv,math,statistics,json,sys
from collections import defaultdict
from itertools import product
PROFILES=set(product((16,64,128,256),range(24)))
ROUTES=set(range(29))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(lines):
    it=csv.reader(lines);require(next(it,None)==["n","profile","route","rep","ns","products","structured","sum_terms","residual_a","residual_b","hybrid","sparse_screen","direct_rebuild","input_writes","packed_isa","eligible"],"header")
    raw=defaultdict(dict);counts=defaultdict(dict);profiles=set();marker=False;available=None;eligibility={}
    for row in it:
        require(row and not marker,"record after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if row[0]=="ISA":
            require(available is None and not profiles and len(row)==2 and row[1] in ("0","1"),"ISA marker");available=int(row[1]);continue
        if row[0]=="PROFILE":
            require(available is not None,"missing ISA")
            require(len(row)==3,"profile width");p=tuple(map(int,row[1:]))
            require(p in PROFILES and p not in profiles,"profile");profiles.add(p);continue
        require(len(row)==16,"record width")
        p=tuple(map(int,row[:2]));r,i=map(int,row[2:4]);v=float(row[4]);c=int(row[5]);selected=int(row[6]);sums=int(row[7]);ra,rb,hybrid,sparse,direct,writes,isa,eligible=map(int,row[8:])
        require(p in profiles and r in ROUTES and 0<=i<9 and i not in raw[p,r] and math.isfinite(v) and v>0,"timing")
        n,profile=p
        require(0<=c<=2*n**3 and (r not in (0,1,2,6,13,14,17,18,21,22,25,26) or c==n**3),"products")
        if profile==0 and r in (3,4,5,7,8,9,10,11,12,15,16,19,20,23,24,27,28):require(c==0,"unchanged products")
        require(selected in (0,1) and 0<=sums<=2*n*n and (r in (8,9,10,11,12,15,16,19,20,23,24,27,28) or (selected==0 and sums==0)),"structured accounting")
        if r in (8,9,10,11) and profile in (0,5,7,8,9):require(selected==1 and c<=2*n*n,"structured route")
        if selected==0:require(sums==0,"fallback sums")
        require(hybrid in (0,1) and 0<=ra<=n*n and 0<=rb<=n*n,"residual accounting")
        require((r in (10,11,12,15,16,19,20,23,24,27,28) and hybrid==1 and selected==1) or (hybrid==0 and ra==rb==0),"residual route")
        if r in (10,11) and profile in (0,11,12):require(hybrid==1,"hybrid expected")
        if hybrid:require(c>=n*(ra+rb) and c<=n**3//2,"hybrid cost")
        require(sparse in (0,1) and direct in (0,1) and 0<=writes<=2*n*n,"screen accounting")
        require((r in (12,15,16,19,20,23,24,27,28) or (sparse==direct==writes==0)) and sparse+direct+hybrid<=1,"screen route")
        if sparse:require(selected==0 and c==writes*n and writes<=32,"sparse work")
        if direct:require(selected==0 and c==n**3 and writes==2*n*n,"direct rebuild")
        if not sparse and not direct:require(writes==0,"unexpected writes")
        if r in (12,15,16,19,20,23,24,27,28) and profile in (0,1,2,3):require(sparse==1,"sparse expected")
        if r in (12,15,16,19,20,23,24,27,28) and profile==16:require(sparse==0,"capacity exceeded")
        if r in (12,15,16,19,20,23,24,27,28) and profile in (5,7,8,9,11,12):require(hybrid==1 or sparse==1,"structured screen expected")
        require(eligible in (0,1) and eligibility.setdefault((p,i),eligible)==eligible,"eligibility")
        if profile in (18,20,21):require(eligible==0,"wide profile")
        if profile in (0,22,23):require(eligible==1,"narrow profile")
        if r==17 or (r==19 and direct):expected_isa=4 if eligible else 1
        elif r==18 or (r==20 and direct):expected_isa=(5 if available else 4) if eligible else (2 if available else 1)
        elif r==21 or (r==23 and direct):expected_isa=1
        elif r==22 or (r==24 and direct):expected_isa=3 if available else 1
        elif r in (25,26) or (r in (27,28) and direct):
            expected_isa=(5 if r in (25,27) else 6) if eligible and available else 4 if eligible else 3 if available else 1
        else:expected_isa=1 if r==13 or (r==15 and direct) else (2 if available else 1) if r==14 or (r==16 and direct) else 0
        require(isa==expected_isa,"ISA accounting")
        raw[p,r][i]=v;counts[p,r][i]=c
    require(marker and profiles==PROFILES,"incomplete profiles")
    require(set(raw)=={(p,r) for p in PROFILES for r in ROUTES} and all(set(x)==set(range(9)) for x in raw.values()),"missing timings")
    out=[]
    for p in sorted(PROFILES):
        v=[statistics.median(raw[p,r].values()) for r in sorted(ROUTES)]
        out.append(dict(profile=p,median_ns=v,products=[statistics.median(counts[p,r].values()) for r in sorted(ROUTES)],tile_full_best=min(v[0],v[1],v[6],v[13],v[14],v[17],v[18],v[21],v[22])/v[26],tile_full_matched=v[25]/v[26],v166_vs_v167=v[22]/v[18],screen_best=min(v[:25])/v[28],matched=v[27]/v[28]))
    return dict(samples=sum(map(len,raw.values())),avx2_available=available,results=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="",encoding="utf-8") as f:print(json.dumps(audit(f),allow_nan=False))
