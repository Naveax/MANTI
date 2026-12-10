import unittest
from audit import audit,PROFILES,ROUTES
def fixture(available=1):
    rows=["n,profile,route,rep,ns,products,structured,sum_terms,residual_a,residual_b,hybrid,sparse_screen,direct_rebuild,input_writes,packed_isa,eligible,lane_eligible,fit16",f"ISA,{available}"]
    for n,p in sorted(PROFILES):
        rows.append(f"PROFILE,{n},{p}")
        for r in sorted(ROUTES):
            structured=int(r in (8,9,10,11) and p in (0,5,7,8,9,11,12))
            hybrid=int(r in (10,11) and structured)
            sparse=int(r in (12,15,16,19,20,23,24,27,28,31,32,35,36,39,40,43,44) and p in (0,1,2,3))
            if r in (12,15,16,19,20,23,24,27,28,31,32,35,36,39,40,43,44) and p in (5,7,8,9,11,12):structured=hybrid=1
            eligible=int(p not in (18,20,21))
            lane=eligible
            if p==21:lane=int(n==16)
            if p>=24:
                mag=(4095,8191,16383,32767)[p-24]
                eligible=int(n*mag*mag<=2**31-1);lane=int(2*(n//16)*mag*mag<=2**31-1)
            isa=1 if r==13 else 1+available if r==14 else (4 if eligible else 1) if r==17 else (4+available if eligible else 1+available) if r==18 else 1 if r==21 else 1+2*available if r==22 else (4+(1 if r==25 else 2)*available if eligible else 1+2*available) if r in (25,26) else 0
            if r==29:isa=4+available if eligible else 1+2*available
            if r==30:isa=(7 if lane else 3) if available else 4 if eligible else 1
            fit=int(p not in (18,20))
            if r in (33,34):isa=(7 if lane else 8 if r==34 and fit else 3) if available else 4 if eligible else 1
            if r in (37,38):isa=(9 if fit and r==38 else 7 if lane else 8 if fit else 3) if available else 4 if eligible else 1
            if r in (41,42):isa=(10 if r==41 else 11) if available and fit else 3 if available else 4 if eligible else 1
            for i in range(9):rows.append(f"{n},{p},{r},{i},100,{n**3 if r in (0,1,2,6,13,14,17,18,21,22,25,26,29,30,33,34,37,38,41,42) else 0},{structured},0,0,0,{hybrid},{sparse},0,0,{isa},{eligible},{lane},{fit}")
    return rows+["ALL_PARITY_PASS"]
class Test(unittest.TestCase):
    def test_complete(self):
        for isa in (0,1):self.assertEqual(audit(fixture(isa))["samples"],45360)
    def test_reject(self):
        f=fixture()
        for bad in (f[:-1],f[:2]+f[3:],f[:3]+f[2:],f[:1]+f[2:]):
            with self.assertRaises(ValueError):audit(bad)
if __name__=="__main__":unittest.main()
