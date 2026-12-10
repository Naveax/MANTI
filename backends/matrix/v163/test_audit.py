import unittest
from audit import audit,PROFILES,ROUTES
def fixture():
    rows=["n,profile,route,rep,ns,products,structured,sum_terms,residual_a,residual_b,hybrid"]
    for n,p in sorted(PROFILES):
        rows.append(f"PROFILE,{n},{p}")
        for r in sorted(ROUTES):
            for i in range(9):rows.append(f"{n},{p},{r},{i},100,{n**3 if r in (0,1,2,6) else 0},{int(r in (8,9,10) and p in (0,5,7,8,9,11,12))},0,0,0,{int(r==10 and p in (0,5,7,8,9,11,12))}")
    return rows+["ALL_PARITY_PASS"]
class Test(unittest.TestCase):
    def test_complete(self):self.assertEqual(audit(fixture())["samples"],5940)
    def test_reject(self):
        f=fixture()
        for bad in (f[:-1],f[:2]+f[3:],f[:3]+f[2:]):
            with self.assertRaises(ValueError):audit(bad)
if __name__=="__main__":unittest.main()
