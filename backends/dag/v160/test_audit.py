import unittest
from audit import audit,PROFILES,ROUTES
def fixture():
    rows=["n,kind,profile,route,rep,us,native,gmp,reduced"]
    for k in range(3):
        rows.append(f"OPS,{k},10,12,2,3,4,5,3,4,4,5,12,16")
        for p in sorted(x for x in PROFILES if x[1]==k):
            for r in sorted(ROUTES):
                for i in range(9):
                    rows.append(",".join(map(str,(*p,r,i,100,p[0] if r>=10 else 0,0,0))))
    return rows+["ALL_PARITY_PASS"]
class Test(unittest.TestCase):
    def test_complete(self):self.assertEqual(audit(fixture())["samples"],3888)
    def test_reject(self):
        f=fixture()
        for bad in (f[:-1],f[:2]+f[3:],f[:3]+f[2:]):
            with self.assertRaises(ValueError):audit(bad)
if __name__=="__main__":unittest.main()
