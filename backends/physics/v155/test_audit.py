import unittest
from audit import audit,PROFILES,ROUTES
def fixture():
    rows=["n,spacing,dirty,motion,route,rep,ns"]
    for p in sorted(PROFILES):
        pre=",".join(map(str,p));rows.append("INIT,"+pre+",100")
        for r in ROUTES:
            for i in range(9):rows.append(f"{pre},{r},{i},100")
    return rows+["ALL_PARITY_PASS"]
class Test(unittest.TestCase):
    def test_complete(self):self.assertEqual(audit(fixture())["samples"],15120)
    def test_reject(self):
        f=fixture()
        for bad in (f[:-1],f[:2]+f[3:],f[:3]+f[2:]):
            with self.assertRaises(ValueError):audit(bad)
if __name__=="__main__":unittest.main()
