import unittest
from audit import audit, HEADER, PROFILES, ROUTES

def fixture():
    lines=[",".join(HEADER)]
    for n,s,d in PROFILES:
        for r in ROUTES:
            for i in range(9):
                lines.append(f"{n},{s},{d},{r},{i},10,20,30")
    return lines+["ALL_PARITY_PASS"]

class AuditTest(unittest.TestCase):
    def test_complete(self):
        result=audit(fixture())
        self.assertEqual(result["samples"],2160)
        self.assertEqual(result["profiles"],24)
        self.assertEqual(result["results"][0]["indexed_vs_best_prior_total"],1)
        self.assertEqual(result["results"][0]["patched_vs_best_prior_total"],1)
    def test_rejections(self):
        base=fixture()
        wrong_total=base.copy();wrong_total[1]=wrong_total[1][:-2]+"31"
        nonfinite=base.copy();nonfinite[1]=nonfinite[1].replace(",10,20,30",",nan,20,30")
        unknown=base.copy();unknown[1]=unknown[1].replace(ROUTES[0],"unknown")
        for lines in (base[:-1],base[:1]+base[2:],base[:2]+base[1:],wrong_total,nonfinite,unknown,base+[base[1]]):
            with self.assertRaises(ValueError):
                audit(lines)
if __name__=="__main__":
    unittest.main()
