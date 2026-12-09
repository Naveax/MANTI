import unittest
from evidence import PROFILES, audit


def fixture():
    lines = []
    for p, n in PROFILES.items():
        for family, speed in [('classic', 2), ('manti', 1)]:
            lines.append(f'DECISION,{p},{n},{family},winner,selected,0,1,100000')
            lines.append(f'BLIND,{p},{n},{family},selected,100,{18*speed},{35*speed},36')
            lines.extend(f'RAW,{p},{n},{family},{i},{(i+1)*speed}' for i in range(36))
        lines.append(f'RATIO,{p},{n},2,2')
    return lines + ['ALL_PARITY_PASS']


class AuditTests(unittest.TestCase):
    def test_valid(self):
        r = audit(fixture())
        self.assertEqual(r['profiles'], 18)
        self.assertEqual(r['raw_samples'], 1296)
        self.assertEqual(r['at_least_10x'], 0)
        self.assertEqual(r['results'][0]['median_speedup'], 2)

    def test_reject_corruption(self):
        original = fixture()
        edits = [original[:-1], original[1:], original + [original[2]],
                 [s.replace('selected,100,36,70,36', 'other,100,36,70,36') for s in original],
                 [s.replace('selected,100,36,70,36', 'selected,100,37,70,36') for s in original],
                 [s.replace('winner,selected,0,1,100000', 'winner,selected,1,1,100000') for s in original],
                 [s.replace(',classic,0,2', ',classic,0,nan') if s.startswith('RAW,') else s for s in original],
                 [s.replace(',2,2', ',3,2') if s.startswith('RATIO,') else s for s in original]]
        for i, lines in enumerate(edits):
            with self.subTest(case=i), self.assertRaises(ValueError):
                audit(lines)


if __name__ == '__main__':
    unittest.main()
