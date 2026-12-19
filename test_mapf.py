import unittest
from itertools import product, permutations
from mapf import Grid
from experiment import cases, hv, igd


def exhaustive(a):
    # Enumerate individual paths, then test every pair, with no DP or pruning.
    def walk(p, goal):
        if p[-1] == goal:
            yield p
        elif len(p) <= a.T:
            for v in a.moves[p[-1]]:
                yield from walk(p+(v,), goal)
    scores = set()
    for pair in product(*(walk((s,), g) for s,g in zip(a.s,a.g))):
        try:
            scores.add(a.check(pair))
        except AssertionError:
            continue
    return {p for p in scores if not any(q != p and all(x <= y for x,y in zip(q,p))
                                         for q in scores)}


class Tests(unittest.TestCase):
    def test_reference(self):
        for s,g in product(permutations(range(4),2),repeat=2):
            a = Grid(['..','..'],s,g,3)
            ref = exhaustive(a)
            self.assertEqual(set(a.joint(True)),ref)
            self.assertEqual(set(a.joint()),{min(ref)[:1]} if ref else set())

    def test_conflicts(self):
        a = Grid(['...'],[0,2],[2,0],4)
        for pair in [((0,1,2),(2,1,0)), ((0,1,2),(2,2,1,0))]:
            self.assertRaises(AssertionError,a.check,pair)
        self.assertFalse(a.joint(True))

    def test_boundaries(self):
        for a in [Grid(['.#.'],[0],[2],6),Grid(['...'],[0],[2],1)]:
            self.assertFalse(a.joint())
            self.assertFalse(a.priority(True))
        self.assertEqual(set(Grid(['.'],[0],[0],0).joint(True)),{(0,0,0)})
        self.assertRaises(AssertionError,Grid(['..'],[0],[1],3).check,[(0,1,0,1)])

    def test_demo(self):
        examples = dict(cases())
        self.assertFalse(examples[39].priority(True))
        self.assertEqual(set(examples[39].joint(True)),{(5,15,2)})
        self.assertEqual(set(examples[150].joint(True)),{(3,7,2),(4,9,1)})
        self.assertEqual(hv([(3,7,2),(4,9,1)]),202)
        self.assertEqual(igd([(3,7,2)],[(3,7,2)]),0)
