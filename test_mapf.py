"""Unit tests for the MAPF implementation used in MAPF_LR5_6.ipynb."""
import unittest

from mapf import Grid, at, dominates, insert


class TestHelpers(unittest.TestCase):
    def test_at_holds_last_position(self):
        self.assertEqual(at((1, 2), 5), 2)

    def test_dominance(self):
        self.assertTrue(dominates((1, 2), (1, 3)))
        self.assertFalse(dominates((2, 1), (1, 2)))

    def test_pareto_insert(self):
        front = {}
        insert(front, (2, 3), 'a')
        insert(front, (1, 4), 'b')
        insert(front, (2, 4), 'dominated')
        self.assertEqual(set(front), {(2, 3), (1, 4)})


class TestGrid(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(['....', '....', '....'], [0, 3], [3, 0], 7)

    def test_base_paths_are_valid(self):
        self.assertEqual(len(self.grid.base), 2)
        for path in self.grid.base:
            self.assertEqual(path[0] in self.grid.moves, True)

    def test_joint_exact_returns_valid_solution(self):
        result = self.grid.joint(multi=False)
        self.assertTrue(result)
        paths = next(iter(result.values()))
        self.assertEqual(self.grid.check(paths)[0], next(iter(result))[0])

    def test_multiobjective_front_is_valid(self):
        result = self.grid.joint(multi=True)
        self.assertTrue(result)
        for score, paths in result.items():
            self.assertEqual(self.grid.check(paths), score)

    def test_beam_width_validation(self):
        with self.assertRaises(ValueError):
            self.grid.joint(width=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
