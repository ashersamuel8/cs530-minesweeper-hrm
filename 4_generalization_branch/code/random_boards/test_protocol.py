import collections
import random
import unittest
from unittest.mock import patch

from . import generator as gen
from . import protocol as p
from .acceptance import reference


class ProtocolTests(unittest.TestCase):
    def test_dimension_boundaries(self):
        for w,h,expected in [(5,40,"familiar"),(17,40,"interior"),(31,23,"interior"),
                              (41,40,"extrapolation"),(50,50,"extrapolation"),(17,45,None),(4,40,None)]:
            self.assertEqual(p.size_regime(w,h),expected)

    def test_exact_density_endpoints(self):
        for m,expected in [(5,"familiar"),(18,"familiar"),(19,"interior"),(20,"interior"),
                           (21,"familiar"),(26,"familiar"),(27,"extrapolation"),(30,"extrapolation"),(31,None)]:
            self.assertEqual(p.density_regime(m,100),expected)
        self.assertEqual(p.allowed_counts(25,"hard","interior"),(5,))

    def test_suite_allocation_and_proven_exclusions(self):
        suites = p.suite_definitions()
        self.assertEqual(len(suites),18)
        self.assertEqual(sum(s["masks"]*20 for s in suites),24000)
        by_shape = collections.Counter()
        for suite in suites:
            by_shape[suite["shape_regime"]] += suite["masks"]*20
            plan,exclusions = p.quota_plan(suite,1)
            self.assertEqual(sum(n for _,n in plan),suite["masks"])
            self.assertLessEqual(max(n for _,n in plan)-min(n for _,n in plan),1)
            if suite["density_regime"] == "interior":
                self.assertEqual({c[1] for c,n in plan},{"hard"})
                self.assertTrue(all(x["mode"] != "hard" for x in exclusions))
            if suite["density_regime"] == "extrapolation":
                self.assertEqual({c[1] for c,n in plan},{"extreme"})
        self.assertEqual(dict(by_shape),{"familiar":15200,"carving":8800})

    def test_dihedral_geometry_and_rectangle_placement_keys(self):
        mask = set(range(35))-{8,9,15}
        rotated = {(i%7)*5 + 4-i//7 for i in mask}
        self.assertEqual(p.canonical(7,5,mask),p.canonical(5,7,rotated))
        reflected = {i//7*7+6-i%7 for i in mask}
        self.assertEqual(p.canonical(7,5,mask),p.canonical(7,5,reflected))
        c = gen.explicit_configuration(7,5,5,mask)
        registry = p.Registry([p.geometry_key(c)])
        self.assertTrue(registry.contains_geometry(c))
        rectangle = gen.explicit_configuration(7,5,5)
        registry.geometry.add(p.geometry_key(rectangle))
        self.assertFalse(registry.contains_geometry(rectangle))
        self.assertNotEqual(p.board_key(rectangle,{"mines":[1,2]}),p.board_key(rectangle,{"mines":[1,3]}))

    def test_all_suite_memberships_and_generation_failure(self):
        rng = random.Random(987)
        registry = p.Registry()
        for suite in p.suite_definitions():
            method = "growth" if suite["shape_regime"] == "familiar" else "carving"
            mode = {"familiar":"medium","interior":"hard","extrapolation":"extreme"}[suite["density_regime"]]
            c,_ = p.sample_config(rng,suite,("small",mode,method),registry,suite["id"])
            p.check_config(c,suite)
            registry.add([c],[])
        suite = p.suite_definitions()[0]
        with patch.object(p,"MAX_ATTEMPTS",2), patch.object(gen,"make_mask",return_value=({0},5,5,"growth")):
            with self.assertRaisesRegex(RuntimeError,"Feasible category generation exhausted"):
                p.sample_config(rng,suite,("small","easy","growth"),registry,"bad")

    def test_reference_action_outcomes(self):
        c = gen.explicit_configuration(5,5,2,set(range(25))-{12})
        g = dict(mines=[1,24])
        self.assertEqual(reference(c,g,[1])[2],"mine_loss")
        self.assertEqual(reference(c,g,sorted(set(c["mask"])-{1,24}))[2],"win")
        with self.assertRaises(ValueError):
            reference(c,g,[12])


if __name__ == "__main__":
    unittest.main()
