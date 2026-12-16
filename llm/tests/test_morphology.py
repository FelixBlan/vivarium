import unittest

from llm.jsonio import ValidationFailed
from llm.morphology import DEFAULT_LIMITS, count_parts, genome_to_plan, plan_to_genome

PLAN = {
    "rhythm_hz": 9,  # hors bornes : doit être ramené
    "torso": [{"length": 0.4, "radius": 0.12, "flex": 0.2}],
    "limbs": [
        {"type": "leg_pair", "segment": 0, "position": 0.5, "links": [{"length": 0.3, "radius": 0.06, "swing": 0.6}]},
        {"type": "tail", "segment": 0, "position": -1, "links": [{"length": 2.0, "radius": 0.06}]},
    ],
}


class TestMorphology(unittest.TestCase):
    def test_plan_to_genome_clamps(self):
        g, warnings = plan_to_genome(PLAN, DEFAULT_LIMITS)
        self.assertEqual(g["freq"], DEFAULT_LIMITS["freq"][1])
        self.assertEqual(g["limbs"][1]["links"][0]["len"], DEFAULT_LIMITS["limbLen"][1])
        self.assertTrue(g["limbs"][0]["mirror"])
        self.assertFalse(g["limbs"][1]["mirror"])
        self.assertTrue(any("rhythm_hz" in w for w in warnings))
        self.assertEqual(count_parts(PLAN), 1 + 2 + 1)

    def test_structural_errors(self):
        bad = {"torso": [], "limbs": [{"type": "aile", "segment": 3, "links": []}]}
        with self.assertRaises(ValidationFailed) as ctx:
            plan_to_genome(bad)
        text = " ".join(ctx.exception.errors)
        self.assertIn("torso", text)
        self.assertIn("aile", text)

    def test_too_many_parts(self):
        link = {"length": 0.3, "radius": 0.05}
        plan = {"torso": [{"length": 0.4, "radius": 0.1}] * 3,
                "limbs": [{"type": "leg_pair", "segment": 0, "links": [link] * 3}] * 4}
        with self.assertRaises(ValidationFailed):
            plan_to_genome(plan)

    def test_roundtrip_structure(self):
        g, _ = plan_to_genome(PLAN)
        g2, _ = plan_to_genome(genome_to_plan(g))
        self.assertEqual(len(g2["limbs"]), len(g["limbs"]))
        self.assertEqual([l["mirror"] for l in g2["limbs"]], [l["mirror"] for l in g["limbs"]])


if __name__ == "__main__":
    unittest.main()
