"""Chaîne complète avec le modèle factice et le vrai moteur physique (nécessite Node 22+)."""

import shutil
import tempfile
import unittest
from pathlib import Path

from llm.commentator import commentate, detect_events
from llm.config import Settings
from llm.designer import design
from llm.eureka import Eureka
from llm.mock import MockLLM
from llm.sim import SimError, Simulator


@unittest.skipUnless(shutil.which("node"), "Node absent")
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Simulator(timeout=120)
        cls.llm = MockLLM(Settings())
        cls.creature = design("une araignée rapide", cls.llm, cls.sim, tune=30, log=lambda m: None)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def test_design_is_valid_creature(self):
        c = self.creature
        self.assertIn("genome", c)
        self.assertEqual(c["policies"], {})
        self.assertTrue(self.sim.check(c["genome"])["ok"])

    def test_reward_sandbox(self):
        with self.assertRaises(SimError):
            self.sim.compile_reward("function reward(s) { return require('fs'); }")
        with self.assertRaises(SimError):
            self.sim.compile_reward("function reward(s) { while (true) {} }")
        with self.assertRaises(SimError):
            self.sim.compile_reward("function reward(s) { return { a: NaN }; }")
        self.sim.compile_reward("function reward(s, prev) { return { avance: s.vx * s.dt }; }")

    def test_rollout_components(self):
        r = self.sim.rollout(self.creature["genome"], "function reward(s) { return { a: s.dt, b: -s.effort * s.dt }; }", seconds=2)
        self.assertAlmostEqual(r["components"]["a"]["sum"], 2.0, places=3)
        self.assertEqual(set(r["components"]), {"a", "b"})

    def test_eureka_loop(self):
        e = Eureka(self.llm, self.sim, objective="sauter le plus haut possible", genome=self.creature["genome"],
                   iterations=2, samples=2, evaluations=20, seconds=3, log=lambda m: None)
        report = e.run()
        self.assertEqual(len(report["iterations"]), 2)
        self.assertIsNotNone(report["best"])
        self.assertIn("function reward", report["best"]["code"])
        self.assertIn("function score", report["metric"])

    def test_commentary(self):
        match = self.sim.match([self.creature, self.creature], mode="sumo", seed=2, seconds=12)
        events = detect_events(match)
        self.assertEqual(events[0]["kind"], "start")
        self.assertEqual(events[-1]["kind"], "end")
        result = commentate(match, self.llm)
        self.assertEqual(len(result["lines"]), len(events))
        self.assertTrue(all(l["text"] for l in result["lines"]))
        offline = commentate(match, None)
        self.assertEqual(offline["source"], "fallback")


if __name__ == "__main__":
    unittest.main()
