import unittest

from llm.jsonio import ValidationFailed, ask_json, extract_code, extract_json
from llm.config import Settings
from llm.providers import LLM, Completion


class Scripted(LLM):
    """Faux modèle qui répond une liste de textes, dans l'ordre."""
    name = "scripted"

    def __init__(self, answers):
        super().__init__(Settings(provider="scripted"))
        self.answers = list(answers)
        self.seen = []

    def _complete(self, messages, **kw):
        self.seen.append(messages)
        return Completion(self.answers.pop(0), "scripted")


class TestJson(unittest.TestCase):
    def test_extract_variants(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})
        self.assertEqual(extract_json('Voici :\n```json\n{"a": [1, 2,]}\n```'), {"a": [1, 2]})
        self.assertEqual(extract_json('bla {"a": "x}y", "b": {"c": 2}} fin'), {"a": "x}y", "b": {"c": 2}})
        with self.assertRaises(ValidationFailed):
            extract_json("pas de json")

    def test_extract_code(self):
        self.assertEqual(extract_code("texte\n```javascript\nfunction f() {}\n```"), "function f() {}")

    def test_self_repair_loop(self):
        llm = Scripted(['{"n": 99}', '{"n": 3}'])

        def validate(v):
            if v["n"] > 10:
                raise ValidationFailed(["n doit être <= 10"])
            return v["n"]

        value, log = ask_json(llm, [{"role": "user", "content": "donne n"}], validate=validate)
        self.assertEqual(value, 3)
        self.assertEqual(len(log), 2)
        # la seconde requête contient l'erreur exacte renvoyée au modèle
        self.assertIn("n doit être <= 10", llm.seen[1][-1]["content"])


if __name__ == "__main__":
    unittest.main()
