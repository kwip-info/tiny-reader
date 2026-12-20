import unittest
from collections import Counter
from reader import Prompt, counts, evaluate, fit, predict, select, vocabulary, worlds


class ReadingTests(unittest.TestCase):
    def test_split(self):
        groups = vocabulary()
        train, test = [{frozenset((a, b)) for a, _, b in groups[s]}
                       for s in ("train", "test")]
        self.assertEqual((len(train), len(test)), (96, 24))
        self.assertFalse(train & test)

    def test_reversal(self):
        for voice in ("active", "passive", "mixed"):
            stream = worlds("test", 100, 5, voice)
            for (p, y), (q, z) in zip(stream, stream):
                self.assertNotEqual(y, z)
                self.assertEqual(p.question, q.question)
                self.assertEqual(len(p.facts), 15)
                self.assertEqual(counts(p), counts(q))
                self.assertEqual(Counter("".join(p.facts)), Counter("".join(q.facts)))
                changed = [(a, b) for a, b in zip(p.facts, q.facts) if a != b]
                self.assertEqual(changed, [(select(p), select(q))])
                a, v, b = p.question[:-1].split()
                self.assertEqual(y, select(p) in (f"{a} {v} {b}.", f"{b} was {v} by {a}."))

    def test_unseen_names(self):
        model = fit(worlds("train", 100, 1))
        for text, expected in [("Amy fed Bob.", True), ("Bob fed Amy.", False),
                               ("Amy was fed by Bob.", False), ("Bob was fed by Amy.", True)]:
            p = Prompt("Amy fed Bob?", ("Bob hit Amy.", text))
            self.assertEqual(predict(p, model, "selected"), expected)

    def test_missing_or_ambiguous(self):
        for facts in [(), ("Al fed Bo.", "Bo fed Al.")]:
            with self.assertRaises(ValueError):
                select(Prompt("Al fed Bo?", facts))

    def test_reproducible(self):
        self.assertEqual(list(worlds("test", 3, 5)), list(worlds("test", 3, 5)))
        with self.assertRaises(ValueError):
            list(worlds("train", 0, 5))

    def test_controls_and_voice_gap(self):
        base, names, full = list(evaluate())
        self.assertEqual(base[1:], (0.5, 0))
        self.assertTrue(0 < names[2] < 1)
        self.assertEqual(full[1:], (1, 1))
        active = list(evaluate(train_voice="active"))[-1]
        self.assertTrue(0 < active[2] < full[2])


if __name__ == "__main__":
    unittest.main()
