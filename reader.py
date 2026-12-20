"""Paired reading diagnostic. Only the evaluator sees the answer key."""
import argparse
import random
from collections import Counter
from itertools import combinations
from typing import NamedTuple

NAMES = "Al Bo Cy Di Ed Fe Gi Jo Ka Li Mo Ny Oz Pi Qi Ru".split()
VERBS = ("fed", "hit", "led")


class Prompt(NamedTuple):
    question: str
    facts: tuple[str, ...]


def vocabulary():
    """Partition unordered name pairs so reversing a fact cannot cross splits."""
    pairs = list(combinations(NAMES, 2))
    random.Random(17).shuffle(pairs)
    return {split: [(a, verb, b) for a, b in group for verb in VERBS]
            for split, group in (("train", pairs[:96]), ("test", pairs[96:]))}


def sentence(a, verb, b, passive):
    return f"{b} was {verb} by {a}." if passive else f"{a} {verb} {b}."


def worlds(split, pairs, seed, voice="mixed"):
    """Yield two opposite answers with identical distractors and fact positions."""
    if voice not in ("mixed", "active", "passive") or pairs < 1:
        raise ValueError("Choose a supported voice and at least one pair")
    rng = random.Random(seed)
    pool = vocabulary()[split]

    def passive():
        return voice == "passive" or (voice == "mixed" and rng.choice([True, False]))

    for _ in range(pairs):
        a, verb, b = rng.choice(pool)
        # Force a near miss involving both names but another action.
        other = rng.choice([v for v in VERBS if v != verb])
        keys = [(a, other, b)] + rng.sample(
            [k for k in pool if (k[0], k[2]) != (a, b)], 13)
        context = []
        for x, action, y in keys:
            if rng.choice([True, False]):
                x, y = y, x
            context.append(sentence(x, action, y, passive()))
        rng.shuffle(context)
        slot = rng.randrange(15)
        if rng.choice([True, False]):
            a, b = b, a
        question = f"{a} {verb} {b}?"
        form = passive()
        for answer in rng.sample([True, False], 2):
            target = sentence(a, verb, b, form) if answer else sentence(b, verb, a, form)
            facts = tuple(context[:slot] + [target] + context[slot:])
            yield Prompt(question, facts), answer


def overview(text):
    return Counter(text.rstrip("?.").split())


def select(prompt):
    """Find a fact using only word counts. Each candidate may contain extra words."""
    wanted = overview(prompt.question)
    matches = [line for line in prompt.facts if wanted <= overview(line)]
    if len(matches) != 1:
        raise ValueError("Expected exactly one matching fact")
    return matches[0]


def pattern(question, line):
    """Encode appearance order and voice markers without giving the answer."""
    a, _, b = question.rstrip("?").split()
    words = line.rstrip(".").split()
    return (words.index(a) < words.index(b), "was" in words)


def counts(prompt):
    return overview(" ".join(s.rstrip(".") for s in prompt.facts))


def fit(examples):
    votes = Counter()
    for prompt, answer in examples:
        sign = 1 if answer else -1
        votes[pattern(prompt.question, select(prompt))] += sign
        for word, count in counts(prompt).items():
            votes[word] += sign * count
    return votes


def predict(prompt, votes, method):
    if method == "counts":
        # Both members have the same counts. Break the unavoidable tie with no.
        return sum(votes[w] * n for w, n in counts(prompt).items()) > 0
    if method == "selected":
        lines = [select(prompt)]
    elif method == "names":
        a, _, b = prompt.question.rstrip("?").split()
        lines = [s for s in prompt.facts if {a, b} <= overview(s).keys()]
    else:
        raise ValueError(method)
    return sum(votes[pattern(prompt.question, s)] > 0 for s in lines) * 2 > len(lines)


def evaluate(pairs=500, seed=42, train_voice="mixed"):
    votes = fit(worlds("train", 500, seed, train_voice))
    tests = list(worlds("test", pairs, seed + 1))
    for method in ("counts", "names", "selected"):
        correct = [predict(p, votes, method) == y for p, y in tests]
        both = sum(a and b for a, b in zip(correct[::2], correct[1::2]))
        yield method, sum(correct) / len(correct), both / pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-voice", choices=["active", "passive", "mixed"], default="mixed")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    print("reader      accuracy  both correct")
    for name, accuracy, paired in evaluate(**vars(args)):
        print(f"{name:10} {accuracy:8.1%} {paired:12.1%}")
