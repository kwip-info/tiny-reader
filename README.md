[![KWIP · The tiny reader · Who fed whom?](docs/tiny-reader.png)](https://kwip.info/work/tiny-reader/)

# Tiny Reader

**Can a reader tell who fed whom when every word count stays the same?**

Ask “Al fed Bo?” and give the reader 15 facts. One says “Al fed Bo.” Another says “Bo hit Al.” Now reverse the names in the first fact. The correct answer flips. A reader that counts words sees exactly the same input.

This small Python experiment separates two decisions. Which sentence should I read? Which person performed the action? Run it on a CPU with no packages, downloads or API keys beyond the checkout.

[How word order changes a reading task](https://kwip.info/work/tiny-reader/) · [Trevor Ewert on LinkedIn](https://www.linkedin.com/in/trevor-ewert/) · [MIT license](LICENSE)

## Reproduce the result

Use Python 3.10 or newer. Reference run on Python 3.13.6.

```bash
git clone https://github.com/kwip-info/tiny-reader.git
cd tiny-reader
python3 reader.py
python3 reader.py --train-voice active
python3 -m unittest -v
```

The default run trains on 500 pairs and evaluates 500 fresh pairs. **Both correct** requires the reader to answer both versions of a question correctly. A reader that always says “no” scores 50% on individual questions and zero on pairs.

| Reader | Accuracy | Both correct |
| --- | ---: | ---: |
| Word counts | 50.0% | 0.0% |
| Read facts mentioning both names | 74.7% | 49.4% |
| Select by names and verb, then read in order | 100.0% | 100.0% |

## What the reader learns

1. **Generate paired worlds.** Split 16 names into 96 training and 24 test combinations of two distinct people. Keep every action and both directions for a combination in the same split. Insert one fact about those people with a different verb, plus 13 other distractions. Each pair shares the question, sentence positions, distractors and grammatical voice.
2. **Select without word order.** Compare the question’s word counts with each fact. Exactly one fact contains both names and the verb. For example, “Bo was fed by Al.” qualifies even though it has extra words.
3. **Learn four patterns.** For the selected sentence, record which name comes first relative to the question and whether the word “was” occurs. Each training answer casts a positive or negative vote for one of four combinations. At prediction time, an unseen pattern or a tie yields “no”.
4. **Remove information.** The names-only control uses the same learned patterns and votes across both candidate sentences. The word-count control learns signed counts over the whole passage. Its weights cancel exactly because each pair contributes identical counts with opposite labels.

The selector and feature design are hand-written. The learned part is a four-entry decision table. This standalone diagnostic distills the question from my larger reading experiments. Its scores describe this synthetic grammar alone.

## Try to break it

Train on active sentences only and keep the same mixed test set. The full reader falls to **71.7% accuracy and 43.4% both correct**. It has never seen the passive patterns. Look at an individual pair or change the seed to explore where the answer changes.

```python
from reader import fit, predict, select, worlds

model = fit(worlds("train", 500, seed=42, voice="active"))
for prompt, answer in worlds("test", 1, seed=43, voice="passive"):
    print(prompt.question, select(prompt), predict(prompt, model, "selected"), answer)
```

Use `python3 reader.py --pairs 1000 --seed 7` to resample. The inventory of name pairs stays fixed. Exact frequencies can vary across seeds and Python versions. The count ceiling follows from the paired construction regardless of seed.

## Related work

[Expert Routing](https://github.com/kwip-info/expert-routing) explores a different selection problem. What happens to the training signal when a model chooses a single expert?

Copyright © 2026 KWIP LLC. Released under the [MIT license](LICENSE).
