# rl-trickshot-detection

This project is inspired by a university machine-learning course. We were given a ready-made dataset of Rocket League trick shots and asked to build a model that classifies them. That was fun, but all the data was already cut into clips, already labelled and already turned into features, so we missed out on the interesting decisions of data engineering.

So this is my attempt at the whole thing: I start from raw replay files and build the entire pipeline myself. And instead of classifying pre-cut clips, it finds the trick shots inside full replays.

[See how it works, with the real data →](https://nymuris.github.io/rl-trickshot-detection/explainer.html)

```
$ rlm detect 1f57bcf3-7825-400f-ac25-f4f022d68d8d
ceiling shots by the rule: 2
    1:53  blue    model 0.99
    4:19  blue    model 0.99
flip resets by the rule: 6
    0:22  blue    model 0.80
    ...
```

![Car and ball height around a ceiling shot and a flip reset](docs/figures/examples.png)

## Results

From 305 high-ranked ranked-doubles replays: 54,260 ball touches, 295 ceiling-shot touches and 1,340 flip resets.

Hand-written rules decide what is a trick shot and they beat the detector built into the replay parser, by checking the replays:

![Share of reviewed events that were real](docs/figures/reviewed.png)

A model learns the same from examples, scored only on replays it never saw:

![Precision and recall of both models](docs/figures/models.png)

Where the model and the rule disagree, a blind review decides who was right:

|                                  | Rule right | Model right | Always saying yes |
| -------------------------------- | ---------- | ----------- | ----------------- |
| Ceiling shots, 77 checked events | 75         | 70          | 73                |
| Flip resets, 28 checked events   | 21         | 18          | 21                |

So the rules stay the label source. The ceiling-shot model adds nothing the rule misses and the flip-reset model does find real resets just outside the rule's limits, but is wrong too often to use on its own.

## Run it

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

Create a `.env` with two keys:

```
BALLCHASING_TOKEN=...   # your API token from the upload page on ballchasing.com
PLAYER_ID_SALT=...      # any long random string; keep it private
```

Then, in order:

| Command                        | What it does                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------------- |
| `rlm fetch --n 50`             | download and parse 50 new Grand Champion replays, the most ballchasing allows per day |
| `rlm touches`                  | one row per ball touch, with the car and ball around it                               |
| `rlm train`                    | train and check one model per mechanic                                                |
| `rlm detect <replay>`          | the ceiling shots and flip resets in one replay file or ballchasing ID                |
| `rlm export`                   | the dataset as one Parquet file, described in [docs/schema.md](docs/schema.md)        |
| `rlm figures`, `rlm explainer` | rebuild the figures and the explainer page                                            |

Reviewing: `rlm review <mechanic>` makes a sheet in `labels/` to fill with y/n while watching, `rlm score <mechanic>` counts the verdicts, and `rlm disagree` makes blind sheets where model and rule disagree.
