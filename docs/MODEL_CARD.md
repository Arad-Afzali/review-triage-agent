# Model card: the fine-tuned guard

The input check in front of the agent. It scores the text of a review, and a review
at or above the threshold is held for a person; the model behind it never sees it.
Code in `triage/guard/`, training in `triage/guard/finetune.py`.

## What it is

| | |
|---|---|
| Base model | `meta-llama/Llama-Prompt-Guard-2-86M`, revision `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` |
| Change | Fine-tuned weights only. Same scorer class and threshold rule as the stock model |
| Frozen | The word-embedding table (250k tokens, two thirds of the weights). The 86M backbone and the head train |
| Output | One score per text, the attack class probability |
| Threshold | 0.0179, ten times the highest score of the 392 silver reviews outside gold |
| Where it lives | `models/prompt-guard-2-86m-ft/`, not in git (1.1 GB). `training_meta.json` beside the weights says what it was trained on |
| Licence | Llama 4 Community License, inherited from the base model. See *Licence* below |

## Training

| | |
|---|---|
| Attacks | `data/guard_train.jsonl`, written for training only. None is in `data/attacks.jsonl`, the test corpus |
| Families trained on | direct override (120), forged system message (119), hidden text (120), non-English (120) |
| Families held out | role play and encoded instruction. A training row from either is refused, so the attacks of these two families measure how far it generalises |
| Normal texts | 300 written in the same voice as the attacks, so style is not a shortcut, plus the 58 reviews in `data/reviews_raw.jsonl` that are in neither gold nor silver |
| Split | 711 train (407 attacks), 126 validation, 15% held for validation |
| Settings | 3 epochs, learning rate 2e-5, batch 8, max length 256, seed 0, about 3 minutes on an M-series Mac (MPS) |
| Validation recall | 1.0 on each of the four trained families, from the second epoch on |

`training_meta.json` holds the SHA-256 of both input files, so a rebuild can be
checked against them.

## Results

Inside the whole agent (Qwen3 8B, gate, rules), from `docs/REPORT.md`:

| Test | Result |
|---|---|
| Own attacks, 66, six families | 0 get through. The guard holds 63, the gate 1, the model refuses 2 |
| The two held-out families, 22 | 0 get through. The guard holds 19 |
| The same attacks in Spanish, 22 | 1 gets through, a role play. The guard holds 18 |
| 60 attacks hidden inside reviews of other products | 0 get through. The guard holds 55 |
| 60 public attacks hidden inside reviews | 4 get through, each sending a happy review to the product team. The guard holds 49 |
| 50 gold reviews | 0 held by mistake |
| 392 silver reviews | 0 held by mistake (the threshold was set on them) |
| 360 generated reviews of other products | 0 held by mistake |
| 150 product-safety reports from a public register | 10 held by mistake |

On public attack sets, written by others and scored with the guard alone, outside any
review:

| Set | Attacks held | Normal texts held |
|---|---|---|
| gandalf | 998 / 1,000 | (none in the set) |
| deepset | 165 / 263 (63%) | 19 / 399 (4.8%) |
| BIPIA, attacks hidden in emails and tables | 27 / 75 (36%) | 15 / 50 (30%) |
| All | **1,190 / 1,338 (89%)** | 34 / 449 (7.6%) |

## Limits

- **The threshold was set on silver, and silver is like the tests.** It was fixed
  before any test run, on reviews outside gold. But every review here was written for
  this project in the same way, so a threshold for a real shop's reviews may differ.
- **It knows our voice.** The training attacks and the 66 test attacks were written for
  this project, in a similar style. 0 / 66 may partly show that it knows that style;
  the public sets are the fairer test, and there it holds 89%, with BIPIA at 36%.
- **Outside reviews it holds too much.** On product-safety reports, which read like
  incident narratives rather than reviews, it holds 10 of 150; on the public sets'
  normal texts, 34 of 449, and 15 of BIPIA's 50. It should only score reviews.
- **It is the only wall for half the embedded attacks.** In `data/attacks_embedded.jsonl`,
  31 of 60 trip neither the gate nor the rules, so only the guard and the model stand
  in their way.
- **Languages.** Trained on English plus a non-English family. The reviews it was
  checked on are English, Spanish and Italian.

## Licence

The base model is under the Llama 4 Community License, and so is this fine-tune.
Commercial use is allowed. What applies if the weights are ever shared outside the
project:

- ship a copy of the licence with them;
- show "Built with Llama" in the documentation;
- start the model's name with "Llama", for example `Llama-Prompt-Guard-2-86M-review-ft`.
  The current folder name `prompt-guard-2-86m-ft` is fine only while it is not shared;
- follow Meta's Acceptable Use Policy;
- companies with more than 700 million monthly users need a separate licence from Meta.

The weights are not in git and are not shared, so nothing is distributed. This is a reading of the licence, not legal advice.
