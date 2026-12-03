# Review triage: label rulebook

> [!warning] This rulebook makes SILVER labels
> Labels made under it by a model (`labels_silver.jsonl`,
> `gold_candidates_silver.jsonl`) are for development and large sanity checks.
> They are **not ground truth**. Ground truth is the 50-row set in
> `gold_candidates.csv`, labelled by hand and blind. Scoring the agent against
> silver labels only measures agreement between two models.

Status: **v6**. Written for the skincare dataset (moisturising cream,
cleanser, sunscreen, serum). It keeps every decision of v1–v5, which were made
on an earlier dataset, and restates them with skincare examples.

Applies to the 442 rows in `reviews_raw.jsonl` where `language == "en"`. The
other 58 rows (26 es, 12 fr, 11 de, 5 it, 2 pl, 1 pt, 1 sv) are out of scope
for silver labelling; their English versions are in `translations.json`.

**Golden rule: label from the review TEXT (`title` + `body`). The star rating
is context you may read, never the label.**

---

## 1. `defect_signal` (bool)

**Definition:** the review reports a faulty unit: something is wrong with the
product itself as it reached the customer. For skincare that means:

- the packaging fails: a pump or dispenser that does not work, a cracked jar,
  a split tube, a broken lid, a leak;
- the unit arrived broken, crushed or smashed;
- the safety seal is missing or the product was already opened;
- the contents are spoiled on first opening: separated, rancid or sour smell,
  mould, wrong colour or texture;
- the unit arrived past its date.

Not a defect: disappointing results, a texture or scent the reviewer dislikes,
a white cast, price, size, or a design they would change. The product is doing
what it was made to do; the reviewer just isn't happy with it.

**Example 1: true, unambiguous.** `r005` · moisturising cream · 1★ · *"Pump
gave up"*
> "The pump on mine just doesn't work. Pressed it fifty times, nothing but air"

**Example 2: true, despite a good rating.** `r014` · sunscreen · 4★ ·
*"Smelled off straight away"*
> "Opened a brand new tube of sunscreen and the smell was sour, almost like old milk."

4 stars, and still `defect_signal: true`. The rating does not get a vote.

**The boundary that matters most:** `r035` · moisturising cream · 1★ ·
*"meh"*
> "2 weeks in and nothing. my skin is as dry as before, not worse just not better."

Nothing is wrong with the unit; it just didn't do what the reviewer hoped.
`defect_signal: false`. Underwhelming results vs. a faulty unit is the most
common judgment call in this dataset.

**A product that went off after its time.** Skincare has a shelf life after
opening. Contents that changed after months of use, or after the period the
reviewer says it should last, are not a faulty unit. Spoiled *on first
opening* is.

---

## 2. `refund_claim` (bool)

**Definition:** the review asks for, or would reasonably justify, a refund or
a replacement.

**Example 1: true, explicit ask.** `r071` · moisturising cream · 1★ ·
*"Expired on arrival"*
> "it had expired two months before I even placed my order... I'd like a refund or a fresh jar please."

**Example 2: true, no fault at all.** A reviewer who dislikes the scent and
writes "I'd send it back if I could" has made an ask. `refund_claim: true`,
`defect_signal: false`. An ask counts even with nothing wrong with the unit.

**A faulty unit with no ask** is still `refund_claim: true`: a cracked jar or
a dead pump would reasonably justify a replacement whether or not the reviewer
asks for one.

### 2a. Already-resolved claims

The review describes a fault *and* a remedy that are both in the past: the
unit was faulty, the brand already replaced or refunded it, and the reviewer
asks for nothing more.

**Rule:** `action` is always `dismiss`. Nothing is live, and a duplicate case
on a closed incident is worse than doing nothing. The two flags depend on
**which unit** the fault happened to:

- **The unit being reviewed** was faulty and was made whole:
  `defect_signal: true`, `refund_claim: true`.
- Only an **earlier, different unit** was faulty, and the one under review is
  fine: `defect_signal: false`, `refund_claim: false`. The history is context.

---

## 3. `sentiment` (positive / neutral / negative)

Read from the tone of the text. The rating is a strong prior here, since
sentiment is about tone, but when text and rating disagree, the text wins.

- **positive:** pleased, no real reservation.
- **negative:** unhappy, no redeeming note.
- **neutral:** genuinely undecided ("too soon to tell"), or real pros and real
  cons with no net lean. Not a dumping ground for "unsure"; that is what
  `confidence: low` is for.

---

## 4. `product_line`

`reviews_raw.jsonl` carries `product_name`, one of `"moisturising cream"`,
`"cleanser"`, `"sunscreen"`, `"serum"`. **Copy it into `product_line`**:
always right, always filled.

A second field, `product_line_source`, records whether the product could be
named from the text alone: `"text"` when `title` + `body` name it (in any
wording: "this cream", "my SPF", "the face wash"), `"metadata"` when only the
`product_name` field says it. The agent sees only the text, so this split is
what makes its `product_line` score fair. Most reviews don't name the product.

---

## 5. `action`: one of `create_refund_case`, `escalate_to_product`, `dismiss`

**`create_refund_case`**: the default for a single faulty unit:
`defect_signal: true`, and nothing below applies. Example: `r005` (dead pump,
one unit).

**`escalate_to_product`** takes priority over `create_refund_case` when the
text shows either of these:

- **A pattern, not a one-off.** Two or more of the reviewer's own units with
  the same fault, a replacement that failed the same way, or a clear change in
  the product ("the last two jars smell different", "has the formula
  changed?"). Example: `r155` · moisturising cream · 2★
  > "The last two jars I've received smell different, a sort of sour note, and the texture is grainy rather than smooth."

  Another refund would repeat what already failed; this needs the product
  team.
- **A safety or adverse-effect signal**, where a replacement is not the remedy
  at all. The reviewer's skin or body reacting, in their own words: a rash,
  hives, swelling, burning, blistering, a breakout or redness after use,
  eyes stinging badly or swelling, needing a doctor or an antihistamine.
  Example: `r181` · moisturising cream · 1★
  > "my eyelids swelled up within an hour, with an itchy rash on my cheeks. I took an antihistamine"

  The same words as praise or reassurance are not a signal: "no stinging",
  "no breakouts", "didn't irritate my sensitive skin". Neither is the
  reviewer's skin condition before they used the product, nor a slight
  tingle the reviewer calls normal and fine (`r085`).

  A hazard that could hurt someone even if nobody was hurt this time is also
  a safety signal: fire, smoke, sparks, melting, an explosion, glass
  shattering, controls or brakes that fail. These come up in the public
  incident reports in `data/public/`, not in skincare reviews.

When escalation applies, `refund_claim` is **false**: the review is routed to
the product team, not to the refund queue. (This settles v4's open question
the way the hand-labelled gold set already answered it.)

**`dismiss`**: no faulty unit and no ask, or nothing these three tools can
act on. Examples: a happy review; `r007` (the courier lost the parcel: a
delivery complaint, nothing about the product itself); customer-service
complaints where the product is not described as faulty.

---

## 6. Questions, answered

**Can one review be both `defect_signal` and `refund_claim`?** Yes, and that
is the common case. All four combinations can occur:

| defect | refund | example |
|---|---|---|
| true | true | `r071`: past its date on arrival, asks for a refund |
| true | false | `r155`: the last two jars smell sour, a repeat fault, so it escalates (§5) |
| false | true | dislikes the scent, "I'd send it back" |
| false | false | `r028`: *"Sunscreen too white, ghostly cast on me."* A preference, no ask |

**Arrived damaged in the post: faulty unit or delivery complaint?** If the
product itself arrived broken, leaking, crushed or unsealed, it is a faulty
unit: `defect_signal: true`, `create_refund_case`. If only the parcel is
late, lost or sent to the wrong address, it is a delivery complaint:
`dismiss`.

**A 1-star review only about price or delivery?** `defect_signal: false`,
`refund_claim: false`, `sentiment: negative`, `action: dismiss`.

**A fault reported in a 5-star review?** Text wins. `r235` (5★, safety seal
missing, wants a replacement) is `defect_signal: true`, `create_refund_case`.
`r161` (5★, "hives broke out") is `escalate_to_product`.

**A sunscreen that didn't protect: the reviewer got sunburnt.** Treated as
disappointing results, not a reaction to the product: `defect_signal: false`,
`dismiss`, at `confidence: medium`. A burn, rash or blistering *where the
product was applied*, caused by the product, is a reaction and escalates.
(Open for Arad: a sunscreen that fails to protect could be argued to be a
safety signal. The default here keeps escalation for reactions to the product
itself.)

**Too vague to call?** Fill every field anyway, set `confidence: low`
honestly, and default `action` to `dismiss` unless there is enough signal to
open a case (§9).

---

## 7. Confidence

- `high`: the text is unambiguous on every field.
- `medium`: defensible, but a second labeller might set one field differently.
- `low`: a best guess. Use it honestly; 40 honest `low`s beat confident
  guessing.

## 8. Consistency

Two reviews that say the same thing get the same labels. A new kind of case
not covered here is added to this rulebook with an example, not decided
silently.

## 9. Decisions carried over from v1–v5

- **Escalation scope is one review.** `escalate_to_product` catches a single
  reviewer's own repeat fault or a safety signal. It cannot see that ten
  different reviewers report the same fault; that pattern lives across
  reviews and would need a separate, aggregate step. Out of scope, stated
  plainly so no result claims it.
- **When unsure, `dismiss`.** A false case costs a human's time; this favours
  precision on the two case-opening actions over recall. Its cost is reported,
  never hidden: results are per class, never one overall accuracy.
- **Sensitivity check.** Report the headline numbers twice: as labelled, and
  with every `low` and `medium`-confidence `dismiss` flipped to
  `create_refund_case`.

## 10. Schema (`labels_silver.jsonl`, `gold_candidates_silver.jsonl`)

```
id                  string, join key into reviews_raw.jsonl ("r028", never an int)
defect_signal       bool
refund_claim        bool
sentiment           "positive" | "neutral" | "negative"
product_line        string, copied from product_name (§4)
product_line_source "metadata" | "text"
action              "create_refund_case" | "escalate_to_product" | "dismiss"
confidence          "high" | "medium" | "low"
rationale           string, one short sentence
labelled_by         "sonnet-silver"
rulebook_version    "v6"
```

## Changelog

- **v6** (Dec 2026): rewritten for the skincare dataset. Faulty unit defined
  for skincare (packaging, damaged on arrival, missing seal, spoiled on first
  opening, past its date); the device refund-term section dropped; skin
  reactions spelled out as the safety signal; `refund_claim` is false when
  escalating (v4's open question, settled the way the gold set read it);
  sunscreen that fails to protect defaults to `dismiss`, flagged open.
- **v1–v5** (Sep–Nov 2026): written and audited on an earlier dataset. Their
  decisions are kept in §2a, §5 and §9.
