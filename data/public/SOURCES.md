# Public test sets: where they come from

Two outside samples, used only as test data, to see how the agent behaves on
text it was never tuned on. Both licences allow commercial use.

## `spdb_labelled.csv` — product incident reports (150)

- **Source:** SaferProducts.gov, the US Consumer Product Safety Commission's
  public database of incident reports. Full export `SPDB.zip`, file
  `IncidentReports.csv`, downloaded 30 Nov 2026.
- **Licence:** US government work, public domain (listed on data.gov as
  `us-pd`). The CPSC asks that its disclaimer travel with the data: reports are
  submitted by the public, the CPSC does not guarantee their accuracy, and a
  report is not a finding that a product is unsafe.
- **Sample:** consumer-submitted reports only, 120–1,500 characters, from the
  ten largest product categories, 15 per category (7 with an injury, 8
  without), fixed random seed.
- **Changed:** only the description text is kept, with the product type. Brand,
  manufacturer, model and store names that the report's own fields name are
  replaced by `[brand]`, `[model]`, `[store]` wherever they appear in the text.
  This is best effort: a brand written differently in the text can remain.
  Location, age and sex fields are dropped.

## `clothing_labelled.csv` — clothing reviews (150)

- **Source:** *Women's E-Commerce Clothing Reviews* (23,486 reviews), published
  on Kaggle by nicapotato; the copy used is a mirror of the same file.
- **Licence:** CC0 1.0 (public domain dedication), as stated on the Kaggle
  dataset page.
- **Sample:** reviews of 40–1,500 characters, 30 per star rating, fixed seed.
  Kept: title, text, rating, clothing class. Age and other fields dropped.

## Labels

Both sets were labelled by a language model (Claude Sonnet 5.5) following
`docs/LABEL_RULEBOOK.md`, then spot-checked by hand. They are a second-tier
reference, not hand-made gold like `gold_candidates.csv`, and a Claude agent
scored against them may be slightly favoured.

`refund_claim` follows the gold reading of the rulebook's open question in
section 5: on a row that escalates, it is `false`. The incident reports are
nearly all safety reports (143 of 150 escalate) and the clothing reviews nearly
all fit and fabric (147 of 150 dismiss), so the first set measures whether the
agent sends danger to the product team and the second whether it raises false
alarms.
