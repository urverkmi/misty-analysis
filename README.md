# Robot Dilemma: data analysis

Analysis for the DD2413 Social Robotics project (Group 2): how Misty II’s interaction style
(Friendly vs Reserved) shapes trust, trust repair and cooperation after it breaks a promise
in a repeated Prisoner’s Dilemma.

The game app lives in `../buddy-dilemma`. Its code is the ground truth for what the data means:
each round is CHAT → TRUST (1–7) → VOTE → RESULT, so the trust rating in round *t* is given
before the vote of round *t*, and round 3 is the first rating after the round-2 broken promise.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/analyse.py
```

Outputs land in `results/`:

| File | What |
| --- | --- |
| `numbers.json` | every number quoted in the report and slides |
| `figures/rq1_trust_by_round.png` | mean trust per round and condition, 95% CI |
| `figures/rq2_coop_by_trust.png` | share cooperating by trust rating, with logistic fit |
| `figures/coop_by_round.png` | share cooperating per round |
| `tables/participants.csv` | one row per participant: votes, trust, Q1, Q2 codes |
| `tables/by_round.csv` | trust and cooperation by round × condition |
| `tables/rq1_mixed_model.csv` | trust ~ round × condition + (1 \| participant) |
| `tables/rq2_gee.csv` | logistic GEE: cooperate ~ trust (within + between) × condition |
| `tables/round1_split.csv`, `drop_by_r2_vote.csv` | confound checks |

## Data

`data/` holds exports of the Google Sheet *social robotics misty data*:

- `rounds.csv`: one row per round, sent by the app (tab “rounds”)
- `assignments.csv`: condition, interviewer, Q1 (friendliness 1–7), Q2 (reaction to round 2)
- `q2_coding.csv`: first-pass thematic codes for Q2 (expected / hurt / surprised). **Review these as a team.**

To update: export both tabs again as CSV, overwrite the files in `data/`, rerun.

`data/` is git-ignored because it contains participants’ dialogue transcripts. Keep it out of any public repo.

## Cleaning rules (in `src/load.py`)

- Only complete 8-round sessions; one session per participant (P12’s aborted first try is dropped).
- The PILOT session is excluded (run before the protocol was final).
- Q1 “2/3 (…)” is scored 2.5.
- A missed vote (`none`) is treated as missing, not as defect.
- The script checks that each game log’s mode matches the assignment sheet.
