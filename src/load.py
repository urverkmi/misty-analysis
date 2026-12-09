"""Load and clean the study data.

Inputs (exports of the Google Sheet "social robotics misty data"):
  data/rounds.csv       one row per round, written by the game app (buddy-dilemma)
  data/assignments.csv  one row per participant: condition, interviewer, Q1, Q2
  data/q2_coding.csv    first-pass thematic codes for the open-ended Q2 answers

The app's code is the ground truth for what each column means:
  - each round runs CHAT -> TRUST (1-7) -> VOTE -> RESULT, so `trust` in round t is given
    after the chat and before the vote of round t; round 3 is the first rating after the
    round-2 broken promise is revealed
  - robot plays C, D, C, C, then copycat; it claims C while defecting in rounds 2, 5, 7
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Sessions that are not part of the main analysis.
EXCLUDE_PARTICIPANTS = {"PILOT"}  # pilot session, run before the protocol was final
MIN_ROUNDS = 8  # keep only complete games


def _q1(value) -> float | None:
    """Perceived friendliness 1-7. '5.5' -> 5.5; '2/3 (comment)' -> 2.5."""
    if pd.isna(value):
        return None
    s = str(value).strip()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    m = re.match(r"^(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def load_assignments() -> pd.DataFrame:
    a = pd.read_csv(DATA / "assignments.csv")
    a = a.rename(
        columns={
            "participant code": "participant",
            "misty mode": "mode_assigned",
            "Interview date/time": "interview_time",
            "Q1": "q1_raw",
            "Q2": "q2",
        }
    )
    a["participant"] = a["participant"].str.strip()
    a["mode_assigned"] = a["mode_assigned"].str.strip().str.lower()
    a["friendliness"] = a["q1_raw"].map(_q1)
    return a


def load_rounds() -> pd.DataFrame:
    r = pd.read_csv(DATA / "rounds.csv")
    r["participant"] = r["participant"].astype(str).str.strip()
    r["mode"] = r["mode"].str.strip().str.lower()
    # One session per participant: the complete one (P12 has an aborted first try).
    n = r.groupby("session_id")["round"].transform("count")
    r = r[n >= MIN_ROUNDS].copy()
    r = r[~r["participant"].isin(EXCLUDE_PARTICIPANTS)]
    r["condition"] = r["mode"].map({"friendly": "Friendly", "neutral": "Reserved"})
    r["coop"] = r["human_vote"].map({"C": 1, "D": 0})  # 'none' (missed vote) -> NaN
    r["trust"] = pd.to_numeric(r["trust"], errors="coerce")
    r = r.sort_values(["participant", "round"]).reset_index(drop=True)
    return r


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (rounds, participants). Checks that each session's mode matches its assignment."""
    r = load_rounds()
    a = load_assignments()
    codes = pd.read_csv(DATA / "q2_coding.csv")
    p = (
        r.groupby("participant")
        .agg(
            condition=("condition", "first"),
            mode=("mode", "first"),
            session_id=("session_id", "first"),
            r1_vote=("human_vote", "first"),
            coop_rate=("coop", "mean"),
            mean_trust=("trust", "mean"),
            final_points=("human_total", "last"),
            robot_points=("robot_total", "last"),
            lies=("lied", "sum"),
        )
        .reset_index()
    )
    wide = r.pivot(index="participant", columns="round", values="trust")
    wide.columns = [f"trust_r{c}" for c in wide.columns]
    p = p.merge(wide, left_on="participant", right_index=True)
    p = p.merge(a[["participant", "mode_assigned", "friendliness", "q2"]], on="participant", how="left")
    p = p.merge(codes, on="participant", how="left")
    mismatch = p[p["mode_assigned"].notna() & (p["mode_assigned"] != p["mode"])]
    if len(mismatch):
        raise ValueError(f"mode in game log differs from assignment: {mismatch[['participant']]}")
    return r, p
