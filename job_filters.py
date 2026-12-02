"""Free, local job post processing. No API calls happen in this file.

- classify_level: Intern / Junior / Mid / Senior / Not specified
- detect_remote:  True/False from JobSpy flag + text clues
- format_salary:  human readable salary string
- apply_filters:  level, remote, exclude words, max age
"""
from __future__ import annotations

import math
import re
from datetime import date

import pandas as pd

LEVELS = ["Intern", "Junior", "Mid", "Senior"]
UNSPECIFIED = "Not specified"

# ---------------------------------------------------------------- level ----
_INTERN = re.compile(
    r"\b(intern|interns|internship|trainee|apprentice|apprenticeship)\b", re.I
)
_SENIOR = re.compile(
    r"\b(senior|sr\.?|staff|principal|lead|head|architect|manager|director|"
    r"vp|chief|iii|iv|level[\s-]?[3-9]|l[3-9])\b",
    re.I,
)
_JUNIOR = re.compile(
    r"\b(junior|jr\.?|entry[\s-]?level|fresher|freshers|fresh graduate|"
    r"graduate|level[\s-]?1|l1)\b",
    re.I,
)
_MID = re.compile(r"\b(mid[\s-]?level|mid[\s-]?senior|intermediate|ii|level[\s-]?2|l2)\b", re.I)
_FRESHER_DESC = re.compile(
    r"\b(fresh graduates?|freshers?|no (?:prior |previous )?experience (?:is )?"
    r"(?:required|needed)|entry[\s-]?level)\b",
    re.I,
)
# "3 years", "3+ years", "2-4 years", "2 to 4 yrs"
_YEARS = re.compile(
    r"(?<![\d.])(\d{1,2})\s*(?:\+|plus)?\s*"
    r"(?:(?:-|–|—|to)\s*(\d{1,2})\s*\+?\s*)?(?:years?|yrs?)\b",
    re.I,
)


def _extract_years(text: str):
    """Highest 'lower bound' of years mentioned near the word experience."""
    lows = []
    for m in _YEARS.finditer(text):
        start, end = m.span()
        window = text[max(0, start - 60): end + 60].lower()
        if "experience" in window or re.search(r"\bexp\b", window):
            lows.append(int(m.group(1)))
    return max(lows) if lows else None


def classify_level(title, description="") -> str:
    t = "" if title is None or (isinstance(title, float) and math.isnan(title)) else str(title)
    d = "" if description is None or (isinstance(description, float) and math.isnan(description)) else str(description)
    d = d[:6000]

    if _INTERN.search(t):
        return "Intern"
    if _SENIOR.search(t):
        return "Senior"
    if _JUNIOR.search(t):
        return "Junior"
    if _MID.search(t):
        return "Mid"

    years = _extract_years(t + ". " + d)
    if years is not None:
        if years <= 1:
            return "Junior"
        if years <= 4:
            return "Mid"
        return "Senior"
    if _FRESHER_DESC.search(d):
        return "Junior"
    return UNSPECIFIED


# --------------------------------------------------------------- remote ----
_REMOTE_TITLE_LOC = re.compile(r"\b(remote|work[\s-]?from[\s-]?home|wfh|anywhere)\b", re.I)
_REMOTE_DESC = re.compile(
    r"\b(fully remote|100% remote|remote (?:position|role|job|opportunity)|"
    r"work[\s-]?from[\s-]?home|wfh)\b",
    re.I,
)


def _s(v) -> str:
    """Safe string: '' for None/NaN."""
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def detect_remote(row) -> bool:
    flag = row.get("is_remote")
    if isinstance(flag, str):
        if flag.strip().lower() in ("true", "1", "yes"):
            return True
    elif flag is not None and not pd.isna(flag) and bool(flag):
        return True
    if _REMOTE_TITLE_LOC.search(_s(row.get("title")) + " " + _s(row.get("location"))):
        return True
    return bool(_REMOTE_DESC.search(_s(row.get("description"))[:4000]))


# --------------------------------------------------------------- salary ----
def format_salary(row) -> str:
    lo, hi = row.get("min_amount"), row.get("max_amount")
    lo_ok = lo is not None and not pd.isna(lo)
    hi_ok = hi is not None and not pd.isna(hi)
    if not lo_ok and not hi_ok:
        return ""
    cur = _s(row.get("currency"))
    interval = _s(row.get("interval"))

    def fmt(x):
        return f"{float(x):,.0f}"

    if lo_ok and hi_ok and float(lo) != float(hi):
        amount = f"{fmt(lo)} - {fmt(hi)}"
    else:
        amount = fmt(lo if lo_ok else hi)
    return " ".join(p for p in [cur, amount, f"/ {interval}" if interval else ""] if p)


# --------------------------------------------------------------- enrich ----
def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add level / remote / salary / posted / source columns and dedupe."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    for col in ["title", "company", "location", "description", "job_url", "site",
                "date_posted", "is_remote", "min_amount", "max_amount",
                "currency", "interval"]:
        if col not in df.columns:
            df[col] = None

    df = df.drop_duplicates(subset=["job_url"], keep="first")
    key = (
        df["title"].map(_s).str.lower().str.strip() + "|"
        + df["company"].map(_s).str.lower().str.strip() + "|"
        + df["location"].map(_s).str.lower().str.strip()
    )
    df = df[~key.duplicated(keep="first")].copy()

    df["level"] = [classify_level(t, d) for t, d in zip(df["title"], df["description"])]
    df["remote"] = df.apply(detect_remote, axis=1)
    df["salary"] = df.apply(format_salary, axis=1)
    df["posted"] = pd.to_datetime(df["date_posted"], errors="coerce")
    df["source"] = df["site"].map(_s)
    return df.reset_index(drop=True)


# -------------------------------------------------------------- filters ----
def apply_filters(
    df: pd.DataFrame,
    levels,
    include_unspecified: bool,
    remote_only: bool,
    exclude_words,
    max_age_hours,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    mask = df["level"].isin(levels)
    if include_unspecified:
        mask |= df["level"].eq(UNSPECIFIED)

    if remote_only:
        mask &= df["remote"]

    words = [w.strip() for w in exclude_words if w and w.strip()]
    if words:
        pattern = re.compile(
            "|".join(r"\b" + re.escape(w) + r"\b" for w in words), re.I
        )
        mask &= ~df["title"].map(lambda t: bool(pattern.search(_s(t))))

    if max_age_hours:
        cutoff = pd.Timestamp(date.today()) - pd.Timedelta(days=math.ceil(max_age_hours / 24))
        mask &= df["posted"].isna() | (df["posted"] >= cutoff)

    return df[mask].reset_index(drop=True)
