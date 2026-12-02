from __future__ import annotations

import re
from collections import Counter

import pandas as pd


def normalize(skill) -> str:
    """Key used to merge variants: 'Node.js', 'NodeJS', 'node js' -> 'node'."""
    key = re.sub(r"[^a-z0-9+#]", "", str(skill).lower())
    if len(key) > 4 and key.endswith("js"):
        key = key[:-2]
    return key


def aggregate(job_skill_lists) -> pd.DataFrame:
    """job_skill_lists: one list of skill names per analysed job.

    Returns columns: skill, jobs (how many jobs mention it), share (% of jobs).
    Each job counts once per skill.
    """
    n = len(job_skill_lists)
    counts: Counter = Counter()
    names: dict = {}
    for skills in job_skill_lists:
        seen = set()
        for s in skills:
            key = normalize(s)
            if not key or key in seen:
                continue
            seen.add(key)
            counts[key] += 1
            names.setdefault(key, Counter())[str(s).strip()] += 1

    rows = [
        (names[k].most_common(1)[0][0], c, round(100 * c / n))
        for k, c in counts.items()
    ]
    df = pd.DataFrame(rows, columns=["skill", "jobs", "share"])
    if df.empty:
        return df
    return df.sort_values(["jobs", "skill"], ascending=[False, True]).reset_index(
        drop=True
    )


def in_text(skill: str, text: str) -> bool:
    """Is this skill mentioned in the text (e.g. the resume)? Works for any skill name."""
    s = str(skill or "").strip()
    if not s or not text:
        return False
    has_js = len(s) > 4 and s.lower().endswith("js")
    if has_js:
        s = re.sub(r"[\s.\-]*js$", "", s, flags=re.I)
    parts = [p for p in re.split(r"[\s\-/]+", s) if p]
    if not parts:
        return False
    body = r"[\s\-/]*".join(re.escape(p) for p in parts)
    if has_js:
        body += r"(?:[\s.\-]?js)?"
    pattern = r"(?<![A-Za-z0-9+#])" + body + r"s?(?![A-Za-z0-9+#])"
    return re.search(pattern, text, re.I) is not None
