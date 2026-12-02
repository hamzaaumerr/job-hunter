"""Groq helpers.

- list_models       : fetch the chat models available to the user's API key
- suggest_search    : job-title keywords from a short description and/or resume
- write_application : cover letter or application email based on the resume
- find_skills       : the AI reads one job posting and lists the skills it asks for
- match_resume      : the AI checks which of those skills the resume shows
- cv_advice         : CV advice from the skills-in-demand data

Works with reasoning models (e.g. gpt-oss): no strict JSON mode is used and
the token budget leaves room for thinking.

Every request goes through _chat, which reads Groq's own rate-limit headers and
waits (or retries after a 429) so the app stays inside the user's plan limits.
"""

from __future__ import annotations

import json
import re
import time

from groq import Groq

RESUME_CHARS = 4000
JOB_CHARS = 3000

# Groq also hosts speech / safety models that cannot write text
_NOT_CHAT = ("whisper", "tts", "guard", "orpheus", "embed", "playai")


def _trim(text, n: int) -> str:
    return re.sub(r"[ \t]+", " ", str(text or "")).strip()[:n]


def list_models(api_key: str) -> list:
    data = Groq(api_key=api_key).models.list().data
    ids = []
    for m in data:
        mid = str(getattr(m, "id", "") or "")
        if not mid or getattr(m, "active", True) is False:
            continue
        if any(b in mid.lower() for b in _NOT_CHAT):
            continue
        ids.append(mid)
    return sorted(set(ids))


_RATE: dict = {}  # model -> (remaining_tokens, time when the token window resets)
_MAX_WAIT = 90  # never sleep longer than this; a daily limit would be hours


def _duration(text) -> float:
    """'2m59.56s', '7.66s', '30ms', '1h2m' -> seconds."""
    total = 0.0
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", str(text or "")):
        total += float(val) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


def _sleep(seconds: float, why: str, on_wait) -> None:
    if on_wait:
        on_wait(seconds, why)
    time.sleep(seconds)


def _note_limits(model: str, headers) -> None:
    """Remember how many tokens Groq says are left in the current window."""
    try:
        remaining = int(headers.get("x-ratelimit-remaining-tokens"))
        reset = _duration(headers.get("x-ratelimit-reset-tokens"))
        _RATE[model] = (remaining, time.time() + reset)
    except (TypeError, ValueError, AttributeError):
        pass


def _pace(model: str, needed: int, on_wait) -> None:
    """Wait for the token window to reset if the next request would not fit."""
    info = _RATE.get(model)
    if not info:
        return
    remaining, reset_at = info
    wait = reset_at - time.time()
    if remaining < needed and 0 < wait <= _MAX_WAIT:
        _RATE.pop(model, None)
        _sleep(wait + 0.5, "waiting for your Groq token limit to reset", on_wait)


def _retry_after(exc, attempt: int) -> float:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        if headers is not None and headers.get("retry-after"):
            return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in ([0-9hms.]+)", str(exc))
    if m and _duration(m.group(1)):
        return _duration(m.group(1))
    return 10.0 * (attempt + 1)


def _chat(
    api_key: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    on_wait=None,
) -> str:
    client = Groq(api_key=api_key)
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model.lower() else {}
    needed = (len(system) + len(user)) // 3 + 800  # rough token need of this request
    raw_create = getattr(
        getattr(client.chat.completions, "with_raw_response", None), "create", None
    )

    def call(use_extra: bool):
        kw = dict(kwargs)
        if use_extra and extra:
            kw["extra_body"] = extra
        if raw_create is not None:  # gives us Groq's rate-limit headers
            raw = raw_create(**kw)
            _note_limits(model, raw.headers)
            return raw.parse()
        return client.chat.completions.create(**kw)

    resp, use_extra = None, bool(extra)
    for attempt in range(5):
        _pace(model, needed, on_wait)
        try:
            resp = call(use_extra)
            break
        except Exception as exc:  # noqa: BLE001
            if use_extra and "reasoning" in str(exc).lower():
                use_extra = False  # model does not accept the setting
                continue
            if "RateLimit" in type(exc).__name__ and attempt < 4:
                wait = _retry_after(exc, attempt)
                if wait > _MAX_WAIT:  # e.g. a daily limit: do not hang
                    raise
                _RATE.pop(model, None)
                _sleep(wait + 0.5, "Groq rate limit reached, retrying", on_wait)
                continue
            raise
    if resp is None:
        raise RuntimeError("The Groq request failed. Please try again.")

    text = resp.choices[0].message.content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise ValueError(
            "The model returned an empty answer (it may have used all its tokens "
            "thinking). Try again or pick a different model."
        )
    return text


def _extract_json(text: str):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _extract_list(text: str):
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


# ------------------------------------------------------------ keywords ----
_BAD_WORDS = re.compile(
    r"\b(remote|junior|senior|sr|jr|intern|internship|fresher|entry[\s-]?level|"
    r"job|jobs|hiring|vacancy|vacancies|wanted|urgent|required|needed)\b",
    re.I,
)

_KEYWORD_SYSTEM = """You turn a job seeker's background into search queries for a job board such as Indeed.

Each query must be a realistic JOB TITLE that employers actually write in job postings, 2 to 4 words, for example:
"React Developer", "Full Stack Developer", "MERN Stack Developer", "WordPress Developer", "Node.js Developer", "Frontend Developer".

Rules:
- Only job titles. Not sentences, not lists of skills, not single technologies on their own.
- Do not include locations, "remote", or seniority words (junior, senior, intern). Those are separate filters.
- No duplicates or near-duplicates. Order from best fit to weakest. Give 4 or 5 queries.
- Base them on the skills and roles the person actually mentions. Do not invent unrelated fields.
- "levels": choose from Intern, Junior, Mid, Senior. Fresher or under 2 years -> ["Intern","Junior"]; 2 to 5 years -> ["Junior","Mid"]; over 5 years -> ["Mid","Senior"].
- "remote": true only if the person clearly wants remote work, false if they clearly want on-site, otherwise null.

Answer with one JSON object and nothing else.
Example input: Fresher, know React and Node.js, want remote work
Example output: {"terms": ["React Developer", "MERN Stack Developer", "Full Stack Developer", "Node.js Developer", "Frontend Developer"], "levels": ["Intern", "Junior"], "remote": true}"""


def _clean_terms(raw_terms, avoid_words) -> list:
    avoid = [w.strip() for w in avoid_words if w and w.strip()]
    avoid_rx = (
        re.compile(r"\b(" + "|".join(re.escape(w) for w in avoid) + r")\b", re.I)
        if avoid
        else None
    )
    out, seen = [], set()
    for t in raw_terms:
        t = re.sub(r"\s+", " ", str(t)).strip(" \"'`.,;:-")
        words = t.split()
        if (
            not (2 <= len(words) <= 4 or t.lower().endswith(("js", ".js")))
            or len(t) > 40
        ):
            continue
        if (
            not re.search(r"[A-Za-z]", t)
            or _BAD_WORDS.search(t)
            or (avoid_rx and avoid_rx.search(t))
        ):
            continue
        if t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append(t)
    return out[:5]


def suggest_search(
    api_key: str,
    model: str,
    profile: str,
    resume: str = "",
    city: str = "",
    country: str = "",
) -> dict:
    user = ""
    if profile.strip():
        user += f"ABOUT ME:\n{_trim(profile, 1200)}\n\n"
    if resume.strip():
        user += f"MY RESUME (excerpt):\n{_trim(resume, 1800)}\n\n"
    user += "Return the JSON now."

    text = _chat(
        api_key, model, _KEYWORD_SYSTEM, user, max_tokens=2000, temperature=0.2
    )
    data = _extract_json(text)
    if not isinstance(data, dict):
        raise ValueError(
            "Could not read the AI answer. Try again or pick a different model."
        )

    raw_terms = data.get("terms") or data.get("keywords") or []
    if isinstance(raw_terms, str):
        raw_terms = [raw_terms]
    terms = _clean_terms(raw_terms, [city, country])
    if len(terms) < 2:
        raise ValueError(
            "The AI returned unusable keywords. Add more detail about your skills "
            "and the roles you want, or pick a different model."
        )
    levels = [
        l for l in data.get("levels", []) if l in ("Intern", "Junior", "Mid", "Senior")
    ]
    remote = data.get("remote")
    return {
        "terms": terms,
        "levels": levels,
        "remote": remote if isinstance(remote, bool) else None,
    }


# -------------------------------------------------- cover letter / email ----
KINDS = ["Cover letter", "Application email"]


def write_application(
    api_key: str, model: str, resume: str, job: dict, kind: str, note: str = ""
) -> str:
    if kind == "Application email":
        form = (
            "Write a short application email of 120-170 words. Start with a line 'Subject: ...', "
            "then a blank line, then the greeting, body and sign-off. Say the resume is attached."
        )
    else:
        form = (
            "Write a professional cover letter of 200-250 words in 3 short paragraphs."
        )

    system = (
        "You write job applications tailored to one specific job. From the resume, pick ONLY the "
        "skills, projects and experience that are relevant to this job's requirements and leave out "
        "everything else. Use concrete details from the resume (tools, projects, results). Never "
        "invent experience, employers, degrees or skills that are not in the resume, and do not "
        "mention requirements the candidate lacks. Use the candidate's name from the resume, or "
        "[Your Name] if there is none. Output only the final text, with no preamble or notes."
    )
    user = (
        f"{form}\n\nRESUME:\n{_trim(resume, RESUME_CHARS)}\n\n"
        f"JOB TITLE: {_trim(job.get('title'), 100)}\n"
        f"COMPANY: {_trim(job.get('company'), 80)}\n"
        f"JOB DESCRIPTION:\n{_trim(job.get('description'), JOB_CHARS)}"
    )
    if note.strip():
        user += f"\n\nExtra instruction from the candidate: {_trim(note, 300)}"
    return _chat(api_key, model, system, user, max_tokens=2500, temperature=0.5)


# --------------------------------------------- AI skill finding (any job) ----
SKILL_DESC_CHARS = (
    8000  # the whole posting is read (real postings are 1,000-8,000 characters)
)

_SKILL_SYSTEM = """You read one job posting and list the skills the employer is looking for. This works for any kind of job: software, marketing, healthcare, finance, trades, administration and so on.

Include the specific, concrete things a candidate would put on a CV to show they match the job:
- tools, software, platforms, systems and equipment
- technologies, programming languages, frameworks, libraries and databases
- methods, techniques, standards, regulations and domain knowledge
- certifications and licences
- spoken languages, only when the posting requires them

Rules:
- Each skill is a short name of 1 to 4 words, written the way professionals normally write it. Never a sentence, never a heading.
- Split lists into separate skills. "Strong understanding of algorithms, data structures, and statistical analysis" gives "Algorithms", "Data structures", "Statistical analysis". "Hands-on experience with Ahrefs, SEMrush and Google Search Console" gives "Ahrefs", "SEMrush", "Google Search Console".
- Use only what the posting asks for, or clearly implies through the work it describes. Do not add skills from your own knowledge.
- Skip job titles, company names, degrees, years of experience, salary, benefits, locations, working hours, and generic soft skills such as communication or teamwork.
- No duplicates. Keep every distinct skill, usually 5 to 30 per posting.

Answer with one JSON object and nothing else: {"skills": ["Python", "SQL"]}"""


def _skill_items(data):
    """JSON answer -> list of skill names, or None if the shape is wrong."""
    if isinstance(data, dict):
        data = data.get("skills", data.get("Skills"))
    if not isinstance(data, list):
        return None
    out, seen = [], set()
    for item in data:
        if isinstance(item, dict):
            item = item.get("skill") or item.get("name")
        name = re.sub(r"\s+", " ", str(item or "")).strip(" \t\"'")
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out[:60]


def find_skills(api_key: str, model: str, title, description, on_wait=None) -> list:
    """The AI reads one posting and returns the skills it asks for."""
    user = f"JOB TITLE: {_trim(title, 120)}\n\nJOB POSTING:\n{_trim(description, SKILL_DESC_CHARS)}"
    for max_tokens in (1500, 4000):  # second try gives reasoning models more room
        text = _chat(api_key, model, _SKILL_SYSTEM, user, max_tokens, 0.0, on_wait)
        skills = _skill_items(_extract_json(text))
        if skills is None:
            skills = _skill_items(_extract_list(text))
        if skills is not None:
            return skills
    raise ValueError(
        "Could not read the AI answer for this job. Try again or pick a different model."
    )


def match_resume(
    api_key: str, model: str, resume: str, skills: list, on_wait=None
) -> set:
    """Which of these skills does the resume show? Understands synonyms and wording."""
    skills = list(skills)[:60]
    system = (
        "You compare a candidate's resume with a numbered list of skills. A skill counts as shown "
        "when the resume clearly demonstrates it, including equivalent wording (for example "
        "'RESTful services' shows 'REST APIs'). A different but related tool does not count. "
        'Answer with one JSON object and nothing else: {"has": [numbers of the skills shown]}'
    )
    lines = "\n".join(f"{n}. {s}" for n, s in enumerate(skills, 1))
    user = f"RESUME:\n{_trim(resume, RESUME_CHARS)}\n\nSKILLS:\n{lines}"
    data = _extract_json(_chat(api_key, model, system, user, 2500, 0.0, on_wait))
    if not isinstance(data, dict) or not isinstance(data.get("has"), list):
        raise ValueError(
            "Could not read the AI answer. Try again or pick a different model."
        )
    out = set()
    for n in data["has"]:
        try:
            n = int(n)
        except (TypeError, ValueError):
            continue
        if 1 <= n <= len(skills):
            out.add(skills[n - 1])
    return out


# ------------------------------------------------------------ CV advice ----
_REVISED_HEADING = re.compile(
    r"^\W*(?:(?:cv|resume)\s+(?:revised|rewritten|updated)|(?:revised|rewritten|updated)\s+(?:cv|resume))",
    re.I,
)


def _clean_advice(text: str) -> str:
    """Drop any 'revised CV' section and decorative separator lines the model may add."""
    lines = []
    for line in text.splitlines():
        if _REVISED_HEADING.match(line.strip()):
            break
        stripped = re.sub(r"[_\s]", "", line)
        if len(line.strip()) >= 3 and not re.search(r"\w", stripped):
            continue  # ----, ____, ***, === and similar
        lines.append(line)
    return "\n".join(lines).strip()


def cv_advice(api_key: str, model: str, resume: str, skills: list, n_jobs: int) -> str:
    """skills: list of (name, percent_of_jobs) taken from the jobs the user picked."""
    system = (
        "You are a career coach comparing a candidate's CV with skills that real job postings ask "
        "for. Use ONLY the data provided and never claim the candidate has a skill that is not in "
        "their resume. Decide yourself from the resume text which skills the candidate has. Be "
        "specific and concise, at most 250 words, in markdown with exactly these three sections and "
        "nothing else:\n"
        "**Strengths to highlight** (in-demand skills they already have and how to show them),\n"
        "**Skills to learn first** (an ordered list of missing in-demand skills, one short reason "
        "each, based on the percentages),\n"
        "**CV edits** (3 to 5 concrete bullet points).\n"
        "Do NOT write a revised or rewritten CV. Do not add horizontal lines, separators or "
        "any extra sections."
    )
    lines = [f"{name}: {share}% of jobs" for name, share in skills]
    has_resume = bool(resume.strip())
    user = (
        f"Skills asked for across {n_jobs} selected job postings:\n"
        + "\n".join(lines)
        + "\n\nRESUME:\n"
        + (_trim(resume, RESUME_CHARS) if has_resume else "(not provided)")
    )
    return _clean_advice(
        _chat(api_key, model, system, user, max_tokens=2500, temperature=0.4)
    )
