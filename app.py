"""Job Hunter - Indeed job search, skills in demand, and AI-written applications (Groq)."""

from __future__ import annotations

import hashlib
import os

import pandas as pd
import streamlit as st

import ai
import job_filters as jf
import skills as sk
from scraper import COUNTRIES, scrape_indeed

st.set_page_config(page_title="Job Hunter", page_icon="🔎", layout="wide")


POSTED = {
    "Last 24 hours": 24,
    "Last 3 days": 72,
    "Last 7 days": 168,
    "Last 14 days": 336,
    "Last 30 days": 720,
    "Any time": None,
}

# ------------------------------------------------------------ state setup --
defaults = {
    "keywords": "full stack developer, react developer, MERN",
    "city": "Lahore",
    "country": "Pakistan",
    "remote_only": False,
    "posted_label": "Last 7 days",
    "levels": ["Intern", "Junior", "Mid"],
    "include_unspecified": True,
    "exclude_words": "",
    "per_term": 30,
    "resume_text": "",
    "job_skills_v4": {},  # job_url -> skills the AI found in that posting
    "resume_match": {},  # (resume hash, skill) -> does the resume show it
    "skills_notice": [],  # messages to show after the page refreshes (errors, partial runs)
    "raw_df": None,
    "errors": [],
    "letters": {},
    "advice": {},
    "ai_msg": None,
    "models": [],
    "model_err": None,
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


# ---------------------------------------------------------------- helpers --
def get_api_key() -> str:
    key = (st.session_state.get("api_key") or "").strip()
    if key:
        return key
    try:
        key = str(st.secrets.get("GROQ_API_KEY", "") or "")
    except Exception:  # no secrets file
        key = ""
    return key or os.environ.get("GROQ_API_KEY", "")


def groq_error(exc: Exception) -> str:
    name = type(exc).__name__
    if "RateLimit" in name:
        return (
            "Groq rate limit reached for your plan (a daily limit can last hours). "
            "Wait and try again, or choose another model: each model has its own limits."
        )
    if "Authentication" in name or "PermissionDenied" in name:
        return "Groq rejected the API key. Check that it is correct."
    return f"Groq error ({name}): {exc}"


def ai_ready():
    """Return ((key, model), None) or (None, error_message)."""
    key, model = get_api_key(), st.session_state.get("model")
    if not key:
        return None, "Add your Groq API key in the sidebar."
    if not model:
        return None, "Select a model in the sidebar."
    return (key, model), None


def parse_terms(text: str) -> list:
    seen, out = set(), []
    for part in text.replace("\n", ",").split(","):
        p = part.strip()
        if p and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out


def resume_hash() -> str:
    return hashlib.md5(st.session_state.resume_text.strip().encode()).hexdigest()[:10]


def resume_matches(skill_names: list, resume: str) -> set:
    """Which skills does the resume show? The AI judges it (synonyms, wording); if the AI
    is not available, plain text search is used instead."""
    rh = resume_hash()
    cache = st.session_state.resume_match
    todo = [x for x in skill_names if (rh, sk.normalize(x)) not in cache]
    if todo:
        ready, _ = ai_ready()
        if ready:
            try:
                with st.spinner("Checking your resume..."):
                    has = ai.match_resume(ready[0], ready[1], resume, todo)
                for x in todo:
                    cache[(rh, sk.normalize(x))] = x in has
            except Exception as exc:  # noqa: BLE001
                st.caption(
                    "The AI could not read your resume this time "
                    f"({str(exc)[:80]}), so plain text matching is used."
                )
    return {
        x
        for x in skill_names
        if cache.get((rh, sk.normalize(x)), sk.in_text(x, resume))
    }


# -------------------------------------------------------------- callbacks --
def cb_reset_models():
    st.session_state.models = []
    st.session_state.model_err = None
    st.session_state.model = None


def cb_suggest():
    st.session_state.ai_msg = None
    ready, err = ai_ready()
    profile = st.session_state.get("profile_text", "").strip()
    resume = st.session_state.get("resume_text", "").strip()
    if err:
        st.session_state.ai_msg = ("error", err)
        return
    if len(profile) < 10 and len(resume) < 30:
        st.session_state.ai_msg = (
            "error",
            "Describe yourself below or add your resume first.",
        )
        return
    try:
        res = ai.suggest_search(
            ready[0],
            ready[1],
            profile,
            resume,
            st.session_state.city,
            st.session_state.country,
        )
        st.session_state.keywords = ", ".join(res["terms"])
        if res["levels"]:
            st.session_state.levels = res["levels"]
        if res["remote"] is not None:
            st.session_state.remote_only = res["remote"]
        st.session_state.ai_msg = (
            "success",
            "Keywords and filters updated. Review them, then search.",
        )
    except Exception as exc:  # noqa: BLE001
        # ValueError = our own readable message (bad AI output); anything else is a Groq/API error
        st.session_state.ai_msg = (
            "error",
            str(exc) if isinstance(exc, ValueError) else groq_error(exc),
        )


def cb_resume_upload():
    f = st.session_state.get("resume_file")
    if f is None:
        return
    try:
        if f.name.lower().endswith(".pdf"):
            from pypdf import PdfReader

            text = "\n".join((p.extract_text() or "") for p in PdfReader(f).pages)
        else:
            text = f.getvalue().decode("utf-8", errors="ignore")
        st.session_state.resume_text = text.strip()
    except Exception as exc:  # noqa: BLE001
        st.session_state.ai_msg = ("error", f"Could not read the file: {exc}")


# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.header("🔍 Search")

    with st.expander("✨ AI keyword helper"):
        st.caption(
            "Uses what you write below and your resume (if added) to suggest job titles."
        )
        st.text_area(
            "Describe yourself and what you want",
            key="profile_text",
            placeholder="Fresher, know React, Node.js and MongoDB, looking for web developer roles",
            height=90,
        )
        st.button("Suggest keywords", on_click=cb_suggest)
        if st.session_state.ai_msg:
            kind, msg = st.session_state.ai_msg
            (st.success if kind == "success" else st.error)(msg)

    st.text_input("Job keywords (comma separated, max 5)", key="keywords")
    c1, c2 = st.columns(2)
    c1.text_input("City", key="city", help="Leave empty to search the whole country")
    c2.selectbox("Country", COUNTRIES, key="country")
    st.checkbox(
        "Remote only",
        key="remote_only",
        help="Works together with City and Country: with a city set, remote jobs are "
        "searched in that city and across the whole country.",
    )
    st.selectbox("Job posted", list(POSTED), key="posted_label")
    st.multiselect("Experience level", jf.LEVELS, key="levels")
    st.checkbox(
        "Include jobs with unclear level",
        key="include_unspecified",
        help="Many postings never state a level. Untick to be strict.",
    )
    st.text_input(
        "Exclude titles containing (optional)",
        key="exclude_words",
        placeholder="sales, marketing",
        help="Comma separated words, matched against the job title.",
    )
    st.slider("Results per keyword", 10, 100, key="per_term", step=10)
    search_clicked = st.button("🚀 Search jobs", type="primary")

    st.divider()
    st.header("🤖 Groq")
    st.text_input(
        "Groq API key",
        type="password",
        key="api_key",
        on_change=cb_reset_models,
        help="Free key at console.groq.com. Not stored anywhere.",
    )

    key = get_api_key()
    if key and not st.session_state.models and not st.session_state.model_err:
        with st.spinner("Loading models..."):
            try:
                st.session_state.models = ai.list_models(key)
                if not st.session_state.models:
                    st.session_state.model_err = (
                        "No chat models were returned for this key."
                    )
            except Exception as exc:  # noqa: BLE001
                st.session_state.model_err = groq_error(exc)

    if st.session_state.model_err:
        st.error(st.session_state.model_err)
        st.button("Retry loading models", on_click=cb_reset_models)
    st.selectbox(
        "Model",
        st.session_state.models,
        index=None,
        placeholder=(
            "Select a model" if st.session_state.models else "Enter your API key first"
        ),
        key="model",
        disabled=not st.session_state.models,
    )

# ------------------------------------------------------------------ search --
if search_clicked:
    terms = parse_terms(st.session_state.keywords)[:5]
    if not terms:
        st.sidebar.error("Enter at least one keyword.")
    else:
        bar = st.progress(0.0, text="Starting...")
        raw, errors = scrape_indeed(
            terms=terms,
            city=st.session_state.city,
            country=st.session_state.country,
            hours_old=POSTED[st.session_state.posted_label],
            results_wanted=st.session_state.per_term,
            remote_only=st.session_state.remote_only,
            progress=lambda frac, msg: bar.progress(
                min(frac, 1.0), text=f"Searching: {msg}"
            ),
        )
        bar.empty()
        st.session_state.raw_df = jf.enrich(raw)
        st.session_state.errors = errors

# -------------------------------------------------------------------- main --
st.title("🔎 Job Hunter")

with st.expander("👤 My resume (used for applications and skill gap)"):
    st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        key="resume_file",
        on_change=cb_resume_upload,
    )
    st.text_area("...or paste it here", key="resume_text", height=160)

raw_df = st.session_state.raw_df
if raw_df is None:
    st.info("Set your filters in the sidebar and click **Search jobs**.")
    st.stop()

if st.session_state.errors:
    with st.expander(f"⚠️ {len(st.session_state.errors)} request(s) failed"):
        for e in st.session_state.errors:
            st.write("•", e)
        st.caption(
            "Usually Indeed blocking or rate limiting. Try fewer keywords or wait a few minutes."
        )

if raw_df.empty:
    st.warning(
        "No jobs found. Try a wider time range, a different keyword, or leave the city empty."
    )
    st.stop()

# filters are applied to stored results, so changing them does not re-scrape
filtered = jf.apply_filters(
    raw_df,
    levels=st.session_state.levels,
    include_unspecified=st.session_state.include_unspecified,
    remote_only=st.session_state.remote_only,
    exclude_words=st.session_state.exclude_words.split(","),
    max_age_hours=POSTED[st.session_state.posted_label],
)

m1, m2, m3 = st.columns(3)
m1.metric("Scraped (unique)", len(raw_df))
m2.metric("After your filters", len(filtered))
m3.metric("Remote", int(filtered["remote"].sum()) if len(filtered) else 0)

if filtered.empty:
    st.warning(
        "Nothing matches your filters. Try including unclear levels or more experience levels."
    )
    st.stop()

view = filtered.sort_values("posted", ascending=False, na_position="last").reset_index(
    drop=True
)
tab_jobs, tab_skills = st.tabs(["💼 Jobs", "📈 Skills in demand"])

# ===================================================================== JOBS ==
with tab_jobs:
    cols = [
        "title",
        "company",
        "location",
        "level",
        "remote",
        "posted",
        "salary",
        "job_url",
    ]
    st.caption(
        "Tick rows with the checkbox at the start of each row. **One job:** description and "
        "application writer. **Several jobs:** the Skills in demand tab analyses only those."
    )
    event = st.dataframe(
        view[cols],
        hide_index=True,
        height=430,
        on_select="rerun",
        selection_mode="multi-row",
        column_config={
            "job_url": st.column_config.LinkColumn("Link", display_text="Open ↗"),
            "posted": st.column_config.DateColumn("Posted", format="DD MMM YYYY"),
            "remote": st.column_config.CheckboxColumn("Remote"),
            "title": st.column_config.TextColumn("Title", width="large"),
        },
    )
    selected = list(event.selection.rows) if event and event.selection else []

    st.download_button(
        "⬇️ Download results (CSV)",
        view.drop(columns=["posted", "source"], errors="ignore")
        .to_csv(index=False)
        .encode("utf-8-sig"),
        file_name="jobs.csv",
        mime="text/csv",
    )

    if len(selected) > 1:
        st.info(
            f"{len(selected)} jobs selected. Open the **📈 Skills in demand** tab to see what "
            "these jobs ask for, or select just one job to write an application."
        )
    elif len(selected) == 1:
        job = view.iloc[selected[0]]
        st.divider()
        st.subheader(str(job["title"]))
        st.write(
            f"**{job['company']}** · {job['location']} · {job['level']}"
            + (" · Remote" if job["remote"] else "")
            + (f" · {job['salary']}" if job["salary"] else "")
        )
        st.link_button("Open job posting ↗", str(job["job_url"]))

        desc = str(job["description"]) if pd.notna(job["description"]) else ""
        with st.expander("Job description", expanded=True):
            st.markdown(desc[:6000] if desc else "_No description available._")

        st.markdown("#### ✍️ Write my application")
        kind = st.radio("What should I write?", ai.KINDS, horizontal=True)
        note = st.text_input(
            "Extra instruction (optional)",
            placeholder="e.g. mention I can start immediately",
        )
        lkey = (job["job_url"], resume_hash(), kind, note.strip())

        if st.button(f"Generate {kind.lower()}"):
            ready, err = ai_ready()
            if err:
                st.error(err)
            elif len(st.session_state.resume_text.strip()) < 30:
                st.error("Add your resume above first.")
            else:
                try:
                    with st.spinner("Writing..."):
                        st.session_state.letters[lkey] = ai.write_application(
                            ready[0],
                            ready[1],
                            st.session_state.resume_text,
                            job.to_dict(),
                            kind,
                            note,
                        )
                except Exception as exc:  # noqa: BLE001
                    st.error(groq_error(exc))

        text = st.session_state.letters.get(lkey)
        if text:
            st.text_area(
                "Edit and copy",
                text,
                height=300,
                key="out_" + hashlib.md5((str(lkey) + text).encode()).hexdigest()[:8],
            )
            st.download_button(
                "Download as .txt",
                text,
                file_name=kind.lower().replace(" ", "_") + ".txt",
            )

# ================================================================== SKILLS ==
with tab_skills:
    n_sel = len(selected)
    scope = st.radio(
        "Analyse",
        ["Jobs I selected", "All jobs shown"],
        index=0 if n_sel else 1,
        horizontal=True,
    )
    st.caption(
        "The AI reads each job description and lists the skills it asks for. "
        "This works for any kind of job."
    )
    for (
        kind,
        msg,
    ) in st.session_state.skills_notice:  # left over from the run that just ended
        getattr(st, kind)(msg)
    st.session_state.skills_notice = []

    if scope == "Jobs I selected" and not n_sel:
        st.info(
            "Tick the jobs you care about in the **💼 Jobs** tab (checkbox at the start of each "
            "row), then come back here. Only those jobs will be analysed."
        )
    else:
        pool = view.iloc[selected] if scope == "Jobs I selected" else view

        def has_desc(d) -> bool:
            return pd.notna(d) and len(str(d).strip()) >= 80

        total_picked = len(pool)
        pool = pool[pool["description"].map(has_desc)]
        no_desc = total_picked - len(pool)

        if pool.empty:
            st.warning("None of these jobs has a description to analyse.")
        else:
            if no_desc > 0:
                st.caption(
                    f"{no_desc} job skipped because they have no description."
                )
            cache = st.session_state.job_skills_v4
            todo = [r for _, r in pool.iterrows() if r["job_url"] not in cache]

            if todo:
                st.info(
                    f"{len(todo)} job not analysed yet. The AI reads each posting separately "
                    "(one Groq request per job). If your plan's rate limit is reached, the app "
                    "waits automatically and then continues."
                )
                if st.button(f"🔍 Find skills with AI ({len(todo)} job"):
                    ready, err = ai_ready()
                    if err:
                        st.error(err)
                    else:
                        bar = st.progress(0.0, text="Starting...")
                        progress = {"done": 0}

                        def on_wait(seconds, why):
                            bar.progress(
                                progress["done"] / len(todo),
                                text=f"Waiting {seconds:.0f}s: {why}...",
                            )

                        failed, stopped, notices = 0, False, []
                        for i, r in enumerate(todo):
                            progress["done"] = i
                            bar.progress(
                                i / len(todo),
                                text=f"Reading job {i + 1} of {len(todo)}: {str(r['title'])[:45]}",
                            )
                            try:
                                cache[r["job_url"]] = ai.find_skills(
                                    ready[0],
                                    ready[1],
                                    r["title"],
                                    r["description"],
                                    on_wait=on_wait,
                                )
                            except ValueError:
                                failed += 1  # unreadable answer: skip this job
                            except Exception as exc:  # noqa: BLE001
                                notices.append(("error", groq_error(exc)))
                                stopped = True
                                break
                        bar.empty()
                        done_n = sum(1 for r in todo if r["job_url"] in cache)
                        if failed or stopped:
                            notices.append(
                                (
                                    "warning",
                                    f"{done_n} of {len(todo)} job analysed and "
                                    "saved. Click the button again to continue with the rest.",
                                )
                            )
                        st.session_state.skills_notice = notices
                        st.rerun()  # redraw: counts, message and button now match the cache
            else:
                st.success(f"All {len(pool)} job analysed.")
                if st.button("🔄 Analyse again with the current model"):
                    for u in pool["job_url"]:
                        cache.pop(u, None)
                    st.rerun()

            # jobs with no skills at all are not counted, so they cannot skew the percentages
            lists_all = [cache[u] for u in pool["job_url"] if u in cache]
            lists = [l for l in lists_all if l]
            empty_n = len(lists_all) - len(lists)
            stats_all = sk.aggregate(lists)

            if not lists_all:
                st.info("Click **Find skills with AI** to read these job descriptions.")
            elif not lists:
                st.info("The AI found no skills in these descriptions.")
            else:
                n_jobs = len(lists)
                if empty_n:
                    st.caption(f"{empty_n} job had no skills and are not counted.")
                min_jobs = 1
                if n_jobs > 1:
                    min_jobs = st.number_input(
                        "Only show skills asked for in at least this many jobs",
                        1,
                        n_jobs,
                        2 if n_jobs >= 8 else 1,
                        help="Raise it to hide one-off items and see what is really in demand.",
                    )
                stats = stats_all[stats_all["jobs"] >= min_jobs].reset_index(drop=True)
                if stats.empty:
                    stats = stats_all
                    st.caption("No skill reached that number, so all skills are shown.")
                resume = st.session_state.resume_text
                has_resume = len(resume.strip()) > 30
                mine = (
                    resume_matches(list(stats["skill"].head(40)), resume)
                    if has_resume
                    else set()
                )

                st.markdown(f"#### 📈 Skills asked for in {n_jobs} job")
                if n_jobs < 5:
                    st.warning(
                        "Very small sample. Select more jobs for reliable percentages."
                    )
                table = stats.head(40).rename(
                    columns={"skill": "Skill", "jobs": "Jobs", "share": "% of jobs"}
                )
                if has_resume:
                    table["In my resume"] = table["Skill"].map(
                        lambda x: "✅" if x in mine else "❌"
                    )
                st.dataframe(
                    table,
                    hide_index=True,
                    column_config={
                        "% of jobs": st.column_config.ProgressColumn(
                            "% of jobs", min_value=0, max_value=100, format="%d"
                        )
                    },
                )

                top = stats.head(25)
                st.markdown("#### 🎯 Skill gap")
                if not has_resume:
                    st.info(
                        "Add your resume above to see which of these skills you already have "
                        "and which are missing."
                    )
                else:
                    have = top[top["skill"].isin(mine)].head(10)
                    missing = top[~top["skill"].isin(mine)].head(10)
                    g1, g2 = st.columns(2)
                    with g1:
                        st.markdown("**✅ Asked for and in your resume**")
                        st.write(
                            ", ".join(
                                f"{r.skill} ({r.share}%)" for r in have.itertuples()
                            )
                            or "None yet"
                        )
                    with g2:
                        st.markdown("**⚠️ Asked for but not found in your resume**")
                        st.write(
                            ", ".join(
                                f"{r.skill} ({r.share}%)" for r in missing.itertuples()
                            )
                            or "Nothing missing"
                        )
                    st.caption(
                        "If you already know a missing skill, add it to your CV. If not, the "
                        "highest percentages are the best ones to learn first."
                    )

                st.markdown("#### 💡 CV advice")
                akey = (resume_hash(), tuple(stats["skill"].head(20)), n_jobs)
                if st.button("Get CV advice from this data"):
                    ready, err = ai_ready()
                    if err:
                        st.error(err)
                    else:
                        payload = [
                            (r.skill, r.share) for r in stats.head(20).itertuples()
                        ]
                        try:
                            with st.spinner("Analysing..."):
                                st.session_state.advice[akey] = ai.cv_advice(
                                    ready[0],
                                    ready[1],
                                    resume if has_resume else "",
                                    payload,
                                    n_jobs,
                                )
                        except Exception as exc:  # noqa: BLE001
                            st.error(groq_error(exc))
                if st.session_state.advice.get(akey):
                    st.markdown(st.session_state.advice[akey])

            with st.expander("🔎 What the AI found in each job"):
                detail = [
                    {
                        "Job": f"{r['title']} - {r['company']}",
                        "Skills": (
                            "not analysed yet"
                            if r["job_url"] not in cache
                            else (", ".join(cache[r["job_url"]]) or "(none)")
                        ),
                    }
                    for _, r in pool.iterrows()
                ]
                st.dataframe(pd.DataFrame(detail), hide_index=True)
