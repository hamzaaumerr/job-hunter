from __future__ import annotations

import time

import pandas as pd

COUNTRIES = [
    "Pakistan",
    "India",
    "United Arab Emirates",
    "Saudi Arabia",
    "Qatar",
    "Kuwait",
    "Bahrain",
    "Oman",
    "Egypt",
    "Turkey",
    "Malaysia",
    "Singapore",
    "Indonesia",
    "Philippines",
    "Vietnam",
    "Thailand",
    "Japan",
    "South Korea",
    "China",
    "Hong Kong",
    "Taiwan",
    "Australia",
    "New Zealand",
    "USA",
    "Canada",
    "Mexico",
    "Brazil",
    "Argentina",
    "Chile",
    "Colombia",
    "UK",
    "Ireland",
    "France",
    "Germany",
    "Netherlands",
    "Belgium",
    "Luxembourg",
    "Switzerland",
    "Austria",
    "Italy",
    "Spain",
    "Portugal",
    "Sweden",
    "Norway",
    "Denmark",
    "Finland",
    "Poland",
    "Czech Republic",
    "Hungary",
    "Romania",
    "Greece",
    "Ukraine",
    "Israel",
    "South Africa",
    "Nigeria",
    "Morocco",
]

DELAY_SECONDS = 3.0


def build_locations(city: str, country: str, remote_only: bool) -> list:
    """Locations to search.

    Remote jobs are rarely tied to a city, so when 'remote only' is on and a
    city is given, we search the city AND the whole country. That way city,
    country and remote all work together.
    """
    city = (city or "").strip()
    if not city:
        return [country]
    if remote_only:
        return [f"{city}, {country}", country]
    return [f"{city}, {country}"]


def scrape_indeed(
    terms, city, country, hours_old, results_wanted, remote_only=False, progress=None
):
    """Return (raw_dataframe, list_of_error_strings)."""
    from jobspy import scrape_jobs

    locations = build_locations(city, country, remote_only)
    jobs_to_run = [(t, loc) for t in terms for loc in locations]
    frames, errors = [], []

    for i, (term, location) in enumerate(jobs_to_run):
        query = (
            f"{term} remote" if remote_only and "remote" not in term.lower() else term
        )
        kwargs = dict(
            site_name=["indeed"],
            search_term=query,
            location=location,
            results_wanted=int(results_wanted),
            country_indeed=country,
            description_format="markdown",
            verbose=0,
        )
        if hours_old:
            kwargs["hours_old"] = int(hours_old)
        try:
            df = scrape_jobs(**kwargs)
            if df is not None and not df.empty:
                df = df.copy()
                df["search_term"] = term
                frames.append(df)
        except Exception as exc:
            errors.append(f"'{term}' in {location}: {exc}")

        if progress:
            progress((i + 1) / len(jobs_to_run), f"{term} · {location}")
        if i < len(jobs_to_run) - 1:
            time.sleep(DELAY_SECONDS)

    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return raw, errors
