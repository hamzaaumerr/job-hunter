# 🔎 Job Hunter

Streamlit app that searches Indeed (via [JobSpy](https://github.com/Bunsly/JobSpy)) and writes tailored cover letters or application emails with Groq.

## Features
- Indeed search with filters: keywords, city, country, remote, date posted, experience level (intern / junior / mid / senior), optional excluded title words
- Seniority detection from the title and the years of experience in the description
- CSV export
- With a Groq API key: pick any chat model available to your key, get keyword suggestions, and generate a **cover letter** or **application email** from your resume, using only the parts of the resume that are relevant to the selected job

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Python 3.10+ required (3.11 recommended). Get a free key at https://console.groq.com, paste it in the sidebar, then choose a model from the list that loads. Or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.

## Notes
- Indeed may block or rate limit scrapers. Keep to 3-5 keywords and run locally if possible (cloud IPs are blocked more often).
- Never commit your API key. `.streamlit/secrets.toml` is in `.gitignore`.
