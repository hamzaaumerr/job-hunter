# 🔎 Job Hunter
A Streamlit app that searches Indeed for jobs, finds which skills the postings ask for and uses a [Groq](https://groq.com/) LLM to write cover letters and application emails from your resume.

## Live Demo
[https://ai-job-hunting.streamlit.app/](https://ai-job-hunting.streamlit.app/)

No setup needed. Enter your own Groq API key in the sidebar and run it in the browser. Indeed blocks cloud servers more often than home connections, so for reliable searches run the app locally (see Setup).

## Features
- Search Indeed with filters: keywords, city, country, remote, date posted, experience level (intern / junior / mid / senior) and optional excluded title words
- City, country and remote work together: with a city set, remote jobs are searched in that city and across the whole country
- Seniority detected locally from the job title and the years of experience in the description, no AI needed
- Bring your own Groq API key, entered in the sidebar and never stored
- Models are fetched from your key and you pick any available chat model from a dropdown
- **AI keyword helper**: describe yourself (and add your resume) and get job title keywords, experience levels and a remote setting
- **Skills in demand**: tick the jobs you care about and the AI reads each posting and lists the skills it asks for, for any kind of job. See how many jobs ask for each skill and which ones are missing from your resume
- **CV advice** based on the skills in demand, without rewriting your CV
- **Cover letter or application email** for the selected job, using only the parts of your resume that are relevant to it
- Automatic handling of Groq rate limits: the app reads Groq's limit headers, waits when needed and retries after a 429. Finished jobs are saved, so a retry only does the remaining ones
- Resume as PDF or TXT upload or pasted text
- CSV download of the results, including job descriptions

## Setup 
Requires Python 3.10+ and a [Groq API key](https://console.groq.com/keys) (the key is only needed for the AI features, searching works without it).
 
```bash
git clone https://github.com/hamzaaumerr/job-hunter.git
cd job-hunter
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Usage
1. (Optional) Enter your Groq API key in the sidebar and choose a model from the list that loads.
2. Add your resume in the **My resume** section: upload a PDF or TXT, or paste the text.
3. Enter job keywords (or use the **AI keyword helper**), set city, country and filters, then click **Search jobs**.
4. Tick rows in the table (checkbox at the start of each row):
   - **One job**: read the description and generate a cover letter or application email.
   - **Several jobs**: open the **Skills in demand** tab and click **Find skills with AI**.
5. Click **Download results (CSV)** to keep the jobs.
**Output:** the Skills tab shows one row per skill:

| Column | Description |
|---|---|
| Skill | Skill name found by the AI in the job descriptions (variants like React / React.js are merged) |
| Jobs | Number of analysed jobs that ask for it |
| % of jobs | Share of the analysed jobs that ask for it |
| In my resume | ✅ or ❌, judged by the AI from your resume (shown when a resume is added) |
 
The CSV contains all columns returned by JobSpy (title, company, location, job_url, description, date_posted, ...) plus `level`, `remote`, `salary` and `search_term`.

## Settings
| Setting | Description |
|---|---|
| Job keywords | Comma separated, max 5. Each keyword is a separate Indeed request |
| City / Country | Leave the city empty to search the whole country. Countries are the ones Indeed supports through JobSpy |
| Remote only | Adds "remote" to the search and keeps only jobs detected as remote |
| Job posted | Last 24 hours, 3, 7, 14, 30 days or any time |
| Experience level | Intern, Junior, Mid, Senior. Detected from the title and the years of experience in the description |
| Include jobs with unclear level | Many postings never state a level. Untick to be strict |
| Exclude titles containing | Optional, comma separated words matched against the job title |
| Results per keyword | 10 to 100 results from Indeed per keyword |
| Groq API key / Model | Needed only for the AI features. Models are loaded from your key, nothing is preselected |
| Analyse (Skills tab) | **Jobs I selected** or **All jobs shown** |
| Minimum jobs (Skills tab) | Only show skills asked for in at least this many jobs. Raise it to hide one-off items |

Each Groq model has its own limits, so [check your limits](https://console.groq.com/settings/limits). The app follows them automatically.

## Troubleshooting
| Problem | Fix |
|---|---|
| No jobs found or requests fail | Indeed may be blocking or rate limiting you. Use fewer keywords, wait a few minutes, widen "Job posted", leave the city empty, or run the app locally instead of in the cloud |
| "Nothing matches your filters" | Include jobs with unclear level or select more experience levels |
| Model list is empty or shows an error | Check the API key and click **Retry loading models** |
| "Groq rate limit reached" | Short limits are waited out automatically. A daily limit can last hours, so choose another model (each has its own limits) or try later |
| "N of M job(s) analysed and saved. Click the button again" | A request failed. Click the button again and only the remaining jobs are analysed |
| Skills tab says "not analysed yet" | Click **Find skills with AI**. Jobs without a description are skipped |
| Empty or unreadable AI answer | Click again or pick a different model. Reasoning models can run out of tokens while thinking |
| Downloaded CSV has no descriptions | Use the **Download results (CSV)** button below the table. The table's own toolbar download only exports the visible columns |
| Install error for `python-jobspy` | Use Python 3.10+ and run `pip install -U python-jobspy` |

## Limitations
- Only Indeed is searched and scraping can be blocked or rate limited at any time.
- Level and remote detection use the job text, so some jobs stay "unclear".
- Skills are found by an LLM and can be wrong. The **What the AI found in each job** panel lets you spot check them.
- The AI reads one job per request, so large selections take longer on small Groq plans.
- PDF resumes must contain real text. Scanned images are not read.
- Results live in the browser session only. Download the CSV when finished, because refreshing the page clears results and analysed skills.

## Privacy 
- The API key is held in memory for the session and sent only to Groq.
- Job descriptions are sent to Groq for skill finding. Your resume text is also sent when you use the keyword helper, resume matching, CV advice or cover letters and emails.
- Job searches go from your machine (or the server running the app) to Indeed through JobSpy.
- Respect Indeed's terms of use and applicable privacy laws when collecting data.