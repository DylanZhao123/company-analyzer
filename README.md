# Company Analyzer

Uses Perplexity AI (with live web search) to research companies extracted from a job-scraper Excel output. For each company with a minimum number of job postings, it determines:

- Whether the company is a Chinese overseas company (HQ in China, operating abroad)
- Whether the company has received Chinese investment
- The company's industry and size

Results are consolidated into a report and a filtered Excel of jobs at China-connected companies.

## Features

- Batch processing: analyze 5 companies per API call to reduce cost
- Single-file or folder-batch mode
- Interim saves every N companies (safe to interrupt)
- Markdown analysis report
- Filters and exports jobs at China-related companies

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your Perplexity API key to .env
```

## Configuration

Edit `config.py`:

| Setting | Description |
|---|---|
| `BATCH_MODE` | `True` = process all .xlsx in a folder; `False` = single file |
| `TARGET_JOBS_FILE` | Path to a single Excel file (BATCH_MODE=False) |
| `TARGET_FOLDER` | Folder containing Excel files (BATCH_MODE=True) |
| `MIN_JOBS_THRESHOLD` | Minimum job count to include a company in analysis |
| `BATCH_SIZE` | Companies per Perplexity API call |

## Usage

```bash
python main.py
```

## Output

Per input file, a subfolder `analysis_<filename>/` is created containing:

| File | Contents |
|---|---|
| `companies_statistics.xlsx` | Job count per company |
| `companies_analysis.xlsx` | Perplexity AI analysis results |
| `china_related_jobs.xlsx` | Full job records for China-connected companies |
| `analysis_report.md` | Summary report |

## Notes

- Perplexity's `sonar` model has built-in web search — no additional setup needed.
- Already-analyzed folders are skipped in batch mode.
- Rate limits: configured in `config.py` (`AI_RATE_LIMIT_PER_MINUTE`, `AI_DAILY_LIMIT`).
