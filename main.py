# -*- coding: utf-8 -*-
"""
Company Analyzer — uses Perplexity AI to research companies.

For each company with >= MIN_JOBS_THRESHOLD postings in the input Excel file,
the tool queries whether the company is a Chinese overseas company or has
Chinese investment, and classifies its industry and size.

Results:
  companies_statistics.xlsx  — job count per company
  companies_analysis.xlsx    — AI analysis results
  china_related_jobs.xlsx    — jobs at China-connected companies
  analysis_report.md         — summary report

Usage:
  1. Edit config.py — set TARGET_JOBS_FILE or TARGET_FOLDER, fill in PERPLEXITY_API_KEY
  2. python main.py
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import pandas as pd
import re

if sys.platform == 'win32':
    import io
    if sys.stdout is not None:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    if sys.stderr is not None:
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai_analysis.perplexity_client import PerplexityClient
from config import (
    PERPLEXITY_API_KEY, PERPLEXITY_MODEL, AI_RATE_LIMIT_PER_MINUTE, AI_DAILY_LIMIT,
    BATCH_MODE, TARGET_JOBS_FILE, TARGET_FOLDER, BATCH_SIZE, MIN_JOBS_THRESHOLD, SAVE_INTERVAL,
)

# =============================================================================
# COMPANY ANALYSIS SCHEMA
# =============================================================================

COMPANY_ANALYSIS_SCHEMA = {
    "is_chinese_company_overseas": {
        "description": "Whether the company is a Chinese company with overseas presence",
        "type": "choice",
        "options": ["Yes", "No", "Uncertain", "Unknown"],
    },
    "has_chinese_investment": {
        "description": "Whether the company has received Chinese investment",
        "type": "choice",
        "options": ["Yes", "No", "Uncertain", "Unknown"],
    },
    "industry_category": {
        "description": "Primary industry category",
        "type": "choice",
        "options": [
            "AI/Machine Learning",
            "Cloud Computing",
            "Software/IT Services",
            "E-commerce/Retail",
            "Fintech/Finance",
            "Healthcare/Biotech",
            "EdTech/Online Education",
            "Gaming/Entertainment",
            "Social Media/Content",
            "Enterprise Software/SaaS",
            "Hardware/Semiconductors",
            "Automotive/Transportation",
            "Energy/Environment",
            "Manufacturing",
            "Consulting/Professional Services",
            "Other",
            "Unknown"
        ],
    },
    "company_size": {
        "description": "Number of employees",
        "type": "choice",
        "options": [
            "Startup (1-50)",
            "Small (51-200)",
            "Medium (201-1000)",
            "Large (1001-5000)",
            "Enterprise (5000+)",
            "Unknown"
        ],
    },
    "classification_reason": {
        "description": "Explanation of the classification (required)",
        "type": "text",
    }
}

ANALYSIS_FIELDS = list(COMPANY_ANALYSIS_SCHEMA.keys())


# =============================================================================
# HELPERS
# =============================================================================

def _clean_excel_string(value):
    """Strip control characters rejected by openpyxl."""
    if isinstance(value, str):
        return re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', value)
    return value


def _sanitize_dataframe_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Apply _clean_excel_string to all string columns before writing Excel."""
    object_cols = df.select_dtypes(include=["object"]).columns
    if not len(object_cols):
        return df
    df = df.copy()
    for col in object_cols:
        df[col] = df[col].map(_clean_excel_string)
    return df


# =============================================================================
# COMPANY COUNTING
# =============================================================================

def count_companies(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many job postings exist per company."""
    print("\n" + "=" * 80)
    print("Step 1: Count jobs per company")
    print("=" * 80)

    company_counts = df['Company Name'].value_counts()
    companies_df = pd.DataFrame({
        'Company Name': company_counts.index,
        'Job Count': company_counts.values
    }).sort_values('Job Count', ascending=False).reset_index(drop=True)

    print(f"  Total companies: {len(companies_df)}")
    print(f"  Companies with >= {MIN_JOBS_THRESHOLD} jobs: {len(companies_df[companies_df['Job Count'] >= MIN_JOBS_THRESHOLD])}")
    print(f"\n  Top 10:")
    for idx, row in companies_df.head(10).iterrows():
        print(f"    {idx+1}. {row['Company Name']}: {row['Job Count']} jobs")

    return companies_df


# =============================================================================
# PROMPT BUILDING
# =============================================================================

def get_batch_prompt(companies: List[Dict[str, Any]]) -> str:
    """Build the Perplexity prompt for a batch of companies."""
    companies_text = ""
    for i, company in enumerate(companies, 1):
        companies_text += f"=== COMPANY {i} ===\nCompany Name: {company['company_name']}\nJob Count: {company['job_count']}\n\n"

    industry_options = " / ".join(COMPANY_ANALYSIS_SCHEMA["industry_category"]["options"])
    company_size_options = " / ".join(COMPANY_ANALYSIS_SCHEMA["company_size"]["options"])

    return f"""Analyze {len(companies)} companies using web search and return ONLY a JSON array. No explanations, no markdown, no other text.

COMPANIES:
{companies_text}
SEARCH REQUIREMENTS:
- For each company, search: "[name] headquarters China", "[name] Chinese investment", "[name] industry sector", "[name] company size employees"
- Use "Uncertain" when info is ambiguous/conflicting
- Use "Unknown" ONLY when NO information found after exhaustive search

FIELD RULES:
1. is_chinese_company_overseas: Yes/No/Uncertain/Unknown
   - "Yes": Founded & headquartered in China (e.g., ByteDance, Tencent, Alibaba)
   - "No": Not a Chinese company
   - "Uncertain": Info found but ambiguous
   - "Unknown": No info found

2. has_chinese_investment: Yes/No/Uncertain/Unknown
   - "Yes": Received Chinese investment
   - "No": No Chinese investment

3. industry_category: {industry_options}

4. company_size: {company_size_options}

5. classification_reason: REQUIRED
   - When "Yes": Provide details (HQ location, investors, amounts)
   - When "Uncertain": Explain what was found and why uncertain
   - When "Unknown": Explain what was searched
   - When both "No": Use ""

OUTPUT FORMAT:
- Return ONLY a valid JSON array starting with [ and ending with ]
- Include exactly {len(companies)} objects
- Each object must have: company_index, is_chinese_company_overseas, has_chinese_investment, industry_category, company_size, classification_reason
- NO markdown, NO explanations, NO other text

EXAMPLE:
[
  {{"company_index": 1, "is_chinese_company_overseas": "Yes", "has_chinese_investment": "Yes", "industry_category": "AI/Machine Learning", "company_size": "Medium (201-1000)", "classification_reason": "Headquartered in Beijing, invested by Tencent (~$50M)"}},
  {{"company_index": 2, "is_chinese_company_overseas": "No", "has_chinese_investment": "No", "industry_category": "Enterprise Software/SaaS", "company_size": "Large (1001-5000)", "classification_reason": ""}}
]

CRITICAL: Return ONLY the JSON array. Nothing else."""


def parse_batch_response(response_text: str, company_count: int) -> List[dict]:
    """Parse the raw API response into a list of result dicts."""
    if not response_text:
        return [None] * company_count

    text = response_text.strip()

    # Direct JSON parse
    try:
        results = json.loads(text)
        if isinstance(results, list):
            return _validate_and_fix_results(results, company_count)
    except json.JSONDecodeError:
        pass

    # Extract from markdown code blocks or bare array
    json_patterns = [
        r'```json\s*([\s\S]*?)\s*```',
        r'```\s*([\s\S]*?)\s*```',
        r'\[[\s\S]{50,}?\]',
    ]
    for pattern in json_patterns:
        for match in re.finditer(pattern, text, re.DOTALL):
            try:
                json_str = match.group(1) if '```' in pattern else match.group(0)
                results = json.loads(json_str.strip())
                if isinstance(results, list):
                    return _validate_and_fix_results(results, company_count)
            except json.JSONDecodeError:
                continue

    # Bracket extraction
    try:
        first_bracket = text.find('[')
        last_bracket = text.rfind(']')
        if first_bracket >= 0 and last_bracket > first_bracket:
            results = json.loads(text[first_bracket:last_bracket + 1])
            if isinstance(results, list):
                return _validate_and_fix_results(results, company_count)
    except json.JSONDecodeError:
        pass

    # Partial JSON repair — keep everything up to the last complete object
    try:
        if '[' in text:
            fragment = text[text.find('['):]
            last_obj = fragment.rfind('}')
            if last_obj > 0:
                results = json.loads(fragment[:last_obj + 1] + ']')
                if isinstance(results, list):
                    return _validate_and_fix_results(results, company_count)
    except json.JSONDecodeError:
        pass

    # Object-by-object extraction
    try:
        objects = []
        depth = 0
        start = -1
        for i, ch in enumerate(text):
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start >= 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            objects.append(obj)
                    except Exception:
                        pass
                    start = -1
        if objects:
            return _validate_and_fix_results(objects, company_count)
    except Exception:
        pass

    print(f"[ERROR] JSON parse failed (response length: {len(text)} chars)")
    return [None] * company_count


def _validate_and_fix_results(results: List[dict], company_count: int) -> List[dict]:
    """Validate field values and pad/trim the list to company_count."""
    validated = []
    for r in results:
        if r and isinstance(r, dict):
            for field_name, field_info in COMPANY_ANALYSIS_SCHEMA.items():
                if field_name in r:
                    if field_info['type'] == 'choice' and r[field_name] not in field_info['options']:
                        r[field_name] = field_info['options'][-1]
                else:
                    r[field_name] = field_info['options'][-1] if field_info['type'] == 'choice' else ""
            validated.append(r)
        else:
            validated.append(None)

    while len(validated) < company_count:
        validated.append(None)
    return validated[:company_count]


# =============================================================================
# PERPLEXITY ANALYSIS
# =============================================================================

def analyze_company_batch(companies: List[Dict[str, Any]], api_client: PerplexityClient):
    """Analyze one batch of companies. Returns (analyzed_companies, success_count, fail_count)."""
    if not companies:
        return companies, 0, 0

    prompt = get_batch_prompt(companies)
    try:
        result = api_client.analyze_batch_with_search(prompt)
    except Exception as e:
        print(f"[ERROR] API call failed: {e}")
        return [{**c, 'analyzed': False} for c in companies], 0, len(companies)

    if not result or not result.strip():
        return [{**c, 'analyzed': False} for c in companies], 0, len(companies)

    parsed = parse_batch_response(result, len(companies))

    analyzed = []
    success = 0
    fail = 0
    for i, company in enumerate(companies):
        res = None
        for r in parsed:
            if r and r.get('company_index') == i + 1:
                res = r
                break
        if res is None and i < len(parsed):
            res = parsed[i]

        if res and isinstance(res, dict):
            res.pop('company_index', None)
            company.update(res)
            company['analyzed'] = True
            success += 1
        else:
            company['analyzed'] = False
            fail += 1
        analyzed.append(company)

    return analyzed, success, fail


def analyze_companies_with_perplexity(companies_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Run Perplexity AI analysis on all companies meeting MIN_JOBS_THRESHOLD."""
    print("\n" + "=" * 80)
    print("Step 2: Analyze companies with Perplexity AI")
    print("=" * 80)

    to_analyze = companies_df[companies_df['Job Count'] >= MIN_JOBS_THRESHOLD].copy()
    if len(to_analyze) == 0:
        print(f"  No companies with >= {MIN_JOBS_THRESHOLD} jobs, skipping")
        return companies_df

    print(f"  Companies to analyze: {len(to_analyze)}")

    if not PERPLEXITY_API_KEY:
        print("[ERROR] PERPLEXITY_API_KEY not set")
        return companies_df

    try:
        api_client = PerplexityClient(
            api_key=PERPLEXITY_API_KEY,
            model=PERPLEXITY_MODEL,
            rate_limit_per_minute=min(AI_RATE_LIMIT_PER_MINUTE, 20),
            daily_limit=AI_DAILY_LIMIT,
        )
    except Exception as e:
        print(f"[ERROR] Failed to initialize Perplexity client: {e}")
        return companies_df

    for field in ANALYSIS_FIELDS:
        companies_df[field] = ""

    pending = []
    pending_indices = []
    analyzed_count = 0
    batch_count = 0
    start_time = time.time()

    for idx, row in to_analyze.iterrows():
        company = {
            'company_name': row['Company Name'],
            'job_count': row['Job Count'],
            'analyzed': False,
        }
        pending.append(company)
        pending_indices.append(idx)

        if len(pending) >= BATCH_SIZE:
            batch_count += 1
            batch_result, success, fail = analyze_company_batch(pending, api_client)
            status = f"{success}/{len(pending)}"
            if fail:
                status += f" ({fail} failed)"
            print(f"  [Batch {batch_count}] {len(pending)} companies: {status}")

            for company, df_idx in zip(batch_result, pending_indices):
                if company.get('analyzed'):
                    for field in ANALYSIS_FIELDS:
                        companies_df.at[df_idx, field] = company.get(field, "")
                    analyzed_count += 1

            pending = []
            pending_indices = []

            if analyzed_count % SAVE_INTERVAL == 0:
                temp_file = output_dir / "companies_analysis_temp.xlsx"
                _sanitize_dataframe_for_excel(companies_df).to_excel(temp_file, index=False, engine='openpyxl')
                print(f"  -> Interim save ({analyzed_count} analyzed)")

    # Process remaining companies
    if pending:
        batch_count += 1
        batch_result, success, fail = analyze_company_batch(pending, api_client)
        status = f"{success}/{len(pending)}"
        if fail:
            status += f" ({fail} failed)"
        print(f"  [Batch {batch_count}] {len(pending)} companies: {status}")
        for company, df_idx in zip(batch_result, pending_indices):
            if company.get('analyzed'):
                for field in ANALYSIS_FIELDS:
                    companies_df.at[df_idx, field] = company.get(field, "")
                analyzed_count += 1

    elapsed = time.time() - start_time
    print(f"\n  Done: {analyzed_count}/{len(to_analyze)} companies analyzed")
    print(f"  Time: {elapsed/60:.1f} min")
    stats = api_client.stats
    print(f"  API calls: {stats['request_count']}")
    print(f"  Est. cost: ${stats['estimated_cost_usd']:.4f}")

    return companies_df


# =============================================================================
# CHINA-RELATED JOB EXTRACTION
# =============================================================================

def extract_china_related_jobs(jobs_df: pd.DataFrame, companies_df: pd.DataFrame, output_dir: Path):
    """Extract job postings from China-connected companies into a separate Excel file."""
    print("\n" + "=" * 80)
    print("Step 3: Extract China-related jobs")
    print("=" * 80)

    company_map = {}
    china_companies = []

    for _, row in companies_df.iterrows():
        name = row['Company Name']
        is_chinese = str(row.get('is_chinese_company_overseas', '')).strip()
        has_investment = str(row.get('has_chinese_investment', '')).strip()
        is_related = is_chinese == 'Yes' or has_investment == 'Yes'

        company_map[name] = {
            'is_china_related': is_related,
            'is_chinese_company_overseas': is_chinese,
            'has_chinese_investment': has_investment,
            'industry_category': row.get('industry_category', ''),
            'company_size': row.get('company_size', ''),
            'classification_reason': row.get('classification_reason', ''),
        }
        if is_related:
            china_companies.append(name)

    china_jobs = []
    for _, job_row in jobs_df.iterrows():
        name = job_row['Company Name']
        if name in company_map and company_map[name]['is_china_related']:
            record = job_row.to_dict()
            info = company_map[name]
            record['Company_is_chinese_overseas'] = info['is_chinese_company_overseas']
            record['Company_has_chinese_investment'] = info['has_chinese_investment']
            record['Company_industry'] = info['industry_category']
            record['Company_size'] = info['company_size']
            record['Company_classification_reason'] = info['classification_reason']
            china_jobs.append(record)

    if not china_jobs:
        print("  No China-related jobs found")
        return {
            'china_companies': 0, 'china_jobs': 0,
            'total_companies': len(companies_df), 'total_jobs': len(jobs_df),
            'top_companies': [],
        }

    china_df = pd.DataFrame(china_jobs)
    company_cols = [
        'Company_is_chinese_overseas', 'Company_has_chinese_investment',
        'Company_industry', 'Company_size', 'Company_classification_reason',
    ]
    china_df = china_df[company_cols + jobs_df.columns.tolist()]

    out_file = output_dir / "china_related_jobs.xlsx"
    _sanitize_dataframe_for_excel(china_df).to_excel(out_file, index=False, engine='openpyxl')
    print(f"  China-related jobs: {len(china_df)}")
    print(f"  Saved to: {out_file.name}")

    print("\n  By company:")
    top_companies = []
    for i, (company, count) in enumerate(china_df['Company Name'].value_counts().head(10).items(), 1):
        print(f"    {i}. {company}: {count} jobs")
        top_companies.append({'company': company, 'count': count})

    return {
        'china_companies': len(china_companies),
        'china_jobs': len(china_df),
        'total_companies': len(companies_df),
        'total_jobs': len(jobs_df),
        'top_companies': top_companies,
        'analyzed_companies': len(companies_df[companies_df['Job Count'] >= MIN_JOBS_THRESHOLD]),
    }


# =============================================================================
# REPORT GENERATION
# =============================================================================

def generate_analysis_report(stats: dict, output_dir: Path, input_filename: str):
    """Write a Markdown summary report."""
    report_file = output_dir / "analysis_report.md"

    china_co_pct = (stats['china_companies'] / stats['total_companies'] * 100) if stats['total_companies'] else 0
    china_job_pct = (stats['china_jobs'] / stats['total_jobs'] * 100) if stats['total_jobs'] else 0

    lines = [
        "# Job Analysis Report",
        "",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Source file**: {input_filename}",
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Metric | Count | % |",
        "|---|---|---|",
        f"| Total jobs | {stats['total_jobs']:,} | 100% |",
        f"| Total companies | {stats['total_companies']:,} | 100% |",
        f"| Companies analyzed | {stats['analyzed_companies']:,} | {stats['analyzed_companies']/stats['total_companies']*100:.1f}% |",
        "",
        "## China-Related Results",
        "",
        "| Metric | Count | % |",
        "|---|---|---|",
        f"| China-connected companies | {stats['china_companies']:,} | {china_co_pct:.1f}% |",
        f"| Jobs at China-connected companies | {stats['china_jobs']:,} | {china_job_pct:.1f}% |",
        "",
        "**Criteria**: Chinese overseas company OR company with Chinese investment",
        "",
        "## Top China-Connected Companies",
        "",
    ]

    if stats['top_companies']:
        for i, item in enumerate(stats['top_companies'], 1):
            lines.append(f"{i}. **{item['company']}** — {item['count']} jobs")
    else:
        lines.append("None found")

    lines += [
        "",
        "## Output Files",
        "",
        "1. `companies_statistics.xlsx` — job count per company",
        "2. `companies_analysis.xlsx` — Perplexity AI analysis results",
        "3. `china_related_jobs.xlsx` — full job details for China-connected companies",
        "4. `analysis_report.md` — this report",
    ]

    with open(report_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"\n  Report saved: {report_file.name}")


# =============================================================================
# MAIN
# =============================================================================

def main(input_file: str):
    """Analyze a single Excel file."""
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"[ERROR] File not found: {input_file}")
        return

    output_dir = input_path.parent / f"analysis_{input_path.stem}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Company Analyzer — Perplexity AI")
    print("=" * 80)
    print(f"Input: {input_path.name}")
    print(f"Output dir: {output_dir}")
    print(f"Min jobs threshold: {MIN_JOBS_THRESHOLD}")
    print("=" * 80)

    try:
        jobs_df = pd.read_excel(input_file, engine='openpyxl')
    except Exception as e:
        print(f"[ERROR] Failed to read Excel: {e}")
        return

    print(f"  Total jobs: {len(jobs_df)}")

    if 'Company Name' not in jobs_df.columns:
        print("[ERROR] Excel file must contain a 'Company Name' column")
        return

    # Step 1: Count companies
    companies_df = count_companies(jobs_df)
    stats_file = output_dir / "companies_statistics.xlsx"
    _sanitize_dataframe_for_excel(companies_df).to_excel(stats_file, index=False, engine='openpyxl')
    print(f"\n  Statistics saved: {stats_file.name}")

    # Step 2: AI analysis
    companies_df = analyze_companies_with_perplexity(companies_df, output_dir)
    analysis_file = output_dir / "companies_analysis.xlsx"
    _sanitize_dataframe_for_excel(companies_df).to_excel(analysis_file, index=False, engine='openpyxl')
    print(f"\n  Analysis saved: {analysis_file.name}")

    # Step 3: Extract China-related jobs
    stats = extract_china_related_jobs(jobs_df, companies_df, output_dir)

    # Step 4: Report
    if stats:
        generate_analysis_report(stats, output_dir, input_path.name)

    print("\n" + "=" * 80)
    print("Done!")
    print("=" * 80)
    print(f"  Output: {output_dir}")
    print("=" * 80 + "\n")


def batch_process_folder(folder_path: str):
    """Process all unanalyzed .xlsx files in a folder."""
    folder = Path(folder_path)
    if not folder.exists():
        print(f"[ERROR] Folder not found: {folder_path}")
        return

    xlsx_files = []
    for file in folder.glob("*.xlsx"):
        if "_ai_perplexity" in file.stem or "_ai_gemini" in file.stem:
            continue
        if file.name.startswith("~$"):
            continue
        report = folder / f"analysis_{file.stem}" / "analysis_report.md"
        if report.exists():
            print(f"  [SKIP] {file.name} — already analyzed")
            continue
        xlsx_files.append(file)

    if not xlsx_files:
        print(f"[INFO] No files to process in: {folder_path}")
        return

    print("=" * 80)
    print(f"Batch mode: {len(xlsx_files)} files to process")
    print("=" * 80)

    for i, file in enumerate(xlsx_files, 1):
        print(f"\n{'#' * 80}")
        print(f"# File {i}/{len(xlsx_files)}: {file.name}")
        print(f"{'#' * 80}\n")
        try:
            main(str(file))
        except Exception as e:
            print(f"[ERROR] Failed: {file.name} — {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print(f"Batch complete: {len(xlsx_files)} files processed")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    if BATCH_MODE:
        if not TARGET_FOLDER:
            print("[ERROR] BATCH_MODE=True but TARGET_FOLDER is empty in config.py")
            sys.exit(1)
        folder_path = TARGET_FOLDER if os.path.isabs(TARGET_FOLDER) else \
            os.path.join(os.path.dirname(os.path.abspath(__file__)), TARGET_FOLDER)
        batch_process_folder(folder_path)
    else:
        if not TARGET_JOBS_FILE:
            print("[ERROR] BATCH_MODE=False but TARGET_JOBS_FILE is empty in config.py")
            sys.exit(1)
        input_file = TARGET_JOBS_FILE if os.path.isabs(TARGET_JOBS_FILE) else \
            os.path.join(os.path.dirname(os.path.abspath(__file__)), TARGET_JOBS_FILE)
        main(input_file)
