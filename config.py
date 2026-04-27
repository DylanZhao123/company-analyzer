# -*- coding: utf-8 -*-
"""
Configuration for the company analyzer.
Edit TARGET_JOBS_FILE or TARGET_FOLDER, then run: python main.py
"""

import os
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# INPUT
# =============================================================================

# Set to True to process all .xlsx files in TARGET_FOLDER
# Set to False to process a single file specified by TARGET_JOBS_FILE
BATCH_MODE = False

# Single-file mode
TARGET_JOBS_FILE = r""  # e.g. r"C:\data\jobs_singapore.xlsx"

# Batch mode
TARGET_FOLDER = r""  # e.g. r"C:\data\output\run_2024_01"

# =============================================================================
# ANALYSIS SETTINGS
# =============================================================================

# Number of companies analyzed per API call
BATCH_SIZE = 5

# Only analyze companies with at least this many job postings
MIN_JOBS_THRESHOLD = 3

# Save interim Excel every N analyzed companies
SAVE_INTERVAL = 20

# =============================================================================
# API KEYS
# =============================================================================

# Set PERPLEXITY_API_KEY in your .env file
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY", "")
PERPLEXITY_MODEL = "sonar"  # supports web search natively

AI_RATE_LIMIT_PER_MINUTE = 20
AI_DAILY_LIMIT = 1000
