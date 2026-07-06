"""
config.py
==========
Beginner note:
This file is the "control panel" of the whole project.
Every other module (parser.py, matcher.py, app.py, db.py...) imports
settings FROM HERE instead of hardcoding values everywhere.

Why do this?
- If you want to switch models, folders, or scoring weights later,
  you change ONE file (or your .env file) instead of hunting through
  every script.

It reads values from a ".env" file using python-dotenv.
If you haven't created a ".env" file yet, it falls back to sensible
defaults so the app still runs.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from a ".env" file in the project root, if it exists.
# If no .env file is found, we just use the default values below.
load_dotenv(override=True)

# ------------------------------------------------------------------
# BASE PROJECT PATH
# ------------------------------------------------------------------
# This finds the folder this config.py file lives in, so all other
# paths are built relative to it (works on any computer, any OS).
BASE_DIR = Path(__file__).resolve().parent

# ------------------------------------------------------------------
# OLLAMA (Local LLM) SETTINGS
# ------------------------------------------------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "llama3.1:8b")
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "llava:7b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", 2048))
# ------------------------------------------------------------------
# EMBEDDING MODEL (for semantic similarity + vector search)
# ------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ------------------------------------------------------------------
# OCR (Optical Character Recognition) SETTINGS
# ------------------------------------------------------------------
# Leave blank on Mac/Linux if tesseract was installed normally (it's
# auto-detected on the system PATH). On Windows you usually need the
# full path to tesseract.exe.
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()

# ------------------------------------------------------------------
# FOLDER PATHS
# ------------------------------------------------------------------
RESUME_STORAGE_DIR = BASE_DIR / os.getenv("RESUME_STORAGE_DIR", "data/resumes")
EXPORT_DIR = BASE_DIR / os.getenv("EXPORT_DIR", "data/exports")
CHROMA_DIR = BASE_DIR / os.getenv("CHROMA_DIR", "data/chroma_db")
SQLITE_DB_PATH = BASE_DIR / os.getenv("SQLITE_DB_PATH", "data/autorecruiter.db")
LOG_DIR = BASE_DIR / "logs"

# Make sure these folders actually exist. If not, create them.
# `exist_ok=True` means "don't error if it's already there".
for folder in [RESUME_STORAGE_DIR, EXPORT_DIR, CHROMA_DIR, LOG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# SCORING WEIGHTS
# ------------------------------------------------------------------
# These decide how much each factor contributes to a candidate's
# final match score. They should add up to 1.0 (100%).
WEIGHT_SEMANTIC_SIMILARITY = float(os.getenv("WEIGHT_SEMANTIC_SIMILARITY", 0.4))
WEIGHT_SKILLS_MATCH = float(os.getenv("WEIGHT_SKILLS_MATCH", 0.35))
WEIGHT_LLM_JUDGMENT = float(os.getenv("WEIGHT_LLM_JUDGMENT", 0.25))

# Sanity check (helps beginners catch a typo in their .env file early)
_total_weight = WEIGHT_SEMANTIC_SIMILARITY + WEIGHT_SKILLS_MATCH + WEIGHT_LLM_JUDGMENT
if abs(_total_weight - 1.0) > 0.01:
    print(
        f"⚠️  WARNING: Your scoring weights add up to {_total_weight}, not 1.0. "
        "Check your .env file. The app will still run, but scores may not scale 0-100 correctly."
    )
