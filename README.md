# AutoRecruiter — AI Recruitment Automation Agent

A 100% local AI recruitment assistant. Upload resumes and a job description, get an AI-ranked shortlist with explanations — no cloud APIs, no data ever leaves your computer.

---

# What this does

- Parses resumes (PDF, DOCX, scanned images) into structured data using OCR + a local LLM
- Analyzes a job description and ranks candidates using three combined signals:
  - Semantic similarity
  - Skills matching
  - AI judgment
- Shows results in a sortable table with filters, per-candidate detail views, and CSV/Excel/PDF export
- Saves candidates to a permanent local database with semantic search across your whole history
- Generates tailored interview questions per candidate
- Includes role templates for common job openings
- Optional CrewAI-based multi-agent report generation

---

# Requirements

- Python 3.11 or 3.12
- Ollama (runs the AI model locally)
- Tesseract OCR + Poppler
- 8GB RAM minimum (16GB+ recommended)

---

# Setup

## 1. Install Python

Download Python from https://www.python.org/downloads/

**Windows:** Check **Add Python to PATH** during installation.

---

## 2. Get the project files

Place the project inside a folder, for example:

```text
autorecruiter/
```

---

## 3. Create a virtual environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### macOS/Linux

```bash
source venv/bin/activate
```

---

## 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Install Ollama

Download:

https://ollama.com

Then pull a model.

For 16GB+ RAM:

```bash
ollama pull llama3.1:8b
```

For 8GB RAM:

```bash
ollama pull llama3.2:3b
```

---

## 6. Install Tesseract OCR

### Windows

Download:

https://github.com/UB-Mannheim/tesseract/wiki

### macOS

```bash
brew install tesseract
```

### Linux

```bash
sudo apt install tesseract-ocr poppler-utils
```

---

## 7. Configure `.env`

### macOS/Linux

```bash
cp .env.example .env
```

### Windows

```bash
copy .env.example .env
```

Edit **.env** and configure:

- `OLLAMA_TEXT_MODEL`
- `TESSERACT_CMD`

Verify configuration:

```bash
python -c "import config; print(config.OLLAMA_TEXT_MODEL)"
```

---

## 8. Verify Ollama

```bash
python utils/ollama_helper.py
```

You should see:

```text
✅ Ollama is running!
```

---

# Running the application

```bash
streamlit run app.py
```

Open:

```
http://localhost:8501
```

Workflow:

1. Open **Upload & Process**
2. Paste or upload a Job Description
3. Upload resumes
4. Click **Process & Rank Candidates**
5. View rankings
6. Export results
7. Save candidates to database

---

# Project Structure

```text
autorecruiter/
├── app.py
├── parser.py
├── matcher.py
├── models.py
├── db.py
├── config.py
├── section_detector.py
├── contact_extractor.py
├── role_templates.py
├── interview_generator.py
│
├── agents/
│   └── crew_orchestrator.py
│
├── utils/
│   ├── ollama_helper.py
│   ├── export_helper.py
│   └── logger_setup.py
│
├── data/
│   ├── resumes/
│   ├── exports/
│   └── chroma_db/
│
├── logs/
├── requirements.txt
├── requirements-agentic.txt
├── .env
└── .env.example
```

---

# Configuration

| Setting | Description |
|---------|-------------|
| `OLLAMA_HOST` | Ollama server |
| `OLLAMA_TEXT_MODEL` | Main LLM |
| `OLLAMA_VISION_MODEL` | Vision model |
| `OLLAMA_NUM_CTX` | Context window |
| `EMBEDDING_MODEL` | Embedding model |
| `TESSERACT_CMD` | Tesseract executable |
| `WEIGHT_SEMANTIC_SIMILARITY` | Semantic score weight |
| `WEIGHT_SKILLS_MATCH` | Skills score weight |
| `WEIGHT_LLM_JUDGMENT` | AI judgment weight |

---

# Optional CrewAI

Install:

```bash
pip install -r requirements-agentic.txt
```

Run:

```bash
python agents/crew_orchestrator.py data/resumes/your_resume.pdf
```

---

# Important Limitations

- AI-generated explanations can contain mistakes.
- Always review candidate rankings manually.
- The tool is intended to assist—not replace—human hiring decisions.

Safeguards include:

- Regex-based extraction for contact information
- Anti-hallucination prompts
- Rule-based fact checking
- Blind evaluation to reduce bias

---

# Troubleshooting

### ModuleNotFoundError

Run commands from the project root.

---

### Slow processing

Use a smaller model such as:

```text
llama3.2:3b
```

---

### Empty extraction

Increase `max_tokens` or use a larger model.

---

### Torch DLL error (Windows)

Install the Microsoft Visual C++ Redistributable.

---

### OCR not found

Install Tesseract and configure:

```text
TESSERACT_CMD
```

---

### Streamlit reconnect error

Refresh the browser.

---

### Edited `.env.example`

The application only reads:

```text
.env
```

---

### CrewAI dependency conflict

Use the supplied:

```text
requirements-agentic.txt
```

---

# Extending the Project

### Add a role template

Edit:

```text
role_templates.py
```

### Change scoring weights

Modify:

```text
.env
```

### Add resume section keywords

Edit:

```text
SECTION_HEADER_PATTERNS
```

inside

```text
section_detector.py
```

### Change embedding model

Modify:

```text
EMBEDDING_MODEL
```

### Add export formats

Extend:

```text
utils/export_helper.py
```

---

# License / Disclaimer

This project was developed for educational purposes to demonstrate local LLMs, AI engineering, semantic search, prompt engineering, and recruitment automation. It is **not** a certified hiring compliance tool. Organizations should validate outputs and ensure compliance with applicable hiring policies and regulations before using it in real recruitment workflows.