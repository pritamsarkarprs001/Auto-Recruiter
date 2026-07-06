"""
parser.py
==========
Beginner note:
This module's job is simple to describe, tricky to build:

    "Take ANY resume file (PDF, Word doc, or scanned image) and turn
    it into clean, structured data (name, email, skills, experience...)"

We do this in THREE stages:

  STAGE 1 - TEXT EXTRACTION (this file does this with plain Python
            libraries — no AI needed yet):
      - .docx  -> python-docx reads paragraphs/tables directly
      - .pdf   -> pdfplumber reads embedded text
                  IF a PDF has little/no embedded text (common with
                  SCANNED resumes that are just photos of paper),
                  we automatically fall back to OCR (Optical
                  Character Recognition) using pytesseract.
      - images (.png/.jpg) -> straight to OCR

  STAGE 1.5 - ATS-STYLE SECTION DETECTION (section_detector.py):
            Before we hand anything to the AI, we scan the raw text
            for recognizable section headers (EDUCATION, SKILLS,
            EXPERIENCE, CERTIFICATIONS...) using deterministic pattern
            matching — the same basic technique real Applicant
            Tracking Systems use. This gives the LLM clearly labeled,
            bite-sized chunks instead of one giant wall of text.

  STAGE 2 - STRUCTURED EXTRACTION (this file then hands the
            section-annotated text to our local LLM via
            utils/ollama_helper.py, which reads it like a human
            recruiter would and returns clean JSON matching our
            Candidate model from models.py).

  STAGE 2.5 - DETERMINISTIC OVERRIDE (contact_extractor.py):
            Name, email, and phone are highly patterned fields that
            regex handles more reliably than a small/fast LLM (which
            can occasionally confuse a project title for a name). We
            let regex-based extraction override the LLM's guess for
            just these three fields whenever it finds something.

Why split it this way?
- Text extraction and section detection are solved, deterministic
  problems — no need to "waste" AI on them, and they're more reliable
  without it.
- Structured extraction (turning messy resume text into "skills:
  [...]") is where AI genuinely helps, because resumes are all
  formatted differently and the content itself needs judgment to
  summarize and categorize.
- Name/email/phone sit in between: they're patterned enough that
  regex wins over AI judgment here too.
"""

from pathlib import Path
from typing import Optional

import pdfplumber
import docx  # python-docx
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from loguru import logger

import config
from models import Candidate
from utils import ollama_helper
import section_detector
import contact_extractor

# ------------------------------------------------------------------
# One-time setup: tell pytesseract where the Tesseract program lives,
# if the user specified a custom path in .env (mainly a Windows thing).
# ------------------------------------------------------------------
if config.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD


# Minimum number of characters we expect from a "normal" text-based PDF
# page. If pdfplumber extracts less than this, we assume the PDF is a
# scanned image and switch to OCR instead.
MIN_TEXT_LENGTH_THRESHOLD = 50


# ====================================================================
# STAGE 1: TEXT EXTRACTION FUNCTIONS
# ====================================================================

def extract_text_from_docx(file_path: str) -> str:
    """
    Reads a Word (.docx) file and returns all its text as one string.

    Beginner note: .docx files are actually zip archives containing
    XML. python-docx handles that complexity for us — we just ask
    for `.paragraphs` and `.tables`.
    """
    text_parts = []
    try:
        document = docx.Document(file_path)

        # Grab normal paragraph text (most resume content)
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)

        # Grab text inside tables too (some resumes use tables for layout,
        # e.g. a 2-column "Skills | Experience" design)
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text_parts.append(cell.text)

    except Exception as e:
        logger.error(f"Failed to read DOCX file '{file_path}': {e}")
        raise ValueError(
            f"Could not read this Word document. It may be corrupted or password-protected. ({e})"
        )

    return "\n".join(text_parts)


def extract_text_from_pdf(file_path: str) -> str:
    """
    Reads a PDF and returns its text. Automatically detects scanned
    (image-only) PDFs and falls back to OCR for those pages.

    Beginner note: A PDF can be:
    1. "Text-based" -> created digitally (e.g. exported from Word). Easy to read.
    2. "Scanned/image-based" -> literally a photo of a paper resume
       saved as PDF. No selectable text exists — we must use OCR
       (reading the image with computer vision) to get text out.
    """
    text_parts = []
    needs_ocr_fallback = False

    try:
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""

                if len(page_text.strip()) < MIN_TEXT_LENGTH_THRESHOLD:
                    # This page probably has little/no embedded text ->
                    # likely a scanned image page. Flag it for OCR.
                    logger.info(
                        f"Page {page_num} of '{Path(file_path).name}' has little text "
                        f"({len(page_text.strip())} chars) — will try OCR fallback."
                    )
                    needs_ocr_fallback = True
                else:
                    text_parts.append(page_text)

    except Exception as e:
        logger.error(f"Failed to open PDF '{file_path}': {e}")
        raise ValueError(
            f"Could not open this PDF. It may be corrupted, encrypted, or password-protected. ({e})"
        )

    combined_text = "\n".join(text_parts)

    # If the whole document (or most of it) looked scanned, run full OCR.
    if needs_ocr_fallback and len(combined_text.strip()) < MIN_TEXT_LENGTH_THRESHOLD * 2:
        logger.info(f"Running OCR fallback on '{Path(file_path).name}'...")
        ocr_text = extract_text_from_scanned_pdf(file_path)
        # Prefer OCR text if it found more content than the direct extraction did.
        if len(ocr_text.strip()) > len(combined_text.strip()):
            combined_text = ocr_text

    return combined_text


def extract_text_from_scanned_pdf(file_path: str) -> str:
    """
    Converts each page of a scanned PDF into an image, then runs OCR
    (Tesseract) on each image to extract text.

    Beginner note: This requires the "poppler" system tool to be
    installed (used internally by pdf2image to render PDF pages as
    images). See README setup instructions.
    """
    text_parts = []
    try:
        # Convert each PDF page into a PIL Image object (in memory, at 200 DPI
        # for a good balance of OCR accuracy vs speed).
        pages_as_images = convert_from_path(file_path, dpi=200)

        for page_num, image in enumerate(pages_as_images, start=1):
            page_text = pytesseract.image_to_string(image)
            text_parts.append(page_text)
            logger.debug(f"OCR extracted {len(page_text)} chars from page {page_num}")

    except Exception as e:
        logger.error(f"OCR failed for '{file_path}': {e}")
        raise ValueError(
            "OCR failed. Make sure Tesseract and Poppler are installed correctly "
            f"(see README setup instructions). Error: {e}"
        )

    return "\n".join(text_parts)


def extract_text_from_image(file_path: str) -> str:
    """
    Runs OCR directly on a standalone image file (.png, .jpg, .jpeg),
    e.g. a resume that was photographed on a phone rather than scanned.
    """
    try:
        image = Image.open(file_path)
        text = pytesseract.image_to_string(image)
        return text
    except Exception as e:
        logger.error(f"Failed to OCR image '{file_path}': {e}")
        raise ValueError(
            f"Could not read text from this image. Make sure it's a clear, readable photo. ({e})"
        )


def extract_raw_text(file_path: str) -> str:
    """
    The main "traffic controller" for Stage 1: looks at the file
    extension and calls the right extraction function.

    This is the ONE function the rest of the app should call for
    text extraction — it hides all the format-specific complexity.
    """
    extension = Path(file_path).suffix.lower()

    if extension == ".docx":
        return extract_text_from_docx(file_path)
    elif extension == ".pdf":
        return extract_text_from_pdf(file_path)
    elif extension in (".png", ".jpg", ".jpeg"):
        return extract_text_from_image(file_path)
    else:
        raise ValueError(
            f"Unsupported file type '{extension}'. "
            "Please upload a PDF, DOCX, or image (PNG/JPG) resume."
        )


# ====================================================================
# STAGE 2: STRUCTURED EXTRACTION (AI-powered)
# ====================================================================

# This prompt teaches the local LLM exactly what JSON shape we want back.
# Beginner note: this technique is called "prompt engineering" — the
# clearer and more specific we are, the more reliable the AI's output.
STRUCTURED_EXTRACTION_SYSTEM_PROMPT = """You are an expert HR data-extraction assistant.
Your job is to read raw resume text and extract structured information into JSON.
Be accurate — never invent information that isn't in the text.
If a field isn't present in the resume, leave it as an empty string, empty list, or 0.
Estimate 'total_experience_years' by looking at the work history dates (be reasonable, not exact).
Keep the 'summary' field to 2-3 sentences, written objectively (no marketing fluff).

CRITICAL RULE ABOUT HALLUCINATION:
You will be given a REAL resume belonging to a REAL person. This is NOT a fill-in-the-blank
template and NOT a coding example. Never output placeholder or example values such as
"John Doe", "Jane Smith", "John Smith", "example@email.com", or similar generic filler —
these must NEVER appear in your output under any circumstances, even if you are unsure.
Every value you output must be copied or reasonably inferred from the ACTUAL text provided
below. If you genuinely cannot find a piece of information in the text, output an empty
string "" or empty list [] for that field — an empty field is always correct;
a guessed or templated placeholder value is always wrong."""


def build_extraction_prompt(annotated_text: str) -> str:
    """
    Builds the user-facing prompt sent to the LLM, including the exact
    JSON schema we expect back. Keeping this in its own function makes
    it easy to tweak the prompt later without touching other code.

    Args:
        annotated_text: Resume text that has already been split into
            labeled [SECTION: X] chunks by section_detector.py. This
            gives the model much clearer structure to work from than
            a raw unlabeled wall of text.
    """
    return f"""Extract structured information from this resume and return it as JSON
matching EXACTLY this structure:

{{
  "name": "string",
  "email": "string",
  "phone": "string",
  "location": "string (city, country if mentioned)",
  "linkedin": "string (URL if mentioned)",
  "summary": "string (2-3 sentence objective summary of the candidate)",
  "total_experience_years": number,
  "skills": ["skill1", "skill2", ...],
  "education": [
    {{"degree": "string", "institution": "string", "year": "string", "gpa": "string (extract GPA or CGPA if mentioned, else empty)"}}
  ],
  "experience": [
    {{"job_title": "string", "company": "string", "duration": "string", "description": "string"}}
  ],
  "certifications": ["cert1", "cert2", ...]
}}

The resume below has already been split into labeled sections (e.g. [SECTION: SKILLS])
to help you find information reliably. Use the section labels as a strong hint for
which field each piece of information belongs to, but still read the whole document
since some details (e.g. contact info) may appear outside a labeled section.

IMPORTANT ABOUT THE "name" FIELD:
- The candidate's name is a PERSON'S FULL NAME, almost always the very first line of
  text, typically found in the [SECTION: HEADER / CONTACT INFO] section if present.
- Do NOT use a project title, job title, company name, publication title, or section
  header as the name. For example, if you see "Audio-Lyrics Clustering GitHub Repository"
  under a Projects section, that is a PROJECT, not the candidate's name.
- Do NOT output "John Doe", "Jane Smith", or any other generic placeholder name under
  any circumstances. The name must be copied EXACTLY from the resume text below.
- If you are unsure what the candidate's name is, leave it as an empty string rather
  than guessing or using a placeholder.

RESUME (ATS-style section-annotated):
\"\"\"
{annotated_text}
\"\"\"
"""


def extract_structured_data(raw_text: str, source_file: str = "") -> Candidate:
    """
    Sends resume text to the local LLM and returns a validated
    Candidate object (see models.py).

    Beginner note: even if the AI extraction partially fails, this
    function ALWAYS returns a usable Candidate object (with raw_text
    preserved), rather than crashing — so a bad resume doesn't stop
    you from processing the rest of the batch.
    """
    warnings = []

    if not raw_text or len(raw_text.strip()) < 20:
        warnings.append("Very little text was extracted from this file — parsing may be inaccurate.")
        logger.warning(f"'{source_file}': extracted text is suspiciously short.")

    # ATS-style step: detect section headers and annotate the text before
    # handing it to the AI. See section_detector.py for how/why this works.
    # If detection fails for any reason, we safely fall back to raw_text.
    # We keep `sections` around (not just the annotated string) because
    # Stage 2.5 below needs the raw "_unlabeled" header text separately.
    try:
        sections = section_detector.detect_sections(raw_text)
        annotated_text = section_detector.build_annotated_text(raw_text)
    except Exception as e:
        logger.warning(f"Section detection failed for '{source_file}', using raw text: {e}")
        sections = {}
        annotated_text = raw_text

    prompt = build_extraction_prompt(annotated_text)
    extracted_json = ollama_helper.generate_json(
        prompt=prompt,
        system_prompt=STRUCTURED_EXTRACTION_SYSTEM_PROMPT,
        # Beginner note: resumes can have long skills/experience/education
        # sections (e.g. a dense academic CV with dozens of listed
        # skills). The default 800-token budget can cut off a genuinely
        # large JSON response before it finishes. 2000 tokens gives much
        # more headroom while still being a bounded, sane limit.
        max_tokens=2000,
    )
    if not extracted_json:
        warnings.append(
            "The AI model could not extract structured fields. "
            "Raw resume text was still saved for manual review."
        )
        logger.warning(f"'{source_file}': LLM structured extraction returned nothing.")
        # We still return a Candidate so the app doesn't crash —
        # just with empty structured fields and the raw text preserved.
        candidate = Candidate(source_file=source_file, raw_text=raw_text, parse_warnings=warnings)
    else:
        # Pydantic validates/cleans the AI's JSON into our strict Candidate shape.
        # Any missing/malformed fields fall back to their defaults automatically.
        try:
            candidate = Candidate(**extracted_json)
        except Exception as e:
            logger.error(f"Candidate validation failed for '{source_file}': {e}")
            warnings.append(f"Some fields could not be validated: {e}")
            candidate = Candidate()

        candidate.source_file = source_file
        candidate.raw_text = raw_text
        candidate.parse_warnings.extend(warnings)

    # ------------------------------------------------------------------
    # STAGE 2.5: ATS-style deterministic override for name/email/phone.
    #
    # Beginner note: we DON'T fully trust the LLM's guess for these three
    # fields, even after all the prompt engineering above. Small/fast
    # models occasionally confuse a project title or bolded heading for
    # the candidate's name (a real failure hit while testing this
    # project!). Since name/email/phone are highly PATTERNED fields,
    # regex-based extraction (contact_extractor.py) is simply more
    # reliable than AI judgment here — so we let it override the LLM's
    # answer whenever it finds something, rather than the other way
    # around. If the deterministic extractor finds nothing, we quietly
    # keep whatever the LLM provided as a fallback.
    # ------------------------------------------------------------------
    header_text = sections.get("_unlabeled", "") if sections else ""

    name_guess = contact_extractor.guess_name_from_header(header_text)
    if name_guess:
        candidate.name = name_guess

    email_guess = contact_extractor.extract_email(raw_text)
    if email_guess:
        candidate.email = email_guess

    phone_guess = contact_extractor.extract_phone(raw_text)
    if phone_guess:
        candidate.phone = phone_guess

    return candidate


# ====================================================================
# PUBLIC ENTRY POINT — this is what app.py will actually call
# ====================================================================

def parse_resume(file_path: str) -> Candidate:
    """
    Full pipeline: file -> raw text -> structured Candidate.
    This is the single function the Streamlit app calls per resume.

    Args:
        file_path: Path to a resume file (.pdf, .docx, .png, .jpg)

    Returns:
        A Candidate object. If something goes wrong, the Candidate will
        still be returned but with `parse_warnings` populated explaining
        what happened — the app should show these warnings to the user
        rather than silently failing.
    """
    source_file = Path(file_path).name
    logger.info(f"Parsing resume: {source_file}")

    try:
        raw_text = extract_raw_text(file_path)
    except ValueError as e:
        # A "known" error (bad file, missing OCR tool, etc) — friendly message.
        logger.error(f"Text extraction failed for '{source_file}': {e}")
        return Candidate(
            source_file=source_file,
            parse_warnings=[str(e)],
        )
    except Exception as e:
        # A truly unexpected error — still don't crash the whole app.
        logger.exception(f"Unexpected error parsing '{source_file}'")
        return Candidate(
            source_file=source_file,
            parse_warnings=[f"Unexpected error while reading file: {e}"],
        )

    if not raw_text.strip():
        logger.warning(f"No text could be extracted from '{source_file}' at all.")
        return Candidate(
            source_file=source_file,
            parse_warnings=["No readable text was found in this file. It may be blank, "
                            "corrupted, or an unsupported scan quality."],
        )

    candidate = extract_structured_data(raw_text, source_file=source_file)
    logger.info(f"Successfully parsed '{source_file}' -> {candidate.name or '(name not found)'}")
    return candidate


def parse_multiple_resumes(file_paths: list) -> list:
    """
    Convenience batch wrapper: parses a list of resume files and
    returns a list of Candidate objects. Used by app.py when the user
    uploads multiple resumes at once.

    Beginner note: we process one-by-one (not in parallel) to keep
    things simple and avoid overloading the local LLM with concurrent
    requests, which can actually slow things down on a single machine.
    """
    candidates = []
    for i, file_path in enumerate(file_paths, start=1):
        logger.info(f"Processing resume {i}/{len(file_paths)}")
        candidate = parse_resume(file_path)
        candidates.append(candidate)
    return candidates


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python parser.py path/to/resume.pdf
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python parser.py <path_to_resume_file>")
        sys.exit(1)

    test_file = sys.argv[1]
    result = parse_resume(test_file)
    print(json.dumps(result.model_dump(), indent=2))