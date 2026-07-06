"""
section_detector.py
=====================
Beginner note:
This module makes AutoRecruiter's parsing behave more like a real
Applicant Tracking System (ATS).

WHAT REAL ATS SYSTEMS DO DIFFERENTLY:
Commercial ATS engines (Workday, Greenhouse, iCIMS, etc.) don't feed a
whole resume into a black box and hope for the best. They first scan
line-by-line for known SECTION HEADERS (e.g. "EDUCATION", "SKILLS",
"WORK EXPERIENCE") using pattern matching, and split the resume into
labeled chunks. THEN they extract data from each chunk separately.

WHY THIS MATTERS FOR US:
Our parser.py used to send the LLM one giant blob of text and ask it
to "figure out the sections yourself." That works most of the time,
but on resumes with unusual formatting (mixed sections, dense
certification blocks, research publications, etc.) the model can get
inconsistent about what shape to return data in.

By detecting sections FIRST with reliable, deterministic pattern
matching (not AI — regex is perfect for this), we:
  1. Give the LLM pre-labeled, bite-sized context instead of a wall
     of text — it makes fewer mistakes.
  2. Get a fallback that works even if the LLM extraction is imperfect
     (we can always show "here's the raw Skills section text" even if
     structured extraction fails).
  3. Match the beginner's request: "make it ATS-friendly" — real ATS
     tools work this way, so this makes our tool behave similarly.

This module is used by parser.py's build_extraction_prompt() to
annotate the resume text with detected section labels before sending
it to the LLM.
"""

import re
from typing import Dict, List
from loguru import logger


# ------------------------------------------------------------------
# Common section header variants seen across real-world resumes.
# Beginner note: this list is deliberately broad — resumes from
# different countries, industries, and templates all phrase these
# differently (e.g. "Work Experience" vs "Employment History" vs
# "Professional Experience" all mean the same section).
# ------------------------------------------------------------------
SECTION_HEADER_PATTERNS: Dict[str, List[str]] = {
    "summary": [
        "summary", "professional summary", "career summary", "objective",
        "career objective", "about me", "profile",
    ],
    "education": [
        "education", "academic background", "academic qualifications",
        "educational qualifications", "qualifications",
    ],
    "experience": [
        "experience", "work experience", "professional experience",
        "employment history", "work history", "career history",
    ],
    "skills": [
        "skills", "technical skills", "core competencies", "key skills",
        "competencies", "technical proficiencies",
    ],
    "certifications": [
        "certifications", "certificates", "licenses", "credentials",
        "professional certifications",
    ],
    "projects": [
        "projects", "personal projects", "academic projects", "key projects",
    ],
    "publications": [
        "publications", "research", "research & publications",
        "research and publications", "papers",
    ],
    "languages": [
        "languages", "language proficiency",
    ],
    "other": [
        "hobbies", "interests", "hobbies & interests", "personal information",
        "references", "extracurricular", "awards", "achievements",
        "conferences", "presentations", "conferences & presentations",
    ],
}


def _looks_like_header(line: str, keyword: str) -> bool:
    """
    Checks if a single line of text looks like a section header
    matching the given keyword.

    Beginner note: we require the line to be SHORT (headers are brief,
    unlike paragraph text) and to closely match a known keyword. This
    avoids false positives, e.g. the word "experience" appearing
    naturally inside a sentence like "5 years of experience in Python."
    """
    stripped = line.strip().strip(":").strip()
    if not stripped or len(stripped) > 45:
        return False

    # Normalize for comparison: lowercase, collapse extra spaces/punctuation.
    normalized = re.sub(r"[^a-z0-9& ]", "", stripped.lower()).strip()
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized == keyword


def detect_sections(raw_text: str) -> Dict[str, str]:
    """
    Scans resume text line-by-line and splits it into labeled sections.

    Returns:
        A dict like:
        {
            "summary": "Fresh Computer Science undergraduate...",
            "education": "Bachelor of Science...",
            "skills": "Python (Advanced), JavaScript...",
            "_unlabeled": "PRITAM SARKAR\nRampura, Dhaka..."  # text before first header
        }

    Beginner note: this is intentionally simple line-matching, not
    fancy NLP. Resume section headers are usually on their own line
    and visually distinct (bold/caps in the original document), so a
    straightforward line-by-line scan works well in practice.
    """
    lines = raw_text.split("\n")
    sections: Dict[str, List[str]] = {"_unlabeled": []}
    current_section = "_unlabeled"

    for line in lines:
        matched_section = None

        for section_name, keywords in SECTION_HEADER_PATTERNS.items():
            for keyword in keywords:
                if _looks_like_header(line, keyword):
                    matched_section = section_name
                    break
            if matched_section:
                break

        if matched_section:
            current_section = matched_section
            sections.setdefault(current_section, [])
            logger.debug(f"Detected section header: '{line.strip()}' -> {matched_section}")
        else:
            sections.setdefault(current_section, [])
            sections[current_section].append(line)

    # Join each section's lines back into a single string, trimming blank edges.
    result = {name: "\n".join(content_lines).strip() for name, content_lines in sections.items()}

    # Drop empty sections so the LLM prompt isn't cluttered with noise.
    result = {name: text for name, text in result.items() if text}

    logger.info(f"Section detection found: {list(result.keys())}")
    return result


def build_annotated_text(raw_text: str) -> str:
    """
    Produces a version of the resume text with clear [SECTION: X] labels
    inserted, based on detected sections. This annotated text is what
    gets sent to the LLM instead of the raw unlabeled blob.

    If NO recognizable sections are found (e.g. a very unusually
    formatted resume), we safely fall back to returning the original
    raw text unchanged — so this enhancement can only help, never hurt.
    """
    sections = detect_sections(raw_text)

    # Safety net: if detection found basically nothing useful, don't
    # bother annotating — just return the original text as-is.
    if len(sections) <= 1:
        logger.warning("Section detection found little structure; using raw text as-is.")
        return raw_text

    annotated_parts = []
    for section_name, content in sections.items():
        label = "HEADER / CONTACT INFO" if section_name == "_unlabeled" else section_name.upper()
        annotated_parts.append(f"[SECTION: {label}]\n{content}")

    return "\n\n".join(annotated_parts)


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python section_detector.py path/to/resume.txt
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python section_detector.py <path_to_text_file>")
        sys.exit(1)

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        text = f.read()

    print("=== DETECTED SECTIONS ===")
    for name, content in detect_sections(text).items():
        print(f"\n--- {name.upper()} ---")
        print(content[:200] + ("..." if len(content) > 200 else ""))

    print("\n\n=== ANNOTATED TEXT (sent to LLM) ===")
    print(build_annotated_text(text))