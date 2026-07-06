"""
contact_extractor.py
======================
Beginner note:
This module extracts NAME, EMAIL, and PHONE using plain pattern
matching (regex) instead of asking the AI to find them.

WHY: these three fields are highly PATTERNED:
  - An email always has the shape "text@text.text" — a regex catches
    this with near-perfect reliability, every time, instantly.
  - A phone number follows a handful of common digit/punctuation
    patterns.
  - A candidate's name is almost universally the very FIRST line of
    text in a resume, before any contact details appear.

Small/fast LLMs are surprisingly unreliable at these specific fields —
we've seen them hallucinate a project title or a common placeholder
name ("John Doe") instead of correctly reading the actual name. But
they're NOT needed here: deterministic pattern matching solves this
class of field far more reliably than AI ever will, for a fraction of
the computation cost.

This is the same ATS-engine philosophy as section_detector.py: use
deterministic tools for what they're good at, and reserve the AI for
genuinely ambiguous judgment calls (like summarizing experience).
"""

import re
from typing import Optional


EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

# Beginner note: this pattern is deliberately broad to catch international
# formats (+880 1937030596, (555) 123-4567, 555-123-4567, etc.) while
# requiring at least 7 digits total so we don't accidentally match a
# random short number like a GPA or a year.
PHONE_PATTERN = re.compile(r"(\+?\d{1,3}[\s.-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}")

# Lines that are clearly document titles, not a person's name.
NON_NAME_LINES = {
    "resume", "curriculum vitae", "cv", "biodata", "bio-data", "profile",
}


def extract_email(text: str) -> str:
    """Finds the first email address in the text, or "" if none found."""
    match = EMAIL_PATTERN.search(text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    """
    Finds the first phone-number-shaped string in the text.

    Beginner note: we require at least 7 digits in the match to avoid
    false positives on things like "3.8 GPA" or a 4-digit year.
    """
    for match in PHONE_PATTERN.finditer(text):
        candidate = match.group(0)
        digit_count = sum(c.isdigit() for c in candidate)
        if digit_count >= 7:
            return candidate.strip()
    return ""


def _looks_like_a_name(line: str) -> bool:
    """
    Checks whether a single line of text looks like a person's full name.

    Beginner note: we deliberately keep this simple and conservative —
    a resume name is typically 1-5 words, mostly alphabetic, with no
    digits, @ symbols, or URLs. This won't catch every possible name
    format in the world, but it reliably rejects the things most likely
    to be mistaken for a name (emails, phone numbers, project titles
    with special characters, document titles like "RESUME").
    """
    stripped = line.strip()
    if not stripped or stripped.lower() in NON_NAME_LINES:
        return False
    if "@" in stripped or "http" in stripped.lower() or "www." in stripped.lower():
        return False
    if any(char.isdigit() for char in stripped):
        return False

    words = stripped.split()
    if not (1 <= len(words) <= 5):
        return False

    # Every "word" should be mostly alphabetic (allowing for things like
    # "O'Brien" or "Jean-Luc" with a stray apostrophe/hyphen/period).
    for word in words:
        letters_only = re.sub(r"[^a-zA-Z]", "", word)
        if not letters_only or len(letters_only) < len(word) - 2:
            return False

    return True


def guess_name_from_header(header_text: str) -> str:
    """
    Guesses the candidate's name from the resume's header/contact-info
    section, by taking the first line that "looks like a name" (see
    _looks_like_a_name above).

    Args:
        header_text: The unlabeled text before the first detected
            section header — see section_detector.py's "_unlabeled"
            output. This is where a name almost always lives.

    Returns:
        The guessed name, or "" if nothing in the first few lines
        looks like a plausible name.
    """
    if not header_text:
        return ""

    lines = [line.strip() for line in header_text.split("\n") if line.strip()]

    # Beginner note: we only check the first 5 lines — a name is always
    # near the very top. Checking the whole document would risk
    # accidentally matching a short, name-shaped line buried deep in
    # an unrelated section (e.g. a reference's name).
    for line in lines[:5]:
        if _looks_like_a_name(line):
            return line

    return ""


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python contact_extractor.py
# ------------------------------------------------------------------
if __name__ == "__main__":
    sample_header = """PRITAM SARKAR
Rampura, Dhaka, Bangladesh
pritamsarkar.prs@gmail.com | +880 1937030596
LinkedIn | GitHub | Google Scholar | ORCID: 0009-0006-1297-4760"""

    print("Name guess:", guess_name_from_header(sample_header))
    print("Email:", extract_email(sample_header))
    print("Phone:", extract_phone(sample_header))

    tricky_header = "RESUME\nJohn Alan Carter\ncarter.j@email.com"
    print("\nTricky header name guess:", guess_name_from_header(tricky_header))