"""
models.py
==========
Beginner note:
This file defines the "shape" of our data using Pydantic.

What is Pydantic?
- It's a library that validates data — think of it as a strict
  template. If the AI model returns data missing a field, or with
  the wrong type, Pydantic catches it and fills in safe defaults
  instead of crashing the whole app.

Why define this in its own file?
- BOTH parser.py (which creates candidates) and matcher.py (which
  scores candidates) and app.py (which displays them) need to agree
  on exactly what fields a "Candidate" has. Defining it once here
  avoids mismatches/typos between files.
"""

from typing import List, Optional, Any
from pydantic import BaseModel, Field, field_validator


def _flatten_if_categorized(value: Any) -> Any:
    """
    Beginner note: some resumes organize skills into categories, e.g.
    "Programming Languages: Python, Java" / "AI Tools: PyTorch, TensorFlow"
    displayed as separate groups. The LLM sometimes mirrors that
    structure and returns a DICT of categories instead of one flat
    list, e.g.:
        {"programming_languages": ["Python", "Java"], "ai_tools": ["PyTorch"]}

    Without this fix, Pydantic would reject the whole candidate because
    it expected a list, not a dict. This flattens any such categorized
    structure into one simple list before our normal list-cleaning
    logic runs, so a categorized skills section never crashes the parse.
    """
    if isinstance(value, dict):
        flat = []
        for category_value in value.values():
            if isinstance(category_value, list):
                flat.extend(category_value)
            elif isinstance(category_value, str):
                flat.append(category_value)
            else:
                flat.append(str(category_value))
        return flat
    return value


def _stringify_list_items(value: Any) -> Any:
    """
    Beginner note: local LLMs don't always follow instructions exactly.
    We ask for a simple list of strings, e.g.:
        "certifications": ["AWS Certified Developer", "Google AI Essentials"]
    but real resumes often have rich detail (issuer, date, credential ID),
    so the model sometimes returns a list of OBJECTS instead, e.g.:
        {"name": "AWS Certified Developer", "issuer": "Amazon", "date": "2024"}

    Without this fix, Pydantic would reject the ENTIRE candidate just
    because one list had objects instead of strings — throwing away a
    perfectly good name/email/skills/experience along with it.

    This function runs BEFORE validation and converts any such objects
    into a single readable string, so a formatting quirk from the AI
    never crashes the whole parse — it just becomes a slightly longer
    string entry instead.
    """
    if not isinstance(value, list):
        return value

    cleaned = []
    for item in value:
        if isinstance(item, str):
            cleaned.append(item)
        elif isinstance(item, dict):
            # Try common keys a cert/skill object might use, in priority order.
            name = item.get("name") or item.get("title") or item.get("certification") or ""
            issuer = item.get("issuer") or item.get("organization") or item.get("provider") or ""
            date = item.get("date") or item.get("year") or ""
            parts = [str(p) for p in [name, issuer, date] if p]
            cleaned.append(" - ".join(parts) if parts else str(item))
        else:
            cleaned.append(str(item))
    return cleaned


def _coerce_experience_years(value: Any) -> float:
    """
    Beginner note: we ask the LLM for a plain number like 4.5, but it
    sometimes replies with a string like "4+ years" or "Approximately 5".
    This extracts the first number found and safely defaults to 0.0
    instead of crashing if nothing numeric is found.
    """
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        import re
        match = re.search(r"\d+(\.\d+)?", value)
        if match:
            return float(match.group())
    return 0.0


class Education(BaseModel):
    """One education entry, e.g. a degree."""
    degree: str = ""
    institution: str = ""
    year: str = ""  # Kept as string on purpose: resumes write years inconsistently
    # (e.g. "2020", "2018-2022", "Expected 2025") — forcing int would break parsing.
    gpa: str = ""


class Experience(BaseModel):
    """One work experience entry, e.g. a past job."""
    job_title: str = ""
    company: str = ""
    duration: str = ""   # e.g. "Jan 2021 - Present"
    description: str = ""  # Short summary of responsibilities/achievements

    @field_validator("description", mode="before")
    @classmethod
    def _join_if_list(cls, value):
        """
        Beginner note: some resumes list job duties as bullet points.
        The LLM sometimes mirrors that and returns a LIST of bullet
        strings instead of one paragraph. We join them into a single
        string here so the field never breaks validation.
        """
        if isinstance(value, list):
            return " | ".join(str(v) for v in value)
        return value


class Candidate(BaseModel):
    """
    The full structured profile extracted from ONE resume.

    Beginner note: every field has a default value (empty string,
    empty list, etc). This means if the AI fails to extract something
    (say, it can't find a phone number), the app won't crash — it'll
    just show that field as blank. This is a beginner-friendly safety
    net called "graceful degradation".
    """
    # --- Identity & contact ---
    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    linkedin: str = ""

    # --- Professional profile ---
    summary: str = ""                      # A short 2-3 sentence overview of the candidate
    total_experience_years: float = 0.0    # Estimated total years of work experience
    skills: List[str] = Field(default_factory=list)
    education: List[Education] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)

    # --- Bookkeeping (filled in automatically by the app, not the AI) ---
    source_file: str = ""       # Original filename, e.g. "john_doe_resume.pdf"
    raw_text: str = ""          # The full extracted text, kept for semantic search later
    parse_warnings: List[str] = Field(default_factory=list)  # Any issues hit while parsing

    class Config:
        # Allows the model to be created even with extra/unexpected fields
        # from the LLM output, instead of throwing a hard error.
        extra = "ignore"

    # ----------------------------------------------------------------
    # SELF-HEALING VALIDATORS
    # ----------------------------------------------------------------
    # These run automatically every time a Candidate is created, BEFORE
    # strict type-checking happens. They quietly fix common formatting
    # inconsistencies from the LLM instead of rejecting the whole resume.
    # ----------------------------------------------------------------

    @field_validator("name", mode="before")
    @classmethod
    def _reject_placeholder_names(cls, value):
        """
        Beginner note: small/fast LLMs sometimes hallucinate a common
        training-data placeholder name (e.g. "John Doe") instead of
        actually reading the resume text, especially when they're
        uncertain or the document is complex. This acts as a hard
        safety net: if the extracted name matches a known placeholder,
        we blank it out rather than silently showing a fake name as
        if it were real. An empty name is an honest "couldn't find
        it"; a placeholder name is a confident-looking lie.
        """
        if not isinstance(value, str):
            return value
        known_placeholders = {
            "john doe", "jane doe", "john smith", "jane smith",
            "test candidate", "example candidate", "your name",
        }
        if value.strip().lower() in known_placeholders:
            return ""
        return value

    @field_validator("education", "experience", mode="before")
    @classmethod
    def _wrap_bare_strings(cls, value):
        """
        Beginner note: occasionally the LLM returns a plain string for an
        education/experience entry (e.g. just "BSc Computer Science, MIT,
        2019") instead of the {"degree":..., "institution":...} object we
        asked for. Rather than reject the whole resume, we wrap it into a
        minimal valid object so nothing is lost.
        """
        if not isinstance(value, list):
            return value
        wrapped = []
        for item in value:
            if isinstance(item, str):
                wrapped.append({"degree": item, "job_title": item, "description": item})
            else:
                wrapped.append(item)
        return wrapped

    @field_validator("skills", "certifications", mode="before")
    @classmethod
    def _clean_string_lists(cls, value):
        value = _flatten_if_categorized(value)
        return _stringify_list_items(value)

    @field_validator("total_experience_years", mode="before")
    @classmethod
    def _clean_experience_years(cls, value):
        return _coerce_experience_years(value)


class JobDescription(BaseModel):
    """
    Structured representation of a Job Description (JD), produced by
    matcher.py in Section 3. Defined here too so parser.py's output
    and matcher.py's input always speak the same "language".
    """
    title: str = ""
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    min_experience_years: float = 0.0
    education_requirement: str = ""
    responsibilities: List[str] = Field(default_factory=list)
    raw_text: str = ""


class MatchResult(BaseModel):
    """
    The output of matcher.py for ONE candidate against ONE job description.
    Defined here now so Section 3 can import it directly.
    """
    candidate_name: str = ""
    source_file: str = ""
    overall_score: float = 0.0              # 0-100 final score
    semantic_similarity_score: float = 0.0  # 0-100
    skills_match_score: float = 0.0         # 0-100
    llm_judgment_score: float = 0.0         # 0-100
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    explanation: str = ""                    # Human-readable reasoning
    recommendation: str = ""                 # e.g. "Strong Fit", "Consider", "Not a Fit"