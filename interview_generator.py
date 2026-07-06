"""
interview_generator.py
========================
Beginner note:
Given a candidate's profile and a job description, this module asks
the local LLM to generate tailored interview questions — a genuinely
good use of AI, since writing thoughtful, candidate-specific questions
is an open-ended writing task (unlike structured data extraction,
where we've seen small models struggle with strict accuracy).

We still apply the same hallucination safeguards as the rest of the
project: the prompt explicitly grounds the questions in the candidate's
ACTUAL listed skills/experience/gaps, so the questions are relevant
rather than generic.
"""

from typing import List

from loguru import logger

from models import Candidate, JobDescription
from utils import ollama_helper


INTERVIEW_SYSTEM_PROMPT = """You are an experienced technical interviewer preparing questions for a
hiring manager. Your questions must be based ONLY on the specific candidate profile and job
description given to you — do not invent facts about the candidate, and do not ask generic
questions that could apply to any candidate. Make each question specific enough that it clearly
references something from the candidate's actual background or a specific job requirement."""


def build_interview_prompt(candidate: Candidate, jd: JobDescription, num_questions: int = 6) -> str:
    """Builds the prompt asking the LLM to generate tailored interview questions."""
    candidate_profile = f"""
Name: {candidate.name}
Summary: {candidate.summary}
Skills: {", ".join(candidate.skills)}
Education: {"; ".join(f"{e.degree} - {e.institution}" for e in candidate.education)}
Experience:
{chr(10).join(f"- {e.job_title} at {e.company} ({e.duration}): {e.description}" for e in candidate.experience)}
"""

    jd_profile = f"""
Title: {jd.title}
Required Skills: {", ".join(jd.required_skills)}
Preferred Skills: {", ".join(jd.preferred_skills)}
Responsibilities: {", ".join(jd.responsibilities)}
"""

    return f"""Generate {num_questions} interview questions for this candidate applying to this job.
Return JSON matching EXACTLY this structure:

{{
  "technical_questions": ["question1", "question2", ...],
  "experience_questions": ["question1", "question2", ...],
  "gap_questions": ["question1", "question2", ...]
}}

Guidelines:
- "technical_questions": Test the candidate's depth in skills they claim to have that are
  relevant to the job (e.g. if they list "Python" and the job needs Python, ask something
  that would reveal real proficiency, not just familiarity).
- "experience_questions": Ask about specific projects/roles from their actual experience
  listed above — reference the actual company/project name where possible.
- "gap_questions": For each REQUIRED skill the candidate's profile does NOT show, ask a
  question that tactfully probes whether they have relevant adjacent experience anyway.
  If there are no gaps, return an empty list for this key.

Only reference facts that literally appear in the candidate profile below — do not invent
any detail about this candidate that isn't stated.

CANDIDATE PROFILE:
{candidate_profile}

JOB DESCRIPTION:
{jd_profile}
"""


def generate_interview_questions(candidate: Candidate, jd: JobDescription, num_questions: int = 6) -> dict:
    """
    Generates tailored interview questions for a candidate against a job description.

    Returns:
        A dict with keys "technical_questions", "experience_questions", and
        "gap_questions", each a list of question strings. Returns a dict
        with empty lists (not an exception) if the LLM call fails, so
        the UI can handle it gracefully.
    """
    prompt = build_interview_prompt(candidate, jd, num_questions)
    result = ollama_helper.generate_json(
        prompt=prompt,
        system_prompt=INTERVIEW_SYSTEM_PROMPT,
        max_tokens=1200,  # Interview questions can run long across 3 categories
    )

    if not result:
        logger.warning(f"Interview question generation failed for '{candidate.name}'.")
        return {"technical_questions": [], "experience_questions": [], "gap_questions": []}

    # Beginner note: defensively coerce each field to a list of strings,
    # the same "self-healing" philosophy used throughout this project —
    # a malformed response should degrade gracefully, not crash the UI.
    def _as_string_list(value) -> List[str]:
        if isinstance(value, list):
            return [str(v) for v in value]
        return []

    return {
        "technical_questions": _as_string_list(result.get("technical_questions")),
        "experience_questions": _as_string_list(result.get("experience_questions")),
        "gap_questions": _as_string_list(result.get("gap_questions")),
    }


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python interview_generator.py
# ------------------------------------------------------------------
if __name__ == "__main__":
    import json

    example_candidate = Candidate(
        name="Test Candidate",
        summary="Backend developer with 4 years building REST APIs in Django and Python.",
        skills=["Python", "Django", "PostgreSQL", "Git"],
        experience=[
            {"job_title": "Backend Developer", "company": "TechCorp", "duration": "2021-2025",
             "description": "Built and maintained REST APIs serving 1M+ requests/day."}
        ],
    )
    example_jd = JobDescription(
        title="Backend Python Developer",
        required_skills=["Python", "Django", "PostgreSQL", "Docker", "AWS"],
        preferred_skills=["Redis"],
        responsibilities=["Build backend services", "Deploy to cloud infrastructure"],
    )

    questions = generate_interview_questions(example_candidate, example_jd)
    print(json.dumps(questions, indent=2))