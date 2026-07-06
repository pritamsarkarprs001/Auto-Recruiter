"""
matcher.py
===========
Beginner note:
This module answers the recruiter's core question:

    "Given a Job Description and a pile of parsed resumes, which
    candidates are the best fit, and WHY?"

We combine THREE different signals into one final score, because each
one catches something the others miss:

  1. SEMANTIC SIMILARITY (sentence-transformers, local, no AI generation)
     Turns the whole resume and the whole JD into number vectors
     ("embeddings") and measures how close they are in meaning.
     Good at catching overall thematic fit even if exact words differ
     (e.g. "built REST APIs" resume vs "backend development" JD).

  2. SKILLS MATCH (simple + fuzzy text matching, no AI needed)
     Directly checks how many of the JD's required/preferred skills
     appear in the candidate's skill list. Good at catching hard
     requirements precisely (e.g. "must know Kubernetes").

  3. LLM JUDGMENT (local LLM via Ollama)
     Asks the AI to read both documents like a human recruiter would
     and give a holistic score + plain-English explanation. Good at
     catching nuance neither of the above can (e.g. "5 years of PHP
     experience doesn't match a Python-focused role, even though both
     are 'web development').

The final score is a WEIGHTED AVERAGE of all three (weights configurable
in .env — see config.py), so no single method can dominate or mislead.
"""

import re
from typing import List, Tuple

from loguru import logger
from sentence_transformers import SentenceTransformer, util

import config
from models import Candidate, JobDescription, MatchResult
from utils import ollama_helper
import section_detector

# Beginner note: rapidfuzz is optional but recommended — it lets us match
# skills like "React.js" and "ReactJS" as the same skill. If it's not
# installed for some reason, we gracefully fall back to simpler matching
# instead of crashing the whole app.
try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False
    logger.warning("rapidfuzz not installed — skill matching will use basic substring matching only.")


# ====================================================================
# EMBEDDING MODEL (loaded once, reused for every comparison)
# ====================================================================

# Beginner note: loading an AI embedding model takes a few seconds and
# uses noticeable memory. We only want to do this ONCE per app session,
# not once per candidate — this pattern is called a "lazy singleton":
# the model loads the first time it's needed, then stays in memory.
_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """
    Returns the shared sentence-transformers embedding model, loading it
    from disk/HuggingFace cache the first time this is called.
    """
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"Loading embedding model '{config.EMBEDDING_MODEL}' (first use only)...")
        _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        logger.info("Embedding model loaded.")
    return _embedding_model


# ====================================================================
# STEP 1: JOB DESCRIPTION PARSING (mirrors parser.py's resume parsing)
# ====================================================================

JD_EXTRACTION_SYSTEM_PROMPT = """You are an expert technical recruiter assistant.
Your job is to read a job description and extract structured requirements into JSON.
Be accurate — never invent requirements that aren't stated or clearly implied.
Separate "required" (must-have, non-negotiable) skills from "preferred" (nice-to-have) skills.
If experience isn't mentioned, use 0."""


def build_jd_extraction_prompt(jd_text: str) -> str:
    """Builds the prompt used to turn a raw JD into structured JSON."""
    return f"""Extract structured information from this job description and return JSON
matching EXACTLY this structure:

{{
  "title": "string (job title)",
  "required_skills": ["skill1", "skill2", ...],
  "preferred_skills": ["skill1", "skill2", ...],
  "min_experience_years": number,
  "education_requirement": "string (e.g. 'Bachelor's in Computer Science' or '')",
  "responsibilities": ["responsibility1", "responsibility2", ...]
}}

JOB DESCRIPTION:
\"\"\"
{jd_text}
\"\"\"
"""


def parse_job_description(jd_text: str) -> JobDescription:
    """
    Converts a raw job description (pasted text) into a structured
    JobDescription object, using the same AI-extraction approach as
    parser.py uses for resumes.

    Beginner note: if the AI extraction fails for any reason, we still
    return a usable JobDescription with just the raw text preserved,
    so semantic similarity matching (which only needs raw text) can
    still work even if structured skill extraction didn't.
    """
    if not jd_text or len(jd_text.strip()) < 20:
        logger.warning("Job description text is very short — results may be unreliable.")

    prompt = build_jd_extraction_prompt(jd_text)
    extracted_json = ollama_helper.generate_json(
        prompt=prompt,
        system_prompt=JD_EXTRACTION_SYSTEM_PROMPT,
    )

    if not extracted_json:
        logger.warning("LLM could not extract structured JD fields; using raw text only.")
        return JobDescription(raw_text=jd_text)

    try:
        jd = JobDescription(**extracted_json)
    except Exception as e:
        logger.error(f"JobDescription validation failed: {e}")
        jd = JobDescription()

    jd.raw_text = jd_text
    return jd


# ====================================================================
# STEP 2: SEMANTIC SIMILARITY SCORE
# ====================================================================

def compute_semantic_similarity(candidate: Candidate, jd: JobDescription) -> float:
    """
    Measures how semantically similar a candidate's resume is to the
    job description, using local sentence embeddings (no AI generation,
    just fast local math on vectors).

    Returns:
        A score from 0 to 100 (higher = more similar in meaning).
    """
    # Build a compact text representation of the candidate — using the
    # summary + skills + experience descriptions gives a focused signal,
    # rather than diluting it with the entire raw resume text (which may
    # include hobbies, personal info, etc. that shouldn't affect scoring).
    candidate_text_parts = [candidate.summary]
    candidate_text_parts += candidate.skills
    for exp in candidate.experience:
        candidate_text_parts.append(f"{exp.job_title} {exp.description}")
    candidate_text = " ".join(p for p in candidate_text_parts if p).strip()

    if not candidate_text:
        # Fall back to raw text if structured fields were empty
        # (e.g. the AI extraction partially failed for this candidate).
        candidate_text = candidate.raw_text

    jd_text = jd.raw_text or (jd.title + " " + " ".join(jd.required_skills + jd.responsibilities))

    if not candidate_text.strip() or not jd_text.strip():
        logger.warning("Not enough text to compute semantic similarity; returning 0.")
        return 0.0

    model = get_embedding_model()
    embeddings = model.encode([candidate_text, jd_text], convert_to_tensor=True)
    similarity = util.cos_sim(embeddings[0], embeddings[1]).item()

    # Cosine similarity ranges roughly -1 to 1; for real text it's
    # typically 0 to 1. We clip it into that range and scale to 0-100.
    score = max(0.0, min(1.0, similarity)) * 100
    return round(score, 1)


# ====================================================================
# STEP 3: SKILLS MATCH SCORE
# ====================================================================

def _skill_matches(skill_a: str, skill_b: str) -> bool:
    """
    Checks if two skill names likely refer to the same thing, e.g.
    "React.js" vs "ReactJS" vs "React". Uses fuzzy string matching if
    available, otherwise falls back to simple substring matching.
    """
    a, b = skill_a.lower().strip(), skill_b.lower().strip()
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    if RAPIDFUZZ_AVAILABLE:
        return fuzz.ratio(a, b) >= 85
    return False


def compute_skills_match(candidate_skills: List[str], jd: JobDescription) -> Tuple[float, List[str], List[str]]:
    """
    Compares a candidate's skill list against the job's required and
    preferred skills.

    Beginner note: required skills count TWICE as much as preferred
    skills in the score, since "must-have" requirements matter more
    to a recruiter than "nice-to-have" ones.

    Returns:
        (score_0_to_100, matched_skills, missing_skills)
    """
    required = jd.required_skills or []
    preferred = jd.preferred_skills or []

    if not required and not preferred:
        # The JD didn't specify explicit skills (or extraction failed) —
        # we can't fairly penalize candidates for this, so return a
        # neutral score rather than 0.
        return 100.0, [], []

    matched, missing = [], []

    for skill in required + preferred:
        found = any(_skill_matches(skill, cand_skill) for cand_skill in candidate_skills)
        if found:
            matched.append(skill)
        else:
            missing.append(skill)

    required_matched_count = sum(1 for s in required if s in matched)
    preferred_matched_count = sum(1 for s in preferred if s in matched)

    total_weight = (len(required) * 2) + (len(preferred) * 1)
    if total_weight == 0:
        return 100.0, matched, missing

    weighted_score = ((required_matched_count * 2) + (preferred_matched_count * 1)) / total_weight * 100
    return round(weighted_score, 1), matched, missing


# ====================================================================
# STEP 4: LLM JUDGMENT SCORE (holistic, human-like evaluation)
# ====================================================================

# Beginner note on bias mitigation AND hallucination: we explicitly
# instruct the model to ignore anything that isn't job-relevant, AND to
# never reference any fact not literally present in the profile below.
# This second rule exists because real-world testing caught the model
# inventing a "Ph.D. from Harvard University" for a candidate whose
# actual resume showed a Bachelor's degree from a different school
# entirely — the model was reasoning about what a "highly qualified
# candidate" might plausibly have, rather than reading the given data.
# Local LLMs can still slip up despite these instructions, so this
# prompt is a meaningful but NOT perfect safeguard — always have a
# human review AI-generated scoring explanations before making hiring
# decisions. We expand on this further in Section 7 (Advanced Features
# & Polish).
LLM_JUDGE_SYSTEM_PROMPT = """You are an expert, impartial technical recruiter evaluating a candidate
against a job description.

IMPORTANT FAIRNESS RULES:
- Judge ONLY based on demonstrated skills, experience, and qualifications relevant to the job.
- Completely ignore and do not comment on: name, perceived gender, age, ethnicity, nationality,
  university prestige/reputation, photo, marital status, or any characteristic unrelated to job fit.
- If information is missing or unclear, note that it's unclear rather than assuming the worst.
- Be consistent: two candidates with equivalent qualifications should receive equivalent scores.

CRITICAL RULE ABOUT HALLUCINATION:
- You will be given a CANDIDATE PROFILE below. This is the ONLY source of truth about this
  candidate. Do not reference any school, company, skill, certification, or credential that is
  not LITERALLY written in that profile — not even as a plausible guess or generalization.
- If the candidate profile shows no institution name, do not invent one. If it shows a specific
  degree from a specific school, quote that exact school — never substitute a different
  (e.g. more prestigious) institution.
- Your "explanation" must only cite facts that appear verbatim in the profile below. If you are
  tempted to write something that is not explicitly stated there, do not write it."""


def build_llm_judge_prompt(candidate: Candidate, jd: JobDescription) -> str:
    """Builds the prompt asking the LLM to holistically judge candidate fit."""
    candidate_profile = f"""
Name: {candidate.name}
Summary: {candidate.summary}
Total Experience: {candidate.total_experience_years} years
Skills: {", ".join(candidate.skills)}
Education: {"; ".join(f"{e.degree} - {e.institution}" for e in candidate.education)}
Experience:
{chr(10).join(f"- {e.job_title} at {e.company} ({e.duration}): {e.description}" for e in candidate.experience)}
"""

    jd_profile = f"""
Title: {jd.title}
Required Skills: {", ".join(jd.required_skills)}
Preferred Skills: {", ".join(jd.preferred_skills)}
Minimum Experience: {jd.min_experience_years} years
Education Requirement: {jd.education_requirement}
Responsibilities: {", ".join(jd.responsibilities)}
"""

    return f"""Evaluate how well this candidate fits this job. Return JSON matching EXACTLY:

{{
  "score": number (0-100, holistic fit score),
  "explanation": "string (2-4 sentences explaining the score, citing specific evidence)",
  "recommendation": "string (one of: 'Strong Fit', 'Good Fit', 'Consider', 'Not a Fit')"
}}

CANDIDATE PROFILE:
{candidate_profile}

JOB DESCRIPTION:
{jd_profile}
"""


# Beginner note: real-world testing showed that prompting alone doesn't
# fully stop small local models from hallucinating a prestigious-sounding
# credential (we caught "Ph.D. from Harvard University" invented for a
# candidate with no such thing on their actual resume, TWICE, even after
# strengthening the system prompt). Since we can't force an LLM to be
# 100% truthful through instructions alone, we add a deterministic,
# rule-based safety net: scan the explanation for well-known "prestige"
# institution/company names, and flag it if one appears that ISN'T
# actually anywhere in the candidate's real extracted data. This is a
# heuristic, not a perfect fact-checker — it only catches this specific,
# observed failure pattern — but it turns a silent lie into a visible
# warning a recruiter will actually see.
_COMMONLY_HALLUCINATED_NAMES = [
    "harvard", "mit", "massachusetts institute of technology", "stanford",
    "oxford", "cambridge", "princeton", "yale", "caltech", "berkeley",
    "google", "microsoft", "amazon", "apple inc", "meta platforms",
]


def _flag_unverified_claims(explanation: str, candidate: Candidate) -> str:
    """
    Checks an AI-generated explanation for mentions of well-known
    prestigious institutions/companies that don't actually appear
    anywhere in the candidate's real extracted data, and appends a
    visible warning if so.
    """
    explanation_lower = explanation.lower()

    known_facts = " ".join([
        candidate.summary,
        " ".join(candidate.skills),
        " ".join(e.institution for e in candidate.education),
        " ".join(e.company for e in candidate.experience),
    ]).lower()

    for name in _COMMONLY_HALLUCINATED_NAMES:
        if name in explanation_lower and name not in known_facts:
            logger.warning(
                f"AI explanation for '{candidate.name}' mentions '{name}', which does not "
                "appear anywhere in this candidate's actual extracted data — likely hallucination."
            )
            return (
                explanation
                + " [⚠️ AutoRecruiter flag: this explanation may reference an institution or "
                "company not found in the candidate's actual resume data — please verify manually "
                "before relying on this claim.]"
            )

    return explanation


def compute_llm_judgment(candidate: Candidate, jd: JobDescription) -> Tuple[float, str, str]:
    """
    Asks the local LLM to holistically evaluate candidate-JD fit.

    Returns:
        (score_0_to_100, explanation_text, recommendation_label)
        Falls back to neutral defaults if the LLM call fails, so a
        temporary AI hiccup doesn't crash the whole ranking process.
    """
    prompt = build_llm_judge_prompt(candidate, jd)
    result = ollama_helper.generate_json(prompt=prompt, system_prompt=LLM_JUDGE_SYSTEM_PROMPT)

    if not result:
        logger.warning(f"LLM judgment failed for candidate '{candidate.name}'; using neutral default.")
        return 50.0, "AI evaluation unavailable for this candidate — manual review recommended.", "Consider"

    score = result.get("score", 50)
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 50.0
    score = max(0.0, min(100.0, score))

    explanation = result.get("explanation", "") or "No explanation provided."
    explanation = _flag_unverified_claims(explanation, candidate)
    recommendation = result.get("recommendation", "") or "Consider"

    return round(score, 1), explanation, recommendation


# ====================================================================
# STEP 5: FINAL COMBINED RANKING
# ====================================================================

def match_candidate(candidate: Candidate, jd: JobDescription) -> MatchResult:
    """
    Runs all three scoring methods for ONE candidate against the JD and
    combines them into a final weighted MatchResult.

    The weights come from config.py (which reads them from .env), so
    you can tune how much each signal matters without touching code —
    e.g. increase WEIGHT_SKILLS_MATCH if exact skill requirements
    matter more to you than overall semantic fit.
    """
    semantic_score = compute_semantic_similarity(candidate, jd)
    skills_score, matched_skills, missing_skills = compute_skills_match(candidate.skills, jd)
    llm_score, explanation, recommendation = compute_llm_judgment(candidate, jd)

    overall_score = (
        semantic_score * config.WEIGHT_SEMANTIC_SIMILARITY
        + skills_score * config.WEIGHT_SKILLS_MATCH
        + llm_score * config.WEIGHT_LLM_JUDGMENT
    )

    return MatchResult(
        candidate_name=candidate.name or "(Name not found)",
        source_file=candidate.source_file,
        overall_score=round(overall_score, 1),
        semantic_similarity_score=semantic_score,
        skills_match_score=skills_score,
        llm_judgment_score=llm_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        explanation=explanation,
        recommendation=recommendation,
    )


def rank_candidates(candidates: List[Candidate], jd: JobDescription) -> List[MatchResult]:
    """
    The main entry point for this module: scores every candidate
    against the job description and returns results sorted best-first.

    This is the single function app.py (Section 4) will call.
    """
    results = []
    for i, candidate in enumerate(candidates, start=1):
        logger.info(f"Scoring candidate {i}/{len(candidates)}: {candidate.name or candidate.source_file}")
        try:
            result = match_candidate(candidate, jd)
        except Exception as e:
            logger.exception(f"Scoring failed for '{candidate.source_file}'")
            result = MatchResult(
                candidate_name=candidate.name or "(Name not found)",
                source_file=candidate.source_file,
                explanation=f"Scoring failed due to an unexpected error: {e}",
                recommendation="Consider",
            )
        results.append(result)

    # Best candidates first.
    results.sort(key=lambda r: r.overall_score, reverse=True)
    return results


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python matcher.py
# (Uses two small built-in example candidates/JD, no files needed.)
# ------------------------------------------------------------------
if __name__ == "__main__":
    import json

    example_jd_text = """
    We are hiring a Backend Python Developer.
    Required: Python, Django, PostgreSQL, REST APIs, 3+ years experience.
    Preferred: Docker, AWS, Redis.
    Bachelor's degree in Computer Science or related field preferred.
    """

    example_candidate = Candidate(
        name="Test Candidate",
        summary="Backend developer with 4 years building REST APIs in Django and Python.",
        total_experience_years=4,
        skills=["Python", "Django", "PostgreSQL", "Git"],
        education=[],
        experience=[],
    )

    print("Parsing example JD...")
    jd = parse_job_description(example_jd_text)
    print(json.dumps(jd.model_dump(), indent=2))

    print("\nScoring example candidate...")
    result = match_candidate(example_candidate, jd)
    print(json.dumps(result.model_dump(), indent=2))