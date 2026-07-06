"""
agents/crew_orchestrator.py
=============================
Beginner note:
This is the OPTIONAL agentic layer, built with CrewAI.

⚠️ IMPORTANT — READ BEFORE USING:
This feature is entirely optional and NOT required for AutoRecruiter to
work — you already have a complete, reliable pipeline in parser.py,
matcher.py, and app.py. This module is a learning exercise in
"agentic AI" patterns, and it comes with a real cost: it adds MORE LLM
calls on top of what you already have, which will be noticeably slower
on modest hardware (e.g. 8GB RAM, CPU-only laptops). If your machine
already struggles with normal processing speed, skip this section.

WHAT IS "AGENTIC AI" / CrewAI?
Instead of one big function that does everything, we define specialized
"Agents" — each with a role, a goal, and a personality ("backstory") —
and let them collaborate on "Tasks" in a "Crew".

WHY WRAP OUR EXISTING FUNCTIONS AS "TOOLS" INSTEAD OF LETTING AGENTS
FREELY IMPROVISE?
We spent a lot of effort making parser.py and matcher.py reliable:
ATS-style section detection, deterministic regex overrides for
name/email/phone, self-healing data validation, etc. If we let a
CrewAI agent "freely" try to parse a resume from scratch via open-ended
chat, we'd likely reintroduce the exact hallucination problems we
already fixed (e.g. the "John Doe" and "Music Clustering Pipeline"
name bugs).

The genuinely "agentic" value added here is a Reporter Agent that
synthesizes a natural-language hiring recommendation narrative from
already-computed rankings — a task well-suited to free-form LLM
writing, unlike structured data extraction.
"""

import json
import sys
from pathlib import Path
from typing import List

from loguru import logger
from crewai import Agent, Task, Crew, Process
from langchain_community.llms import Ollama
from langchain.tools import tool

# Beginner note: when you run "python agents/crew_orchestrator.py" directly,
# Python only looks inside the "agents" folder for imports — it doesn't
# know about config.py, parser.py, matcher.py, and models.py sitting one
# level up in the project root. This line explicitly adds the project
# root to Python's search path, so those imports work whether this file
# is run directly or imported from elsewhere. See utils/ollama_helper.py
# for the same pattern explained in more detail.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import parser as resume_parser  # renamed to avoid clashing with Python's built-in "parser" naming confusion
import matcher
from models import Candidate, JobDescription, MatchResult


def get_crew_llm():
    """
    Builds the LangChain-compatible LLM object CrewAI agents will use.

    Beginner note: CrewAI defaults to OpenAI's cloud API if you don't
    configure this — which would break our "100% local" requirement and
    require an API key. Pointing it at langchain_community's Ollama
    wrapper keeps everything local, using the same model configured in
    your .env file.
    """
    return Ollama(
        model=config.OLLAMA_TEXT_MODEL,
        base_url=config.OLLAMA_HOST,
        num_ctx=config.OLLAMA_NUM_CTX,
        temperature=0.2,
    )


# ====================================================================
# Beginner note: earlier versions of this file wrapped parser.py and
# matcher.py as CrewAI "tools" for a Parser Agent and Scorer Agent to
# call. That design was removed after testing revealed a real problem
# — see the big comment inside run_agentic_pipeline() below for the
# full story. Parsing and scoring are now called directly as plain
# Python functions, with no agent/tool layer involved at all.
# ====================================================================


# ====================================================================
# AGENT — only ONE is used now (see run_agentic_pipeline docstring below
# for why the Parser/Scorer agents were removed)
# ====================================================================

def build_reporter_agent(llm):
    """
    Defines our one remaining specialist agent. Parsing and scoring are
    no longer routed through agents at all (see below) — only the
    genuinely open-ended writing task uses an LLM agent.
    """
    reporter_agent = Agent(
        role="Hiring Report Writer",
        goal="Write a clear, actionable hiring recommendation summary for a busy hiring manager",
        backstory=(
            "You are a sharp, concise communicator who turns raw candidate scores "
            "into a short executive summary a hiring manager can read in under a "
            "minute. You highlight the top candidates, explain WHY they stand out, "
            "and flag anything that needs human attention (e.g. missing information, "
            "close scores worth a manual look). You NEVER invent facts about a "
            "candidate that aren't in the data you were given."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    return reporter_agent


# ====================================================================
# ORCHESTRATION — the public entry point
# ====================================================================

def run_agentic_pipeline(resume_file_paths: List[str], jd_text: str) -> str:
    """
    Runs the pipeline: parse resumes -> score candidates -> write a
    hiring recommendation report.

    ⚠️ IMPORTANT DESIGN CHANGE — read this if you're comparing against
    an earlier version of this file:

    The first version of this function routed parsing and scoring
    through CrewAI Agents (each with a "tool" wrapping parser.py /
    matcher.py). Real-world testing on a dense, unusual resume revealed
    a serious problem: CrewAI's agent loop doesn't just call a tool and
    pass its result through untouched — the agent's own LLM
    RE-GENERATES a "Final Answer" after seeing the tool's output. Even
    with explicit instructions to "return the data exactly as given,"
    a small local model (llama3.2:3b) ignored that instruction and
    fabricated completely fictional data instead — inventing a PhD from
    Harvard and a fake job at "ABC Corporation" for a candidate whose
    real resume showed neither. The already-correct, already-tested
    output from parser.py was corrupted by passing it through an
    unnecessary extra LLM reasoning step.

    The fix: parsing and scoring are DETERMINISTIC, reliable function
    calls — there's no actual reasoning for an agent to do there, so we
    now call parser.py and matcher.py DIRECTLY in plain Python, with NO
    agent involved. The only step that genuinely benefits from an LLM
    "reasoning" about something is writing the final narrative report
    (ranking candidates, explaining tradeoffs in prose) — so that's the
    ONLY step that still uses a CrewAI Agent.

    This is an important lesson in agentic AI design: wrapping a
    reliable function in an "agent" doesn't just add convenience, it
    adds a new opportunity for the LLM to alter or hallucinate over a
    result that was already correct. Only use an agent where genuine
    open-ended reasoning or writing is actually needed.

    Args:
        resume_file_paths: List of local file paths to resumes.
        jd_text: Raw job description text.

    Returns:
        A plain-text hiring recommendation report written by the Reporter Agent.
    """
    logger.info(f"Starting pipeline for {len(resume_file_paths)} resume(s)...")

    # ------------------------------------------------------------------
    # STEP 1 & 2: Parse and score directly — NO agent involved. These
    # are the exact same reliable, tested functions used by app.py.
    # ------------------------------------------------------------------
    jd = matcher.parse_job_description(jd_text)

    match_results = []
    for file_path in resume_file_paths:
        candidate = resume_parser.parse_resume(file_path)
        result = matcher.match_candidate(candidate, jd)
        match_results.append(result)
        logger.info(f"Scored '{result.candidate_name}': {result.overall_score}/100")

    match_results.sort(key=lambda r: r.overall_score, reverse=True)

    # ------------------------------------------------------------------
    # STEP 3: Hand the ALREADY-COMPUTED, ALREADY-CORRECT scores to a
    # single Reporter Agent whose only job is to write prose about
    # numbers/facts we hand it — not to extract or judge anything itself.
    # ------------------------------------------------------------------
    llm = get_crew_llm()
    reporter_agent = build_reporter_agent(llm)

    results_summary = "\n\n".join(
        f"Candidate: {r.candidate_name}\n"
        f"Overall Score: {r.overall_score}/100\n"
        f"Semantic Fit: {r.semantic_similarity_score} | Skills Match: {r.skills_match_score} | "
        f"AI Judgment: {r.llm_judgment_score}\n"
        f"Matched Skills: {', '.join(r.matched_skills) or 'None'}\n"
        f"Missing Skills: {', '.join(r.missing_skills) or 'None'}\n"
        f"Recommendation: {r.recommendation}\n"
        f"Notes: {r.explanation}"
        for r in match_results
    )

    report_task = Task(
        description=(
            "Below are the ALREADY-COMPUTED scores for each candidate against the job "
            "description. Do not recalculate or second-guess these numbers, and do not "
            "invent any facts about a candidate that aren't listed below.\n\n"
            f"{results_summary}\n\n"
            "Write a concise hiring recommendation report (under 300 words) for a hiring "
            "manager: rank the candidates best-to-worst using the Overall Score, explain "
            "briefly why the top candidate(s) stand out based ONLY on the notes above, "
            "and flag anything that needs human review (e.g. very close scores, or a "
            "'Consider' recommendation worth a manual look)."
        ),
        expected_output="A well-organized, readable hiring recommendation report in plain text.",
        agent=reporter_agent,
    )

    crew = Crew(
        agents=[reporter_agent],
        tasks=[report_task],
        process=Process.sequential,
        verbose=True,
    )

    logger.info("Asking the Reporter Agent to write the final summary...")
    result = crew.kickoff()

    logger.info("Pipeline complete.")
    return str(result)


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python agents/crew_orchestrator.py path/to/resume1.pdf path/to/resume2.pdf
#
# NOTE: this still makes at least 1 LLM call per resume for scoring,
# plus 1 for the final report. Test with just 1-2 resumes first.
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python agents/crew_orchestrator.py <resume1.pdf> [resume2.pdf ...]")
        print("(Uses a small built-in example job description.)")
        sys.exit(1)

    example_jd = """
    We are hiring a Backend Python Developer.
    Required: Python, Django, PostgreSQL, REST APIs, 3+ years experience.
    Preferred: Docker, AWS, Redis.
    """

    report = run_agentic_pipeline(sys.argv[1:], example_jd)
    print("\n" + "=" * 60)
    print("HIRING RECOMMENDATION REPORT")
    print("=" * 60)
    print(report)