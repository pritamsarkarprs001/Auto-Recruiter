"""
app.py
=======
Beginner note:
This is the MAIN file you run to start AutoRecruiter:
    streamlit run app.py

Streamlit turns this plain Python script into a web app automatically.
A few Streamlit concepts you'll see used throughout this file:

  - st.session_state: Streamlit re-runs this ENTIRE script from top to
    bottom every time you click a button or change an input. Without
    session_state, we'd lose all our parsed candidates every time!
    session_state is a dictionary-like object that persists across
    those re-runs, for as long as your browser tab stays open.

  - st.button("Label"): returns True for exactly ONE re-run (the one
    right after it's clicked), then False again. That's why we
    combine buttons with session_state to "remember" the results.

  - Widgets with a `key=` parameter automatically save their value in
    session_state under that key, so we can read it back later.

This file is intentionally the "glue" layer — it doesn't contain any
parsing or scoring logic itself. All of that lives in parser.py and
matcher.py, which keeps this UI file focused and easy to follow.
"""

import streamlit as st
import pandas as pd
from pathlib import Path

# ------------------------------------------------------------------
# ONE-TIME APP SETUP
# ------------------------------------------------------------------
# Beginner note: set_page_config() MUST be the very first Streamlit
# command that runs — even before cached function calls. Some Streamlit
# commands (like the "Running..." spinner that @st.cache_resource shows
# by default on first run) count as a "command" too, so this has to
# come before ANY other st.* usage, including the cache decorator call
# below.
st.set_page_config(
    page_title="AutoRecruiter",
    page_icon="🧑‍💼",
    layout="wide",
)

import config
from utils.logger_setup import setup_logger
from utils import ollama_helper, export_helper
import parser
import matcher
import db
import role_templates
import interview_generator
from models import Candidate, JobDescription, MatchResult


# Beginner note: Streamlit re-runs this whole file on every interaction,
# but @st.cache_resource makes sure the logger is only configured ONCE
# per app session, not every single re-run. show_spinner=False avoids
# it ever rendering a UI element that could conflict with page config.
@st.cache_resource(show_spinner=False)
def init_logger():
    return setup_logger()

logger = init_logger()


# Beginner note: same idea as the logger above — we only want to create
# the database tables ONCE per app session, not on every re-run.
@st.cache_resource(show_spinner=False)
def init_database():
    db.init_db()
    return True

init_database()


# ------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# ------------------------------------------------------------------
# Beginner note: this pattern ("if key not in session_state: set a
# default") ensures these variables exist the FIRST time the app loads,
# without overwriting them on every later re-run (which would erase
# your results every time you clicked something).
if "candidates" not in st.session_state:
    st.session_state.candidates = []          # List[Candidate] — parsed resumes
if "match_results" not in st.session_state:
    st.session_state.match_results = []       # List[MatchResult] — ranked scores
if "jd" not in st.session_state:
    st.session_state.jd = None                # JobDescription — the parsed job description
if "is_processing" not in st.session_state:
    st.session_state.is_processing = False    # Guards against double-clicking "Process" mid-run


# ------------------------------------------------------------------
# SIDEBAR: status, settings, instructions
# ------------------------------------------------------------------
with st.sidebar:
    st.title("🧑‍💼 AutoRecruiter")
    st.caption("100% local AI recruitment assistant")

    st.divider()
    st.subheader("System Status")

    # Beginner note: we check Ollama's connection every time the sidebar
    # renders so the user immediately sees if something's wrong, rather
    # than waiting until they click "Process" and get a confusing error.
    if ollama_helper.check_ollama_connection():
        st.success("Ollama: Connected")
        available_models = ollama_helper.list_available_models()
        if config.OLLAMA_TEXT_MODEL not in available_models:
            st.warning(
                f"Model '{config.OLLAMA_TEXT_MODEL}' not found. "
                f"Run: ollama pull {config.OLLAMA_TEXT_MODEL}"
            )
    else:
        st.error("Ollama: Not connected")
        st.caption("Make sure Ollama is installed and running (see README).")

    st.divider()
    st.subheader("Scoring Weights")
    st.caption("Adjust these in your .env file")
    st.text(f"Semantic Similarity: {config.WEIGHT_SEMANTIC_SIMILARITY:.0%}")
    st.text(f"Skills Match:        {config.WEIGHT_SKILLS_MATCH:.0%}")
    st.text(f"AI Judgment:         {config.WEIGHT_LLM_JUDGMENT:.0%}")

    st.divider()
    if st.button("Clear All Results", use_container_width=True):
        st.session_state.candidates = []
        st.session_state.match_results = []
        st.session_state.jd = None
        st.session_state.is_processing = False
        st.rerun()


# ------------------------------------------------------------------
# MAIN PAGE HEADER
# ------------------------------------------------------------------
st.title("AutoRecruiter — AI Recruitment Automation")
st.caption("Upload resumes and a job description to get an AI-ranked shortlist — fully local, no cloud APIs.")

tab_upload, tab_results, tab_database = st.tabs(
    ["📤 Upload & Process", "📊 Results & Rankings", "🗄️ Candidate Database"]
)


# ==================================================================
# TAB 1: UPLOAD & PROCESS
# ==================================================================
with tab_upload:
    col1, col2 = st.columns(2)

    # --- Job Description input ---
    with col1:
        st.subheader("1. Job Description")
        jd_input_method = st.radio(
            "How would you like to provide the job description?",
            ["Paste text", "Use a template", "Upload file"],
            horizontal=True,
            key="jd_input_method",
        )

        jd_text = ""
        if jd_input_method == "Paste text":
            jd_text = st.text_area(
                "Paste the job description here",
                height=300,
                placeholder="e.g. We are hiring a Backend Python Developer...\n\nRequired: Python, Django, PostgreSQL...",
                key="jd_text_input",
            )
        elif jd_input_method == "Use a template":
            template_name = st.selectbox(
                "Choose a role template as a starting point",
                options=role_templates.get_template_names(),
                key="jd_template_select",
            )
            template_text = role_templates.get_template(template_name)
            # Beginner note: showing the template in an EDITABLE text_area
            # (not read-only) lets the user tweak specifics — e.g. change
            # "2+ years" to "5+ years", or add a company-specific skill —
            # without having to start from a blank page.
            jd_text = st.text_area(
                "Edit the template to match your actual opening",
                value=template_text,
                height=300,
                key="jd_template_text",
            )
        else:
            jd_file = st.file_uploader(
                "Upload job description file",
                type=["pdf", "docx", "txt"],
                key="jd_file_upload",
            )
            if jd_file:
                # Save temporarily so parser.py's extraction functions
                # (which expect a file path) can read it.
                temp_jd_path = config.RESUME_STORAGE_DIR / f"_jd_{jd_file.name}"
                with open(temp_jd_path, "wb") as f:
                    f.write(jd_file.getbuffer())
                try:
                    if jd_file.name.lower().endswith(".txt"):
                        jd_text = temp_jd_path.read_text(encoding="utf-8", errors="ignore")
                    else:
                        jd_text = parser.extract_raw_text(str(temp_jd_path))
                    st.text_area("Extracted job description", value=jd_text, height=200, disabled=True)
                except Exception as e:
                    st.error(f"Could not read job description file: {e}")

    # --- Resume upload ---
    with col2:
        st.subheader("2. Candidate Resumes")
        uploaded_resumes = st.file_uploader(
            "Upload one or more resumes",
            type=["pdf", "docx", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="resume_uploads",
        )
        if uploaded_resumes:
            st.info(f"{len(uploaded_resumes)} resume(s) ready to process.")
            with st.expander("View uploaded files"):
                for f in uploaded_resumes:
                    st.text(f"• {f.name} ({f.size / 1024:.1f} KB)")

    st.divider()

    st.caption(
        "⏳ Each resume typically takes 30 seconds to a few minutes to process on CPU "
        "(depends on your hardware and model size). The page may look idle during this "
        "time — that's normal, please don't click Process again or refresh the page."
    )

    # --- Process button ---
    process_clicked = st.button(
        "🚀 Process & Rank Candidates",
        type="primary",
        use_container_width=True,
        disabled=not (jd_text and uploaded_resumes) or st.session_state.is_processing,
    )

    if not jd_text or not uploaded_resumes:
        st.caption("⚠️ Provide both a job description and at least one resume to continue.")

    if process_clicked:
        st.session_state.is_processing = True

        if not ollama_helper.check_ollama_connection():
            st.error(
                "Cannot reach Ollama. Please make sure it's installed and running, then try again."
            )
            st.session_state.is_processing = False
        else:
            # ----------------------------------------------------
            # STEP 1: Save uploaded resumes to disk
            # ----------------------------------------------------
            # Beginner note: parser.py's functions expect file PATHS, not
            # in-memory Streamlit UploadedFile objects, so we write each
            # one to our data/resumes/ folder first.
            saved_paths = []
            for uploaded_file in uploaded_resumes:
                save_path = config.RESUME_STORAGE_DIR / uploaded_file.name
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                saved_paths.append(str(save_path))

            # ----------------------------------------------------
            # STEP 2: Parse each resume, showing live progress
            # ----------------------------------------------------
            progress_bar = st.progress(0, text="Starting resume parsing...")
            candidates = []
            for i, path in enumerate(saved_paths, start=1):
                filename = Path(path).name
                progress_bar.progress(
                    i / len(saved_paths),
                    text=f"Parsing resume {i}/{len(saved_paths)}: {filename} (this can take a minute per resume)",
                )
                candidate = parser.parse_resume(path)
                candidates.append(candidate)
            progress_bar.empty()

            st.session_state.candidates = candidates

            # ----------------------------------------------------
            # STEP 3: Parse the job description
            # ----------------------------------------------------
            with st.spinner("Analyzing job description..."):
                jd = matcher.parse_job_description(jd_text)
            st.session_state.jd = jd

            # ----------------------------------------------------
            # STEP 4: Score and rank all candidates
            # ----------------------------------------------------
            progress_bar = st.progress(0, text="Starting candidate scoring...")
            results = []
            for i, candidate in enumerate(candidates, start=1):
                progress_bar.progress(
                    i / len(candidates),
                    text=f"Scoring candidate {i}/{len(candidates)}: {candidate.name or candidate.source_file}",
                )
                try:
                    result = matcher.match_candidate(candidate, jd)
                except Exception as e:
                    logger.exception(f"Scoring failed for {candidate.source_file}")
                    result = MatchResult(
                        candidate_name=candidate.name or "(Name not found)",
                        source_file=candidate.source_file,
                        explanation=f"Scoring failed: {e}",
                        recommendation="Consider",
                    )
                results.append(result)
            progress_bar.empty()

            results.sort(key=lambda r: r.overall_score, reverse=True)
            st.session_state.match_results = results

            # Surface any parsing warnings so the user knows if a
            # particular resume needs manual review.
            candidates_with_warnings = [c for c in candidates if c.parse_warnings]
            if candidates_with_warnings:
                with st.expander(f"⚠️ {len(candidates_with_warnings)} file(s) had parsing warnings", expanded=False):
                    for c in candidates_with_warnings:
                        st.warning(f"**{c.source_file}**: {'; '.join(c.parse_warnings)}")

            st.success(f"Done! Scored {len(results)} candidate(s). See the 'Results & Rankings' tab.")
            st.session_state.is_processing = False


# ==================================================================
# TAB 2: RESULTS & RANKINGS
# ==================================================================
with tab_results:
    results = st.session_state.match_results
    candidates = st.session_state.candidates

    if not results:
        st.info("No results yet — process some resumes in the 'Upload & Process' tab first.")
    else:
        # ----------------------------------------------------
        # Filters
        # ----------------------------------------------------
        st.subheader("Filters")
        filter_col1, filter_col2, filter_col3 = st.columns(3)

        with filter_col1:
            min_score = st.slider("Minimum overall score", 0, 100, 0)
        with filter_col2:
            all_recommendations = sorted(set(r.recommendation for r in results))
            selected_recommendations = st.multiselect(
                "Recommendation", options=all_recommendations, default=all_recommendations
            )
        with filter_col3:
            search_name = st.text_input("Search by candidate name", "")

        filtered_results = [
            r for r in results
            if r.overall_score >= min_score
            and r.recommendation in selected_recommendations
            and (search_name.lower() in r.candidate_name.lower() if search_name else True)
        ]

        st.caption(f"Showing {len(filtered_results)} of {len(results)} candidates")

        # ----------------------------------------------------
        # Ranked table
        # ----------------------------------------------------
        st.subheader("Ranked Candidates")
        df = export_helper.results_to_dataframe(filtered_results)
        # Beginner note: st.dataframe is sortable by clicking column
        # headers right in the browser — no extra code needed for that.
        st.dataframe(
            df.drop(columns=["Matched Skills", "Missing Skills", "Explanation"]),
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------------
        # Export buttons
        # ----------------------------------------------------
        st.subheader("Export")
        export_col1, export_col2, export_col3 = st.columns(3)

        jd_title = st.session_state.jd.title if st.session_state.jd else "Job Opening"

        with export_col1:
            st.download_button(
                "⬇️ Download CSV",
                data=export_helper.export_to_csv(filtered_results),
                file_name="candidate_ranking.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with export_col2:
            st.download_button(
                "⬇️ Download Excel",
                data=export_helper.export_to_excel(filtered_results),
                file_name="candidate_ranking.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with export_col3:
            st.download_button(
                "⬇️ Download Shortlist PDF",
                data=export_helper.export_shortlist_pdf(filtered_results, jd_title=jd_title),
                file_name="shortlist_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        st.divider()

        # ----------------------------------------------------
        # Save to permanent database
        # ----------------------------------------------------
        # Beginner note: everything above lives only in st.session_state,
        # which is erased if you close the browser tab or restart the
        # app. Saving to the database (db.py) makes candidates permanent
        # and searchable across future sessions — see the "Candidate
        # Database" tab.
        st.subheader("Save for Later")
        st.caption(
            "Save these candidates to your permanent local database so you can find them "
            "again later, even for a different job opening (see the 'Candidate Database' tab)."
        )
        if st.button("💾 Save All Candidates to Database", use_container_width=True):
            candidates_by_file = {c.source_file: c for c in candidates}
            saved_count = 0
            for result in filtered_results:
                candidate = candidates_by_file.get(result.source_file)
                if candidate:
                    db.save_candidate(candidate)
                    saved_count += 1
            st.success(f"Saved {saved_count} candidate(s) to the database.")

        st.divider()

        # ----------------------------------------------------
        # Per-candidate detail expanders
        # ----------------------------------------------------
        st.subheader("Candidate Details")

        # Build a quick lookup so we can show full Candidate info
        # (education, experience, etc.) alongside each MatchResult.
        candidates_by_file = {c.source_file: c for c in candidates}

        for rank, result in enumerate(filtered_results, start=1):
            candidate = candidates_by_file.get(result.source_file)

            with st.expander(f"#{rank} — {result.candidate_name} ({result.overall_score}/100 — {result.recommendation})"):
                score_col, info_col = st.columns([1, 2])

                with score_col:
                    st.metric("Overall Score", f"{result.overall_score}/100")
                    st.metric("Semantic Fit", f"{result.semantic_similarity_score}/100")
                    st.metric("Skills Match", f"{result.skills_match_score}/100")
                    st.metric("AI Judgment", f"{result.llm_judgment_score}/100")

                with info_col:
                    st.markdown(f"**AI Explanation:** {result.explanation}")

                    if result.matched_skills:
                        st.markdown(f"**✅ Matched Skills:** {', '.join(result.matched_skills)}")
                    if result.missing_skills:
                        st.markdown(f"**❌ Missing Skills:** {', '.join(result.missing_skills)}")

                    if candidate:
                        st.markdown(f"**Contact:** {candidate.email} | {candidate.phone} | {candidate.location}")
                        st.markdown(f"**Summary:** {candidate.summary}")

                        if candidate.education:
                            st.markdown("**Education:**")
                            for edu in candidate.education:
                                st.text(f"  • {edu.degree}, {edu.institution} ({edu.year})")

                        if candidate.experience:
                            st.markdown("**Experience:**")
                            for exp in candidate.experience:
                                st.text(f"  • {exp.job_title} at {exp.company} ({exp.duration})")
                                if exp.description:
                                    st.caption(f"    {exp.description}")

                        if candidate.certifications:
                            st.markdown(f"**Certifications:** {', '.join(candidate.certifications)}")

                        if candidate.parse_warnings:
                            st.warning(f"Parsing notes: {'; '.join(candidate.parse_warnings)}")

                        st.divider()

                        # ----------------------------------------------------
                        # Interview question generator
                        # ----------------------------------------------------
                        # Beginner note: unlike resume parsing/scoring, writing
                        # good interview questions is a genuinely open-ended
                        # task that plays to an LLM's strengths — there's no
                        # single "correct" set of questions to extract, so
                        # this doesn't carry the same hallucination risk we
                        # saw with structured data extraction.
                        interview_key = f"interview_{result.source_file}_{rank}"
                        if st.button("🎤 Generate Interview Questions", key=f"btn_{interview_key}"):
                            with st.spinner("Generating tailored interview questions..."):
                                questions = interview_generator.generate_interview_questions(
                                    candidate, st.session_state.jd
                                )
                            st.session_state[interview_key] = questions

                        if interview_key in st.session_state:
                            questions = st.session_state[interview_key]
                            if questions["technical_questions"]:
                                st.markdown("**🔧 Technical Questions:**")
                                for q in questions["technical_questions"]:
                                    st.markdown(f"- {q}")
                            if questions["experience_questions"]:
                                st.markdown("**💼 Experience Questions:**")
                                for q in questions["experience_questions"]:
                                    st.markdown(f"- {q}")
                            if questions["gap_questions"]:
                                st.markdown("**🔍 Skill Gap Questions:**")
                                for q in questions["gap_questions"]:
                                    st.markdown(f"- {q}")
                            if not any(questions.values()):
                                st.info("Question generation didn't return results — try again, or check Ollama is running.")


# ==================================================================
# TAB 3: CANDIDATE DATABASE (persistent across sessions)
# ==================================================================
with tab_database:
    st.subheader("Your Saved Candidate Database")
    st.caption(
        "Candidates saved here persist across app restarts, and can be found again "
        "via semantic search — even for a completely different job opening later."
    )

    stats = db.get_database_stats()
    st.metric("Total Saved Candidates", stats["total_saved_candidates"])

    st.divider()

    # ----------------------------------------------------
    # Semantic search across ALL saved candidates
    # ----------------------------------------------------
    st.subheader("🔍 Semantic Search")
    st.caption(
        "Search using natural language, e.g. 'machine learning engineer with NLP experience' — "
        "this finds conceptually similar candidates even if they never use those exact words."
    )

    search_col1, search_col2 = st.columns([4, 1])
    with search_col1:
        search_query = st.text_input(
            "Search query", placeholder="e.g. backend developer with cloud experience",
            label_visibility="collapsed",
        )
    with search_col2:
        search_clicked = st.button("Search", use_container_width=True)

    if search_clicked and search_query:
        with st.spinner("Searching..."):
            search_results = db.semantic_search(search_query, top_k=10)

        if not search_results:
            st.info("No saved candidates found. Save some candidates first (see 'Results & Rankings' tab).")
        else:
            st.caption(f"Found {len(search_results)} result(s)")
            for candidate, similarity in search_results:
                with st.expander(f"{candidate.name or '(Name not found)'} — {similarity}% match"):
                    st.markdown(f"**Contact:** {candidate.email} | {candidate.phone} | {candidate.location}")
                    st.markdown(f"**Summary:** {candidate.summary}")
                    if candidate.skills:
                        st.markdown(f"**Skills:** {', '.join(candidate.skills)}")

    st.divider()

    # ----------------------------------------------------
    # Browse / manage all saved candidates
    # ----------------------------------------------------
    st.subheader("📋 All Saved Candidates")

    all_saved = db.get_all_candidates()

    if not all_saved:
        st.info("No candidates saved yet. Process resumes in 'Upload & Process', then use "
                "'💾 Save All Candidates to Database' in the 'Results & Rankings' tab.")
    else:
        for candidate in all_saved:
            candidate_id = db._generate_candidate_id(candidate)
            col_info, col_delete = st.columns([5, 1])
            with col_info:
                with st.expander(f"{candidate.name or '(Name not found)'} — {candidate.source_file}"):
                    st.markdown(f"**Contact:** {candidate.email} | {candidate.phone} | {candidate.location}")
                    st.markdown(f"**Summary:** {candidate.summary}")
                    if candidate.skills:
                        st.markdown(f"**Skills:** {', '.join(candidate.skills)}")
                    if candidate.experience:
                        st.markdown("**Experience:**")
                        for exp in candidate.experience:
                            st.text(f"  • {exp.job_title} at {exp.company} ({exp.duration})")
            with col_delete:
                if st.button("🗑️ Delete", key=f"delete_{candidate_id}"):
                    db.delete_candidate(candidate_id)
                    st.rerun()