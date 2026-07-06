"""
utils/export_helper.py
========================
Beginner note:
This file handles turning our ranking results into downloadable files.
Keeping export logic separate from app.py means:
  - app.py stays focused on UI logic (what the user sees/clicks)
  - export logic can be tested and reused independently (e.g. later
    if we add a command-line report generator, it can reuse this file)

Three export formats are supported:
  1. CSV   - simple, opens in any spreadsheet program
  2. Excel - formatted .xlsx, nicer for sharing with non-technical people
  3. PDF   - a readable "shortlist report" with justifications, good for
             printing or attaching to an email to a hiring manager
"""

import io
import sys
from pathlib import Path
from datetime import datetime
from typing import List

import pandas as pd
from fpdf import FPDF
from loguru import logger

# See utils/ollama_helper.py for why this path fix is needed.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import MatchResult


def results_to_dataframe(results: List[MatchResult]) -> pd.DataFrame:
    """
    Converts a list of MatchResult objects into a pandas DataFrame —
    the format both the Streamlit table AND our CSV/Excel exports use.

    Beginner note: keeping this conversion in ONE function means the
    on-screen table and the exported file always show exactly the same
    columns/data, with no risk of them drifting apart over time.
    """
    rows = []
    for rank, result in enumerate(results, start=1):
        rows.append({
            "Rank": rank,
            "Candidate": result.candidate_name,
            "File": result.source_file,
            "Overall Score": result.overall_score,
            "Semantic Match": result.semantic_similarity_score,
            "Skills Match": result.skills_match_score,
            "AI Judgment": result.llm_judgment_score,
            "Recommendation": result.recommendation,
            "Matched Skills": ", ".join(result.matched_skills),
            "Missing Skills": ", ".join(result.missing_skills),
            "Explanation": result.explanation,
        })
    return pd.DataFrame(rows)


def export_to_csv(results: List[MatchResult]) -> bytes:
    """
    Returns CSV file contents as bytes, ready for a Streamlit download
    button.
    """
    df = results_to_dataframe(results)
    return df.to_csv(index=False).encode("utf-8")


def export_to_excel(results: List[MatchResult]) -> bytes:
    """
    Returns an .xlsx Excel file as bytes, with basic formatting
    (bold header row, auto-sized columns) so it looks presentable
    when opened, not just a plain data dump.
    """
    df = results_to_dataframe(results)

    # Beginner note: we write to an in-memory buffer (io.BytesIO) instead
    # of a real file on disk, since Streamlit's download button just
    # needs the raw bytes — no need to manage a temp file.
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Candidate Ranking")

        # Basic formatting: bold headers, reasonable column widths.
        worksheet = writer.sheets["Candidate Ranking"]
        for col_idx, column in enumerate(df.columns, start=1):
            max_length = max(df[column].astype(str).map(len).max(), len(column))
            # Cap width so long "Explanation" text doesn't make the
            # column absurdly wide.
            worksheet.column_dimensions[worksheet.cell(row=1, column=col_idx).column_letter].width = min(max_length + 2, 50)

    buffer.seek(0)
    return buffer.getvalue()


def _sanitize_for_pdf(text: str) -> str:
    """
    Beginner note: fpdf2's default fonts (Helvetica/Arial) only support
    a limited character set (similar to Latin-1). Resumes/JDs can contain
    special characters (curly quotes, em-dashes, emoji, non-Latin scripts)
    that would otherwise crash PDF generation. This function replaces
    unsupported characters with safe equivalents instead of crashing.
    """
    if not text:
        return ""
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u2022": "-",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    # Final safety net: drop any remaining character the PDF font can't render.
    return text.encode("latin-1", errors="ignore").decode("latin-1")


def export_shortlist_pdf(results: List[MatchResult], jd_title: str = "Job Opening", top_n: int = None) -> bytes:
    """
    Generates a readable PDF "shortlist report" — one page summary per
    candidate with their score and the AI's justification. Designed to
    be attached to an email to a hiring manager who doesn't need to
    open the app themselves.

    Args:
        results: Ranked MatchResult list (best first).
        jd_title: Job title, shown in the report header.
        top_n: If set, only include the top N candidates in the report
               (useful for a "shortlist" of, say, the top 5).
    """
    if top_n:
        results = results[:top_n]

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- Cover / header page ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, _sanitize_for_pdf(f"Candidate Shortlist Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, _sanitize_for_pdf(f"Position: {jd_title}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Candidates included: {len(results)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # --- One section per candidate ---
    for rank, result in enumerate(results, start=1):
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, _sanitize_for_pdf(f"#{rank}. {result.candidate_name} — {result.overall_score}/100"),
                 new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, _sanitize_for_pdf(f"Recommendation: {result.recommendation}"), new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, _sanitize_for_pdf(
            f"Semantic Fit: {result.semantic_similarity_score}  |  "
            f"Skills Match: {result.skills_match_score}  |  "
            f"AI Judgment: {result.llm_judgment_score}"
        ), new_x="LMARGIN", new_y="NEXT")

        if result.matched_skills:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, "Matched Skills:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, _sanitize_for_pdf(", ".join(result.matched_skills)))

        if result.missing_skills:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, "Missing Skills:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, _sanitize_for_pdf(", ".join(result.missing_skills)))

        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, "Justification:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, _sanitize_for_pdf(result.explanation or "No explanation available."))

        pdf.ln(6)

    # fpdf2's output() returns a bytearray; Streamlit's download_button wants bytes.
    return bytes(pdf.output())


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python utils/export_helper.py
# ------------------------------------------------------------------
if __name__ == "__main__":
    from models import MatchResult

    sample_results = [
        MatchResult(
            candidate_name="Alice Example",
            source_file="alice.pdf",
            overall_score=88.5,
            semantic_similarity_score=90.0,
            skills_match_score=85.0,
            llm_judgment_score=90.0,
            matched_skills=["Python", "Django"],
            missing_skills=["AWS"],
            explanation="Strong technical alignment with 4 years of relevant backend experience.",
            recommendation="Strong Fit",
        ),
    ]

    csv_bytes = export_to_csv(sample_results)
    print(f"CSV export: {len(csv_bytes)} bytes")

    excel_bytes = export_to_excel(sample_results)
    print(f"Excel export: {len(excel_bytes)} bytes")

    pdf_bytes = export_shortlist_pdf(sample_results, jd_title="Backend Developer")
    print(f"PDF export: {len(pdf_bytes)} bytes")

    with open("test_export.pdf", "wb") as f:
        f.write(pdf_bytes)
    print("Saved test_export.pdf — open it to check formatting.")