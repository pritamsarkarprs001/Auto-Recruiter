"""
db.py
======
Beginner note:
This module lets AutoRecruiter remember candidates ACROSS sessions —
without it, every time you close and reopen the app, all your parsed
resumes would be gone.

We use TWO databases together, because they're good at different things:

  1. SQLite (built into Python, no install needed)
     Our "source of truth" — stores the FULL structured Candidate data
     (name, email, skills, experience, everything) as JSON in a simple
     local file (data/autorecruiter.db). Perfect for exact lookups
     ("get candidate #42") and listing everyone you've ever parsed.

  2. ChromaDB (a local vector database)
     Stores a numeric "fingerprint" (embedding) of each candidate's
     resume, enabling SEMANTIC SEARCH — e.g. "find candidates similar
     to 'machine learning engineer with NLP experience'" even if that
     exact phrase never appears in any resume. SQLite can't do this;
     it only finds exact/pattern text matches.

Together: SQLite answers "what do I know about this candidate?" and
Chroma answers "which saved candidates are conceptually similar to X?"
"""

import json
import os
import sqlite3
import hashlib
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import List, Optional, Tuple

# Beginner note: ChromaDB tries to send anonymous usage analytics to its
# own servers by default. On some ChromaDB/posthog version combinations
# this fails with a harmless but noisy "Failed to send telemetry event"
# message on every operation. Disabling it here keeps your terminal
# clean — it has no effect on any of AutoRecruiter's actual functionality.
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import chromadb
from loguru import logger

import config
from models import Candidate
from matcher import get_embedding_model  # Reuse the SAME embedding model as matcher.py,
                                          # so vectors are consistent and we don't load
                                          # (or download) a second model unnecessarily.


# ====================================================================
# SQLITE SETUP
# ====================================================================

@contextmanager
def get_connection():
    """
    Provides a SQLite database connection as a "context manager"
    (used with Python's `with` statement).

    Beginner note: using `with get_connection() as conn:` guarantees the
    connection is properly closed afterward, even if an error happens
    partway through — you don't have to remember to call conn.close()
    yourself every time.
    """
    conn = sqlite3.connect(str(config.SQLITE_DB_PATH))
    conn.row_factory = sqlite3.Row  # Lets us access columns by name, e.g. row["name"]
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """
    Creates the candidates table if it doesn't already exist.

    Beginner note: `CREATE TABLE IF NOT EXISTS` is safe to run every
    time the app starts — it does nothing if the table is already
    there, so there's no risk of wiping existing data.
    """
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY,
                name TEXT,
                email TEXT,
                source_file TEXT,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
    logger.info(f"Database ready at {config.SQLITE_DB_PATH}")


def _generate_candidate_id(candidate: Candidate) -> str:
    """
    Creates a stable, repeatable ID for a candidate based on their
    resume's raw text content.

    Beginner note: using a hash of the CONTENT (not a random ID) means
    if you accidentally upload and process the exact same resume file
    twice, it updates the same database record instead of creating a
    confusing duplicate entry.
    """
    if candidate.raw_text:
        return hashlib.sha256(candidate.raw_text.encode("utf-8")).hexdigest()[:16]
    # Fallback for the rare case of a candidate with no raw text at all
    # (e.g. a completely failed parse) — still needs SOME unique ID.
    return str(uuid.uuid4())


def save_candidate(candidate: Candidate) -> str:
    """
    Saves (or updates) a candidate in both SQLite and the Chroma vector
    store. This is the main function app.py should call after parsing
    a resume, if the user wants to keep it for future sessions.

    Returns:
        The candidate's unique ID (useful if you want to look it up
        again later).
    """
    candidate_id = _generate_candidate_id(candidate)

    # --- Save to SQLite (the full structured record) ---
    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO candidates (id, name, email, source_file, data_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                candidate_id,
                candidate.name,
                candidate.email,
                candidate.source_file,
                candidate.model_dump_json(),
                datetime.now().isoformat(),
            ),
        )

    # --- Save to Chroma (the semantic search index) ---
    try:
        _upsert_to_vector_store(candidate_id, candidate)
    except Exception as e:
        # Beginner note: if the vector store save fails for some reason
        # (e.g. Chroma temporarily unavailable), we don't want to lose
        # the candidate entirely — SQLite already has it safely. We just
        # log a warning; semantic search simply won't find this
        # candidate until it's saved successfully.
        logger.warning(f"Saved '{candidate.name}' to SQLite, but vector store save failed: {e}")

    logger.info(f"Saved candidate '{candidate.name or candidate.source_file}' (id={candidate_id})")
    return candidate_id


def get_all_candidates() -> List[Candidate]:
    """
    Loads every saved candidate from the database.
    Used by app.py to show a "Candidate Database" view across sessions.
    """
    with get_connection() as conn:
        rows = conn.execute("SELECT data_json FROM candidates ORDER BY created_at DESC").fetchall()

    candidates = []
    for row in rows:
        try:
            candidates.append(Candidate(**json.loads(row["data_json"])))
        except Exception as e:
            logger.error(f"Failed to load a saved candidate from the database: {e}")
    return candidates


def get_candidate_by_id(candidate_id: str) -> Optional[Candidate]:
    """Loads a single candidate by their unique ID, or None if not found."""
    with get_connection() as conn:
        row = conn.execute("SELECT data_json FROM candidates WHERE id = ?", (candidate_id,)).fetchone()

    if not row:
        return None
    return Candidate(**json.loads(row["data_json"]))


def delete_candidate(candidate_id: str):
    """Removes a candidate from both SQLite and the vector store."""
    with get_connection() as conn:
        conn.execute("DELETE FROM candidates WHERE id = ?", (candidate_id,))

    try:
        get_candidate_collection().delete(ids=[candidate_id])
    except Exception as e:
        logger.warning(f"Removed candidate from SQLite, but vector store deletion failed: {e}")

    logger.info(f"Deleted candidate (id={candidate_id})")


def get_database_stats() -> dict:
    """Returns simple stats for display in the UI (e.g. sidebar)."""
    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) as c FROM candidates").fetchone()["c"]
    return {"total_saved_candidates": count}


# ====================================================================
# CHROMADB SETUP (semantic search across saved candidates)
# ====================================================================

_chroma_client = None


def get_chroma_client():
    """
    Returns a persistent Chroma client — "persistent" means the vector
    data is saved to disk (data/chroma_db/) and survives app restarts,
    unlike an in-memory-only database.
    """
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _chroma_client


def get_candidate_collection():
    """
    Returns (creating if needed) the Chroma "collection" — think of a
    collection like a table, but for vectors instead of rows.

    Beginner note: we explicitly set the similarity space to "cosine"
    so that when we compute a similarity score later, the math is
    predictable and matches how matcher.py computes semantic similarity
    elsewhere in the app — keeping scoring consistent across the whole
    project.
    """
    client = get_chroma_client()
    return client.get_or_create_collection(
        name="candidates",
        metadata={"hnsw:space": "cosine"},
    )


def _candidate_embedding_text(candidate: Candidate) -> str:
    """
    Builds the text we actually embed for semantic search. We use the
    same focused fields as matcher.py's semantic similarity (summary +
    skills + experience) rather than the entire raw resume, so search
    results are driven by professional content, not incidental text
    like hobbies or formatting artifacts.
    """
    parts = [candidate.summary] + candidate.skills
    for exp in candidate.experience:
        parts.append(f"{exp.job_title} {exp.description}")
    text = " ".join(p for p in parts if p).strip()
    return text or candidate.raw_text  # Fall back to raw text if structured fields are empty


def _upsert_to_vector_store(candidate_id: str, candidate: Candidate):
    """
    Adds or updates a candidate's embedding in Chroma.

    Beginner note: "upsert" = "update if it exists, insert if it
    doesn't" — Chroma's `.upsert()` method handles this in one call,
    which is exactly what we want since re-processing the same resume
    should update its entry, not create a duplicate.
    """
    text = _candidate_embedding_text(candidate)
    if not text.strip():
        logger.warning(f"No text available to embed for candidate '{candidate.name}' — skipping vector store.")
        return

    model = get_embedding_model()
    embedding = model.encode(text).tolist()

    collection = get_candidate_collection()
    collection.upsert(
        ids=[candidate_id],
        embeddings=[embedding],
        documents=[text],
        metadatas=[{"name": candidate.name or "Unknown", "source_file": candidate.source_file}],
    )


def semantic_search(query: str, top_k: int = 5) -> List[Tuple[Candidate, float]]:
    """
    Searches all SAVED candidates for the ones most conceptually similar
    to a free-text query, e.g. "machine learning engineer with NLP
    experience" — even candidates who never use those exact words.

    This is the "innovative touch" feature: recruiters can search their
    entire historical candidate database instantly, without re-uploading
    or re-processing any resumes.

    Returns:
        A list of (Candidate, similarity_score) tuples, sorted best
        match first. similarity_score is roughly 0-100 (higher = better).
    """
    collection = get_candidate_collection()

    if collection.count() == 0:
        logger.info("Semantic search requested but the candidate database is empty.")
        return []

    model = get_embedding_model()
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
    )

    matches = []
    ids = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for candidate_id, distance in zip(ids, distances):
        candidate = get_candidate_by_id(candidate_id)
        if candidate is None:
            continue  # Was deleted from SQLite but not yet cleaned up in Chroma
        # Cosine distance (with hnsw:space="cosine") is 0 (identical) to
        # 2 (opposite). We convert it to a friendlier 0-100 similarity
        # score, clipped to a sane range.
        similarity_pct = max(0.0, min(1.0, 1.0 - (distance / 2))) * 100
        matches.append((candidate, round(similarity_pct, 1)))

    return matches


# ------------------------------------------------------------------
# Quick manual test — run this file directly:
#     python db.py
# ------------------------------------------------------------------
if __name__ == "__main__":
    init_db()

    test_candidate = Candidate(
        name="Test Candidate",
        email="test@example.com",
        summary="Backend developer with experience in Python and Django REST APIs.",
        skills=["Python", "Django", "PostgreSQL"],
        source_file="test.pdf",
        raw_text="Test Candidate - Backend developer with experience in Python and Django REST APIs.",
    )

    print("Saving test candidate...")
    candidate_id = save_candidate(test_candidate)
    print(f"Saved with id: {candidate_id}")

    print("\nLoading all candidates...")
    all_candidates = get_all_candidates()
    for c in all_candidates:
        print(f"  - {c.name} ({c.email})")

    print("\nTesting semantic search for 'python backend engineer'...")
    results = semantic_search("python backend engineer", top_k=3)
    for candidate, score in results:
        print(f"  - {candidate.name}: {score}% match")

    print("\nDatabase stats:", get_database_stats())

    print("\nCleaning up test candidate...")
    delete_candidate(candidate_id)
    print("Done.")