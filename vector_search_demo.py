"""
Vector Databases Made Easy — SQL Keyword Search vs. Vector Semantic Search
Run:
  python vector_search_demo.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Simple 3D concept-embedding space: [Tech/Hardware, Food/Cooking, Travel/Outdoors]
# Think of a real embedding model (OpenAI/Gemini) doing this in 768–1536 dimensions!
DOCS = [
    ("MacBook battery completely dead, won't boot", np.array([0.96, 0.02, 0.02])),
    ("Best espresso and croissant cafe in Rome",    np.array([0.03, 0.85, 0.52])),
    ("Spring Boot microservices rate limiter guide",np.array([0.65, 0.05, 0.75])),
    ("Mountain hiking trail map for weekend trip",  np.array([0.02, 0.10, 0.98])),
]

QUERY = ("My laptop is not turning on", np.array([0.95, 0.02, 0.03]))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def sql_keyword_match(query_text: str, doc_text: str) -> bool:
    stop = {"my", "is", "not", "on", "in", "for", "and", "the", "a"}
    q_words = {w.lower().strip(".,!?") for w in query_text.split()} - stop
    d_words = {w.lower().strip(".,!?") for w in doc_text.split()} - stop
    return len(q_words & d_words) > 0


def main():
    os.makedirs("results", exist_ok=True)
    q_text, q_vec = QUERY

    scored = []
    for doc_text, doc_vec in DOCS:
        sim = cosine_sim(q_vec, doc_vec)
        sql_hit = sql_keyword_match(q_text, doc_text)
        scored.append((doc_text, sim, sql_hit))
        print(f"Sim: {sim:.3f} | SQL Hit: {sql_hit!s:5} | {doc_text}")

    # Build a crisp, mobile-friendly LinkedIn visual card
    fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor="#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Header
    ax.text(50, 94, "Vector Databases — Made Easy!", color="#38bdf8",
            fontsize=20, fontweight="bold", ha="center")
    ax.text(50, 88, 'Query: "My laptop is not turning on"  (0 exact words match the top result!)',
            color="#e2e8f0", fontsize=11.5, ha="center")

    # Left Card: SQL Database
    sql_box = FancyBboxPatch((3, 12), 44, 69, boxstyle="round,pad=1.2",
                             facecolor="#111827", edgecolor="#ef4444", linewidth=2)
    ax.add_patch(sql_box)
    ax.text(25, 76, "Normal SQL (Keywords)", color="#f87171", fontsize=13.5, fontweight="bold", ha="center")
    ax.text(25, 70, "WHERE text LIKE '%laptop%'", color="#94a3b8", fontsize=9.5, family="monospace", ha="center")
    ax.text(25, 48, "0 Matches Found", color="#fca5a5", fontsize=16, fontweight="bold", ha="center")
    ax.text(25, 34, '"MacBook battery completely dead"\nhas the exact same meaning,\nbut uses different words.\n\nSQL only checks exact text!',
            color="#cbd5e1", fontsize=10, ha="center", va="center", linespacing=1.45)

    # Right Card: Vector Database
    vec_box = FancyBboxPatch((53, 12), 44, 69, boxstyle="round,pad=1.2",
                             facecolor="#111827", edgecolor="#34d399", linewidth=2)
    ax.add_patch(vec_box)
    ax.text(75, 76, "Vector DB (Meaning)", color="#34d399", fontsize=13.5, fontweight="bold", ha="center")
    ax.text(75, 70, "ORDER BY cosine_similarity(vec)", color="#94a3b8", fontsize=9.5, family="monospace", ha="center")

    y_pos = 60
    for doc_text, sim, _ in sorted(scored, key=lambda x: x[1], reverse=True):
        is_top = sim > 0.99
        c = "#34d399" if is_top else "#64748b"
        short = doc_text if len(doc_text) <= 36 else doc_text[:33] + "..."
        ax.text(55.5, y_pos, f"{sim:.2f}", color=c, fontsize=10.5, fontweight="bold", family="monospace")
        ax.text(63, y_pos, short, color="#f8fafc" if is_top else "#94a3b8", fontsize=9.5)
        y_pos -= 12

    ax.text(50, 4.5, "Embeddings turn meaning into coordinates  ->  Vector DBs find the closest neighbors!",
            color="#fbbf24", fontsize=10.5, fontweight="bold", ha="center")

    out_path = "results/vector_db_made_easy.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="#0b1120")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
