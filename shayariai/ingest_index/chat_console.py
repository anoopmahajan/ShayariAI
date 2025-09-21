# ==========================================================
# File: C:/AnoopLLMProject/ShayariAI/shayariai/ingest_index/chat_console.py
# Purpose: Minimal conversational search (read-only). Uses existing Chroma index.
# Run:     cd C:/AnoopLLMProject/ShayariAI
#          python -m shayariai.ingest_index.chat_console
# ==========================================================

from __future__ import annotations
import re
from typing import Any, Dict, List

from shayariai.ingest_index.index_search import build_client, GeminiEmbedder

PERSIST    = r"C:/AnoopLLMProject/ShayariAI/.chroma"
COLLECTION = "shayari_v1"
ENV_PATH   = r"C:/AnoopLLMProject/ShayariAI/.env"

def short(text: str, n_lines: int = 3) -> str:
    parts = [ln for ln in (text or "").splitlines() if ln.strip()]
    return "\n".join(parts[:n_lines])

def print_card(i: int, meta: Dict[str, Any], score: float):
    verse = (meta.get("verse_text") or "").strip()
    poet  = meta.get("poet", "")
    tough = meta.get("tough_words", "")
    interp= meta.get("interpretation", "")
    print(f"\n#{i}  (score~{score:.3f})")
    if verse: print(verse)
    if poet:  print(f"*Shayar: {poet}*")
    if tough: print(f"[{tough}]")
    if interp: print(short(interp, 3))
    print("-" * 48)

def explain(meta: Dict[str, Any]) -> str:
    interp = meta.get("interpretation", "")
    return f"Meaning: {short(interp, 3)}\nWhy it fits: It matches your theme via the ideas in these lines."

def caption(meta: Dict[str, Any]) -> str:
    """Return a 4-line WhatsApp-style caption: verse + poet, tough words, interpretation, signature."""
    first_line = (meta.get("verse_text") or "").split("\n")[0].strip()
    poet = meta.get("poet", "")
    tough = meta.get("tough_words", "").strip()
    interp = (meta.get("interpretation", "") or "").strip()

    out = []
    if first_line:
        out.append(f"“{first_line}” — {poet}".strip(" —"))
    if tough:
        out.append(f"[{tough}]")
    if interp:
        lines = [ln for ln in interp.splitlines() if ln.strip()]
        out.append(" ".join(lines[:1]))   # only first line of interpretation
    out.append("*ShayariAI by Anoop*")    # signature in italics (Markdown-style)

    return "\n".join(out)



def main():
    # Reuse your embedder (does proxy scrub + loads .env)
    embedder = GeminiEmbedder(env_path=ENV_PATH)
    coll     = build_client(PERSIST).get_or_create_collection(COLLECTION)

    last_metas: List[Dict[str, Any]] = []
    print("ShayariAI chat (read-only). Type a theme to search, or:")
    print("  explain #n | more like #n | caption #n | exit")

    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break
        if not msg: continue
        if msg.lower() in {"exit", "quit", "q"}:
            print("Bye!"); break

        # Parse commands that depend on last results
        mnum = re.search(r"#\s*(\d+)", msg)
        if mnum and last_metas:
            n = int(mnum.group(1))
            if msg.lower().startswith("explain"):
                print(explain(last_metas[n-1]) if 1 <= n <= len(last_metas) else "No such result number.")
                continue
            if msg.lower().startswith("caption"):
                print(caption(last_metas[n-1]) if 1 <= n <= len(last_metas) else "No such result number.")
                continue
            if msg.lower().startswith("more like"):
                if 1 <= n <= len(last_metas):
                    seed = last_metas[n-1].get("interpretation", "") or last_metas[n-1].get("verse_text", "")
                    msg = f"similar to: {seed[:400]}"
                else:
                    print("No such result number."); continue

        # ---- Retrieval (query embedding only; NO corpus writes) ----
        q_emb = embedder.encode_batch([msg])[0]
        res = coll.query(
            query_embeddings=[q_emb],
            n_results=2,
            include=["metadatas", "distances"]
        )

        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        if not metas:
            print("No results."); continue

        print("\n=== Results ===")
        for i, (m, d) in enumerate(zip(metas, dists), start=1):
            score = 1/(1+d) if d is not None else 0.0
            print_card(i, m, score)

        last_metas = metas

if __name__ == "__main__":
    main()
