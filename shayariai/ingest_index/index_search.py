# ==========================================================
# File: C:/AnoopLLMProject/ShayariAI/shayariai/ingest_index/index_search.py
#
# Purpose:
#   One script, two modes (index | search) using Gemini embeddings.
#   - Index: read Excel → embed `interpretation` → store in Chroma (incremental by default)
#   - Search: embed query → retrieve top-k → print neat cards
#
# Defaults:
#   mode=index, persist=C:/AnoopLLMProject/ShayariAI/.chroma,
#   collection=shayari_v1, excel=C:/AnoopLLMProject/ShayariAI/Data/Shayari.xlsx
#
# Requirements:
#   pip install google-generativeai chromadb pandas tqdm openpyxl python-dotenv
#   .env at C:/AnoopLLMProject/ShayariAI/.env with GEMINI_API_KEY=...
# ==========================================================

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
import google.generativeai as genai
import chromadb

from shayariai.utils.cost import CostTracker


# ---------- Helpers ----------
def load_dataset(path: str | Path, id_col: str, verse_col: str, interp_col: str, tough_col: str | None) -> pd.DataFrame:
    """Read Excel, assert required columns, coerce types, return DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Excel not found: {path}")
    df = pd.read_excel(path)
    for col in (id_col, verse_col, interp_col):
        if col not in df.columns:
            raise KeyError(f"Missing column '{col}' in Excel. Have: {list(df.columns)}")
    if tough_col and tough_col not in df.columns:
        df[tough_col] = ""
    df[id_col] = df[id_col].astype(str)
    df[verse_col] = df[verse_col].astype(str)
    df[interp_col] = df[interp_col].astype("string")
    if tough_col:
        df[tough_col] = df[tough_col].astype("string")
    return df


def _safe_cell(row, col: str | None) -> str:
    """Safely read a row cell → trimmed string; returns '' for pd.NA/None/missing."""
    if not col:
        return ""
    val = row[col]
    return "" if pd.isna(val) else str(val).strip()


def scrub_proxies():
    """Unset proxy env vars so Gemini calls go direct (fixes corp proxy issues)."""
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        os.environ.pop(k, None)


class GeminiEmbedder:
    """Gemini text embeddings (text-embedding-004) with robust per-item retry."""

    def __init__(self, env_path: str | None = None, model_name: str = "models/text-embedding-004"):
        """Load .env, configure API, set model (after scrubbing proxies)."""
        scrub_proxies()
        load_dotenv(env_path or "C:/AnoopLLMProject/ShayariAI/.env")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Ensure .env is set.")
        genai.configure(api_key=api_key)
        self.model_name = model_name

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """Return embeddings for texts; per-item with small retries (SDKs vary)."""
        out: List[List[float]] = []
        for t in texts:
            last_err = None
            for attempt in range(4):
                try:
                    r = genai.embed_content(model=self.model_name, content=t)
                    emb = r["embedding"]["values"] if isinstance(r.get("embedding"), dict) else r["embedding"]
                    out.append(list(emb))
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(1.5 * (attempt + 1))
            else:
                raise last_err
        return out


def build_client(persist_dir: str | Path):
    """Create/open a Chroma persistent client at the given directory."""
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


# ---------- Index mode (incremental by default) ----------
def index_mode(
    excel: str | Path,
    id_col: str,
    verse_col: str,
    interp_col: str,
    tough_col: str | None,
    persist: str | Path,
    collection: str,
    env_path: str | None,
    batch_size: int,
    force_all: bool,
    usd_per_mtok: float,
    usd_inr: float,
) -> None:
    """Incrementally embed interpretations and upsert into Chroma; print run cost."""
    df = load_dataset(excel, id_col, verse_col, interp_col, tough_col)

    # Determine extra columns to carry into metadata (everything except core fields)
    core_cols = {id_col, verse_col, interp_col}
    if tough_col:
        core_cols.add(tough_col)
    extra_cols = [c for c in df.columns if c not in core_cols]

    client = build_client(persist)
    coll = client.get_or_create_collection(collection)

    # Existing IDs for incremental
    try:
        existing = coll.get(include=["ids"]).get("ids", [])
        existing_ids = set(existing if isinstance(existing, list) else [])
    except Exception:
        existing_ids = set()

    # Candidates: non-empty interpretation
    mask = df[interp_col].notna() & df[interp_col].astype(str).str.strip().ne("")
    cols_for_work = [id_col, verse_col, interp_col] + ([tough_col] if tough_col else []) + extra_cols
    work = df.loc[mask, cols_for_work].copy()

    if not force_all:
        work = work[~work[id_col].astype(str).isin(existing_ids)]
        mode = "INCREMENTAL"
    else:
        mode = "FULL RE-EMBED"

    total = len(work)
    if total == 0:
        print(f"Nothing to index. Mode={mode}. Already in DB: {len(existing_ids)}")
        return

    print(f"Indexing {total} rows → collection='{collection}', persist='{persist}' | Mode={mode} (Gemini)")

    embedder = GeminiEmbedder(env_path)
    tracker = CostTracker(usd_in=usd_per_mtok, usd_out=0.0, usd_inr=usd_inr)

    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict[str, Any]] = []

    def flush():
        """Embed current batch and upsert into Chroma."""
        if not ids:
            return
        embs = embedder.encode_batch(docs)
        coll.upsert(ids=ids, embeddings=embs, metadatas=metas, documents=docs)
        ids.clear(); docs.clear(); metas.clear()

    for _, row in tqdm(work.iterrows(), total=total, desc="Embed+Upsert", unit="row"):
        rid = str(row[id_col])
        verse = _safe_cell(row, verse_col)          # already normalized earlier in your pipeline
        interp = _safe_cell(row, interp_col)
        tough = _safe_cell(row, tough_col)
        if not interp:
            continue

        # ---- build metadata (core + all extra excel columns) ----
        meta: Dict[str, Any] = {
            "id": rid,
            # poet fix: Pandas-safe (no row.get)
            "poet": "" if "poet" not in row.index or pd.isna(row["poet"]) else str(row["poet"]).strip(),
            "verse_text": verse,
            "tough_words": tough,
            "interpretation": interp,
        }
        # add every other Excel column as metadata too
        for c in extra_cols:
            if c in ("poet",):   # already handled cleanly above
                continue
            meta[c] = _safe_cell(row, c)

        tracker.add_io(interp, "")  # embeddings charge on input only
        ids.append(rid)
        docs.append(interp)
        metas.append(meta)

        if len(ids) >= batch_size:
            flush()

    flush()
    print("✅ Index build complete.")
    print("💰 Cost summary:")
    print(tracker.summary())


# ---------- Search mode ----------
def search_mode(
    query: str,
    persist: str | Path,
    collection: str,
    env_path: str | None,
    top_k: int,
) -> None:
    """Embed the query, search Chroma, and print formatted results."""
    if not query.strip():
        print("Empty query.")
        return

    embedder = GeminiEmbedder(env_path)
    client = build_client(persist)
    coll = client.get_or_create_collection(collection)

    q_emb = embedder.encode_batch([query])[0]
    res = coll.query(query_embeddings=[q_emb], n_results=top_k, include=["metadatas", "documents", "distances"])

    metas = res.get("metadatas", [[]])[0]
    docs = res.get("documents", [[]])[0]
    dists = res.get("distances", [[]])[0]

    if not metas:
        print("No results.")
        return

    print("\n=== Results ===")
    for i, (m, doc, dist) in enumerate(zip(metas, docs, dists), start=1):
        verse = str(m.get("verse_text", "")).strip()
        poet = m.get("poet", "")
        tough = m.get("tough_words", "")
        interp = (m.get("interpretation", doc) or "").strip()
        print(f"#{i}  (score ~ {1/(1+dist):.3f})")
        if verse:
            print(verse)
        if poet:
            print(f"*Shayar: {poet}*")
        if tough:
            print(f"[{tough}]")
        if interp:
            lines = [ln for ln in interp.splitlines() if ln.strip()]
            print("\n".join(lines[:5]))
        print("-" * 48)


# ---------- CLI ----------
def main():
    """Parse args and run index or search."""
    ap = argparse.ArgumentParser(description="ShayariAI index & search with Gemini embeddings (incremental by default)")
    ap.add_argument("--mode", choices=["index", "search"], default="index")
    ap.add_argument("--excel", default="C:/AnoopLLMProject/ShayariAI/Data/Shayari.xlsx", help="Path to Excel (required for index)")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--verse-col", default="verse_text")
    ap.add_argument("--interp-col", default="interpretation")
    ap.add_argument("--tough-col", default="tough_words")
    ap.add_argument("--persist", default="C:/AnoopLLMProject/ShayariAI/.chroma", help="Chroma persist dir")
    ap.add_argument("--collection", default="shayari_v1")
    ap.add_argument("--env", dest="env_path", default=None, help="Path to .env")
    ap.add_argument("--query", default="", help="Search text (for --mode search)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--force-all", action="store_true", help="Re-embed all rows even if already present")
    ap.add_argument("--usd-per-mtok", type=float, default=0.075, help="Embeddings $ per 1M tokens")
    ap.add_argument("--usd-inr", type=float, default=88.0, help="USD→INR rate for cost display")
    args = ap.parse_args()

    if args.mode == "index":
        index_mode(
            excel=args.excel,
            id_col=args.id_col,
            verse_col=args.verse_col,
            interp_col=args.interp_col,
            tough_col=args.tough_col,
            persist=args.persist,
            collection=args.collection,
            env_path=args.env_path,
            batch_size=args.batch_size,
            force_all=args.force_all,
            usd_per_mtok=args.usd_per_mtok,
            usd_inr=args.usd_inr,
        )
    else:
        search_mode(
            query=args.query,
            persist=args.persist,
            collection=args.collection,
            env_path=args.env_path,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
