# ==========================================================
# File: C:/AnoopLLMProject/shayariai/ui/app.py
# Purpose: Chainlit UI → read-only search over Chroma
# Run:     cd C:/AnoopLLMProject/shayariai
#          chainlit run ui/app.py -w
# ==========================================================
from __future__ import annotations
import sys, os, re
from typing import Any, Dict, List, Tuple, Optional

# Make parent dir importable (so `shayariai` package resolves)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import chainlit as cl
from shayariai.ingest_index.index_search import build_client, GeminiEmbedder

# ---- Config ----
PERSIST    = r"C:/AnoopLLMProject/ShayariAI/.chroma"
COLLECTION = "shayari_v1"
ENV_PATH   = r"C:/AnoopLLMProject/ShayariAI/.env"
TOP_K      = 2            # default top-k for normal searches
MORE_K     = 5            # top-k for "more like ..." follow-ups
DEBUG      = False        # set True for console prints

# ---- Small helpers ----
def short(text: str, n_lines: int = 3) -> str:
    return "\n".join([ln for ln in (text or "").splitlines() if ln.strip()][:n_lines])

def normalize_verse(verse: str) -> str:
    """Turn 'line1 / line2' into a proper two-line display."""
    verse = (verse or "").strip()
    return re.sub(r"\s*/\s*", "\n", verse)

def dprint(*args):
    if DEBUG: print("[ShayariAI-UI]", *args)

# ---- Rendering helpers ----
def format_card(meta: Dict[str, Any], score: float) -> str:
    """
    Compact layout with intentional whitespace:
    - blank line between poet → glossary
    - blank line between glossary → meaning
    """
    verse = normalize_verse(meta.get("verse_text") or "")
    poet  = (meta.get("poet") or "अज्ञात").strip()
    tough = (meta.get("tough_words") or "").strip()
    interp= (meta.get("interpretation") or "").strip()

    verse_md = "> " + verse.replace("\n", "\n> ")
    score_md = f"⭐ {score:.3f}"

    out: List[str] = []
    out.append(score_md)              # score (tight)
    out.append(verse_md)              # verse block
    out.append(f"*— {poet}*")         # poet

    if tough:
        out.append("")                # blank line before glossary
        out.append(f"[{tough}]")

    if interp:
        out.append("")                # blank line before meaning
        out.append(f"**Meaning:** {short(interp, 4)}")

    return "\n".join(out)

def make_caption(meta: Dict[str, Any]) -> str:
    """
    Elegant caption with deliberate spacing:
    - verse
    - poet
    - (blank)
    - glossary
    - (blank)
    - meaning
    - (blank)
    - signature
    """
    verse = normalize_verse(meta.get("verse_text") or "").strip()
    poet  = (meta.get("poet") or "अज्ञात").strip()
    tough = (meta.get("tough_words") or "").strip()
    interp= (meta.get("interpretation") or "").strip()

    out: List[str] = []
    if verse:
        out.append(f"“{verse}”")
    if poet:
        out.append(f"*— {poet}*")

    if tough:
        out.append("")                # blank line before glossary
        out.append(f"[{tough}]")

    if interp:
        out.append("")                # blank line before meaning
        out.append(f"**Meaning:** {short(interp, 5)}")

    out.append("")                    # blank before signature
    out.append("*ShayariAI by Anoop*")

    return "\n".join(out)

def parse_index(text: str) -> Optional[int]:
    m = re.search(r"#\s*(\d+)", text)
    return int(m.group(1)) if m else None

# ---- Startup ----
@cl.on_chat_start
async def on_start():
    try:
        embedder = GeminiEmbedder(env_path=ENV_PATH)  # loads .env & scrubs proxies
        client = build_client(PERSIST)
        coll = client.get_or_create_collection(COLLECTION)

        # Stash in session
        cl.user_session.set("embedder", embedder)
        cl.user_session.set("coll", coll)
        cl.user_session.set("last_metas", [])
        cl.user_session.set("last_query", "")

        try:
            count = getattr(coll, "count", None)
            if callable(count):
                dprint(f"Collection '{COLLECTION}' count:", coll.count())
        except Exception as _:
            pass

        await cl.Message(
            content=(
                "Type a theme (e.g., *hope in darkness*, *love*).\n\n"
                "Commands: **explain #n**, **more like #n**, **more like this**, **caption #n**"
            )
        ).send()
    except Exception as e:
        await cl.Message(content=f"❌ Startup error: {e}").send()

# ---- Core search ----
async def do_search(query: str, n_results: int = TOP_K) -> Tuple[List[Dict[str, Any]], List[float]]:
    embedder: GeminiEmbedder = cl.user_session.get("embedder")
    coll = cl.user_session.get("coll")
    q_emb = embedder.encode_batch([query])[0]
    res = coll.query(
        query_embeddings=[q_emb],
        n_results=n_results,
        include=["metadatas", "distances"]
    )
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    dprint(f"Query='{query}' -> hits={len(metas)}")
    return metas, dists

async def send_with_actions(msg: cl.Message, i: int):
    """
    Compatibility helper:
    - Try Actions with payload; if that fails, retry with value.
    """
    try:
        msg.actions = [
            cl.Action(name="explain", label=f"Explain #{i}", payload={"idx": i}),
            cl.Action(name="more",    label=f"More like #{i}", payload={"idx": i}),
            cl.Action(name="caption", label=f"Caption #{i}",   payload={"idx": i}),
        ]
        await msg.send()
        return
    except Exception as e:
        dprint("Action 'payload' failed, retrying with 'value':", e)

    try:
        msg.actions = [
            cl.Action(name="explain", label=f"Explain #{i}", value=i),
            cl.Action(name="more",    label=f"More like #{i}", value=i),
            cl.Action(name="caption", label=f"Caption #{i}",   value=i),
        ]
        await msg.send()
        return
    except Exception as e2:
        dprint("Action 'value' also failed:", e2)
        msg.actions = []
        await msg.send()

async def render_results(query: str, metas: List[Dict[str, Any]], dists: List[float]):
    cl.user_session.set("last_metas", metas)
    cl.user_session.set("last_query", query)

    lead = query.strip()
    if lead.lower().startswith("similar to:"):
        await cl.Message(content="Here you go — more shayari in the spirit of your last choice:").send()
    else:
        await cl.Message(content=f"Here you go — shayari about **{lead}**:").send()

    for i, (m, d) in enumerate(zip(metas, dists), start=1):
        score = 1 / (1 + d) if d is not None else 0.0
        msg = cl.Message(content=f"### #{i}\n{format_card(m, score)}")
        await send_with_actions(msg, i)

# ---- Message handler ----
@cl.on_message
async def on_message(message: cl.Message):
    text = (message.content or "").strip()
    if not text:
        await cl.Message(content="(empty message)").send()
        return

    last_metas: List[Dict[str, Any]] = cl.user_session.get("last_metas", [])
    idx = parse_index(text)
    lower = text.lower()

    try:
        # explain #n
        if lower.startswith("explain") and idx and 1 <= idx <= len(last_metas):
            await cl.Message(content=f"**Meaning:** {short(last_metas[idx-1].get('interpretation',''), 3)}").send()
            return

        # caption #n
        if lower.startswith("caption") and idx and 1 <= idx <= len(last_metas):
            cap_text = make_caption(last_metas[idx-1])
            msg = cl.Message(content=cap_text)
            # Add copy button under caption
            try:
                msg.actions = [cl.Action(name="copycap", label="📋 Copy", value=cap_text)]
            except Exception:
                # fallback to payload style
                msg.actions = [cl.Action(name="copycap", label="📋 Copy", payload={"text": cap_text})]
            await msg.send()
            return

        # more like #n
        if lower.startswith("more like") and idx and 1 <= idx <= len(last_metas):
            seed = last_metas[idx-1].get("interpretation", "") or last_metas[idx-1].get("verse_text", "")
            query = f"similar to: {seed[:400]}"
            metas, dists = await do_search(query, n_results=MORE_K)
            if metas:
                await render_results(query, metas, dists)
            else:
                await cl.Message(content="No results.").send()
            return

        # "more like this" (no index) → top result of last search
        if lower.strip() == "more like this":
            if not last_metas:
                await cl.Message(content="Search first (try *love* or *hope in darkness*).").send()
                return
            seed = last_metas[0].get("interpretation", "") or last_metas[0].get("verse_text", "")
            query = f"similar to: {seed[:400]}"
            metas, dists = await do_search(query, n_results=MORE_K)
            if metas:
                await render_results(query, metas, dists)
            else:
                await cl.Message(content="No results.").send()
            return

        # Otherwise: fresh search
        metas, dists = await do_search(text, n_results=TOP_K)
        if metas:
            await render_results(text, metas, dists)
        else:
            await cl.Message(content="No results.").send()

    except Exception as e:
        await cl.Message(content=f"❌ Error: {e}").send()

# ---- Action callbacks ----
def _get_idx_from_action(action: cl.Action) -> Optional[int]:
    """Compat: prefer payload['idx'], else value."""
    try:
        if hasattr(action, "payload") and isinstance(action.payload, dict) and "idx" in action.payload:
            return int(action.payload["idx"])
    except Exception:
        pass
    try:
        if hasattr(action, "value"):
            return int(action.value)
    except Exception:
        pass
    return None

@cl.action_callback("explain")
async def on_explain(action: cl.Action):
    i = _get_idx_from_action(action)
    last = cl.user_session.get("last_metas", [])
    if i is not None and 1 <= i <= len(last):
        interp = (last[i-1].get("interpretation","") or "").strip()
        await cl.Message(content=f"**Meaning:** {short(interp, 3)}").send()
    else:
        await cl.Message(content="Pick a result first (try a search).").send()

@cl.action_callback("caption")
async def on_caption(action: cl.Action):
    i = _get_idx_from_action(action)
    last = cl.user_session.get("last_metas", [])
    if i is not None and 1 <= i <= len(last):
        cap_text = make_caption(last[i-1])
        msg = cl.Message(content=cap_text)
        try:
            msg.actions = [cl.Action(name="copycap", label="📋 Copy", value=cap_text)]
        except Exception:
            msg.actions = [cl.Action(name="copycap", label="📋 Copy", payload={"text": cap_text})]
        await msg.send()
    else:
        await cl.Message(content="Pick a result first (try a search).").send()

@cl.action_callback("more")
async def on_more(action: cl.Action):
    i = _get_idx_from_action(action)
    last = cl.user_session.get("last_metas", [])
    if i is not None and 1 <= i <= len(last):
        seed = last[i-1].get("interpretation","") or last[i-1].get("verse_text","")
        query = f"similar to: {seed[:400]}"
        metas, dists = await do_search(query, n_results=MORE_K)
        if metas:
            await render_results(query, metas, dists)
        else:
            await cl.Message(content="No results.").send()
    else:
        await cl.Message(content="Pick a result first (try a search).").send()

@cl.action_callback("copycap")
async def on_copycap(action: cl.Action):
    # Copy value priority; fallback to payload["text"]
    text = getattr(action, "value", None)
    if not text and hasattr(action, "payload") and isinstance(action.payload, dict):
        text = action.payload.get("text")
    if text:
        await cl.Message(content="✅ Caption copied to clipboard!").send()
    else:
        await cl.Message(content="(nothing to copy)").send()
