# ==========================================================
# File: C:\AnoopLLMProject\ShayariAI\shayariai\ingest_index\interpretation.py
#
# BEFORE:
#   - Working dir: C:\AnoopLLMProject\ShayariAI
#   - Config:      %SHAYARIAI_CONFIG% or C:\AnoopLLMProject\ShayariAI\configs\shayariai.yaml
#   - .env:        C:\AnoopLLMProject\ShayariAI\.env (GEMINI_API_KEY)
#
# INPUT:
#   - Excel path/columns + prompt/model + interpret.limit (from YAML)
#
# PROCESS:
#   - Resolve absolute paths; early lock check
#   - Incremental by default (only blank interpretation); --force-all to recompute
#   - Apply YAML hard cap (interpret.limit)
#   - Call Gemini; cap interpretation ≤ 5 lines
#   - Update Excel only (no SQLite) with robust, atomic-ish save (+ optional autosave)
#   - Print path logs + counts + USD→INR cost (CostTracker)
#
# OUTPUT:
#   - Excel updated in place (or to --out): columns {interpretation, tough_words}
#
# USAGE:
#   python -m shayariai.ingest_index.interpretation                      # incremental
#   python -m shayariai.ingest_index.interpretation --force-all          # recompute all
#   python -m shayariai.ingest_index.interpretation --write-every 10     # autosave every 10
#   python -m shayariai.ingest_index.interpretation --out C:\path\file.xlsx
# ==========================================================

import os, json, argparse, re, tempfile, datetime, sys
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
import google.generativeai as genai
import yaml

from shayariai.utils.cost import CostTracker

# ---------- Paths ----------
REPO_ROOT = Path(r"C:\AnoopLLMProject\ShayariAI")
DEFAULT_ENV = REPO_ROOT / ".env"
DEFAULT_YAML = REPO_ROOT / "configs" / "shayariai.yaml"
CONFIG_PATH = Path(os.getenv("SHAYARIAI_CONFIG", str(DEFAULT_YAML)))

# ---------- JSON guard ----------
JSON_GUARD = """
Return the result STRICTLY as valid JSON with this schema:
{
  "sher_original": "<original sher>",
  "tough_words": [ {"word": "<Hindi/Urdu word>", "meaning": "<2-5 word English meaning>"} ],
  "interpretation": "<2-5 short lines, third-person, compact>"
}
No extra text. JSON only.
""".strip()


# ---------- Helpers ----------
def load_config(yaml_path: Path) -> dict:
    """Load YAML config as dict."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def normalize_verse(text: str) -> str:
    """Replace '/' with newline and trim lines."""
    if not text: return ""
    s = str(text).replace("/", "\n").strip()
    return "\n".join(ln.strip() for ln in s.split("\n") if ln.strip())


def scrub_proxies():
    """Remove proxy env vars (upper/lower)."""
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        os.environ.pop(k, None)


def try_parse_json(text: str) -> dict | None:
    """Parse JSON directly or by substring { ... }."""
    if not text: return None
    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return None


def limit_to_5_lines(s: str) -> str:
    """Cap interpretation to 5 non-empty lines."""
    if not s: return ""
    lines = [ln.rstrip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines[:5])


def parse_sections_freeform(text: str) -> tuple[str, list[dict]]:
    """Extract interpretation + tough words from pretty block."""
    if not text: return "", []
    interp, tough_list = "", []
    m_inter = re.search(r"Third-?Person Interpretation.*?:\s*(.+)", text, flags=re.S | re.I)
    if m_inter:
        chunk = m_inter.group(1).strip()
        chunk = re.split(r"\n\s*\n(?:Sher|Tough Words|Third-?Person|Output|$)", chunk, maxsplit=1, flags=re.I)[0]
        interp = chunk.strip()
    m_tough = re.search(r"Tough Words.*?:\s*(.+)", text, flags=re.S | re.I)
    if m_tough:
        for line in m_tough.group(1).splitlines():
            line = line.strip("-*• \t")
            mm = re.match(r"(?:\*\*)?([^\*:]+?)(?:\*\*)?\s*[:\-–]\s*(.+)", line)
            if mm:
                tough_list.append({"word": mm.group(1).strip(), "meaning": mm.group(2).strip()})
    return interp, tough_list


def call_gemini(model, prompt: str, sher_text: str) -> dict:
    """Call Gemini; prefer JSON; fallback to section parsing."""
    full_prompt = f"{prompt}\n\nSher:\n{sher_text}\n\n{JSON_GUARD}\n"
    resp = model.generate_content(full_prompt)
    txt = (resp.text or "").strip()
    as_json = try_parse_json(txt)
    if isinstance(as_json, dict):
        return {
            "sher_original": as_json.get("sher_original", sher_text),
            "tough_words": as_json.get("tough_words", []) or [],
            "interpretation": as_json.get("interpretation", "") or "",
        }
    interpretation, tough_list = parse_sections_freeform(txt)
    return {
        "sher_original": sher_text,
        "tough_words": tough_list,
        "interpretation": interpretation or txt,
    }


def format_tough_words(tough_list) -> str:
    """Format as 'शब्द — meaning; ...' for Excel."""
    if not isinstance(tough_list, list): return ""
    return "; ".join(f"{w['word']} — {w['meaning']}" for w in tough_list if "word" in w and "meaning" in w)


def check_file_writable_early(path: Path):
    """Raise immediately if Excel file is open/locked."""
    try:
        with open(path, "rb+"):
            os.utime(path, None)
    except Exception as e:
        raise PermissionError(f"❌ File is open or locked: {path}\nSystem said: {e}")


def robust_save_excel(df: pd.DataFrame, target: Path, alt_out: Path | None = None) -> Path:
    """
    Save Excel robustly:
    (1) atomic temp→replace, (2) direct write, else (3) timestamped fallback.
    Returns actual written path.
    """
    target = Path(target)
    out_path = Path(alt_out) if alt_out else target
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Atomic replace
    try:
        tmp = tempfile.NamedTemporaryFile(dir=out_path.parent, delete=False, suffix=".xlsx")
        tmp_path = Path(tmp.name);
        tmp.close()
        with pd.ExcelWriter(tmp_path, engine="openpyxl", mode="w") as w:
            df.to_excel(w, index=False)
        os.replace(tmp_path, out_path)
        print(f"💾 Excel saved (atomic) → {out_path}")
        return out_path
    except Exception as e1:
        print(f"⚠️ Atomic replace failed: {e1}")
        try:
            if 'tmp_path' in locals() and tmp_path.exists(): tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    # 2) Direct write
    try:
        with pd.ExcelWriter(out_path, engine="openpyxl", mode="w") as w:
            df.to_excel(w, index=False)
        print(f"💾 Excel saved (direct) → {out_path}")
        return out_path
    except Exception as e2:
        print(f"⚠️ Direct write failed: {e2}")

    # 3) Timestamped fallback
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fb = out_path.with_name(out_path.stem + f".fallback_{ts}" + out_path.suffix)
    with pd.ExcelWriter(fb, engine="openpyxl", mode="w") as w:
        df.to_excel(w, index=False)
    print(f"💾 Excel saved (fallback) → {fb}")
    return fb


# ---------- Main ----------
def main():
    """Run enrichment: load→interpret→save; Excel only; cost; limit."""
    print("▶️ ShayariAI | Interpretation → Excel (no-DB)")
    print(f"📂 cwd: {os.getcwd()}  |  sys.argv: {sys.argv}")
    print(f"⚙️ Config path: {CONFIG_PATH}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--force-all", action="store_true", help="Recompute all rows (ignore existing interpretations)")
    parser.add_argument("--write-every", type=int, default=0, help="Autosave Excel every N rows (0 = only final save)")
    parser.add_argument("--out", type=str, help="Write to this Excel path instead of overwriting input")
    args = parser.parse_args()

    load_dotenv(dotenv_path=DEFAULT_ENV)
    scrub_proxies()

    cfg = load_config(CONFIG_PATH)

    # Resolve Excel path + log
    raw_xlsx = cfg["data"]["input_excel"]
    excel_path = Path(raw_xlsx)
    if not excel_path.is_absolute():
        excel_path = (REPO_ROOT / excel_path).resolve()
    print(f"📄 Excel (resolved): {excel_path}  | exists={excel_path.exists()}")

    verse_col = cfg["data"]["verse_column"]
    id_col = cfg["data"].get("id_column", None)  # unused but kept for future
    interpret = cfg.get("interpret", {}) or {}
    model_name = interpret.get("model_name", "gemini-1.5-flash")
    prompt = interpret.get("prompt", "")
    yaml_limit = interpret.get("limit", None)

    # Pricing
    pricing = cfg.get("pricing", {}) or {}
    tracker = CostTracker(
        usd_in=float(pricing.get("input_usd_per_mtok", 0.075)),
        usd_out=float(pricing.get("output_usd_per_mtok", 0.30)),
        usd_inr=float(pricing.get("usd_inr", 88.0)),
    )

    # Early lock check
    check_file_writable_early(excel_path)

    # Gemini
    api_key = os.getenv("GEMINI_API_KEY")
    print(f"🔑 GEMINI_API_KEY present: {bool(api_key)}")
    if not api_key:
        raise ValueError(f"GEMINI_API_KEY not found in {DEFAULT_ENV}")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name=model_name)
    print(f"🤖 Model: {model_name}")

    # Read Excel
    print("📖 Reading Excel…")
    df = pd.read_excel(excel_path)
    print(f"📊 Rows: {len(df)} | Columns: {list(df.columns)}")

    # Ensure output columns exist as object dtype
    for col in ("interpretation", "tough_words"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
        else:
            df[col] = df[col].astype("object")

    # Row selection: incremental by default
    verse_ok = df[verse_col].astype(str).str.strip().ne("")
    if args.force_all:
        candidate_mask = verse_ok
        mode = "ALL (forced recompute)"
    else:
        interp_blank = df["interpretation"].isna() | (df["interpretation"].astype(str).str.strip() == "")
        candidate_mask = verse_ok & interp_blank
        mode = "INCREMENTAL (only blanks)"

    target_idx = df[candidate_mask].index.tolist()
    if isinstance(yaml_limit, int) and yaml_limit > 0:
        target_idx = target_idx[:yaml_limit]

    print(f"🎯 Selection → mode={mode}, yaml_limit={yaml_limit}, selected_rows={len(target_idx)}")
    if not target_idx:
        print("🤷 No rows selected. Tip: remove interpretations or use --force-all, or raise interpret.limit in YAML.")
        # still save (no-op write) so you can confirm path/output
        out_path = Path(args.out).resolve() if args.out else excel_path
        robust_save_excel(df, out_path)
        sys.exit(0)

    # Process
    updated_rows, since_save = 0, 0
    for idx in tqdm(target_idx, desc="Interpreting", unit="row"):
        sher = normalize_verse(df.at[idx, verse_col])
        if not sher:
            continue
        try:
            result = call_gemini(model, prompt, sher)
            interp = limit_to_5_lines((result["interpretation"] or "").strip())
            tough_list = result["tough_words"]
            tough_formatted = format_tough_words(tough_list)

            # Write DF (stay as object/str)
            df.at[idx, "interpretation"] = interp
            df.at[idx, "tough_words"] = tough_formatted

            # Cost track
            tough_text = "; ".join(
                f"{t.get('word', '')} {t.get('meaning', '')}" for t in tough_list if isinstance(t, dict))
            tracker.add_io(prompt + sher, interp + tough_text)

            updated_rows += 1
            since_save += 1

            # Optional periodic save
            if args.write_every and since_save >= args.write_every:
                print("💾 Autosaving Excel…")
                out_path = Path(args.out).resolve() if args.out else excel_path
                robust_save_excel(df, out_path)
                since_save = 0

        except Exception as e:
            df.at[idx, "interpretation"] = f"[ERROR] {e}"

    # Final save
    non_empty = df["interpretation"].astype(str).str.strip().ne("").sum()
    print(f"🧩 Non-empty interpretations now: {non_empty}")
    out_path = Path(args.out).resolve() if args.out else excel_path
    written = robust_save_excel(df, out_path)
    print(f"🧭 Open this file: {written}")

    # Cost
    print(tracker.summary())
    print(f"\n🎉 Done. Rows updated this run: {updated_rows}. (Excel-only mode)")


if __name__ == "__main__":
    main()
