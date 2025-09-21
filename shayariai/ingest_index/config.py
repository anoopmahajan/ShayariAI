# ======================================================================
# File: shayariai/ingest_index/config.py
# Purpose:
#   Load and validate settings for ShayariAI from YAML + .env.
#   Exposes a single `settings` object that all modules can import.
#
# Usage:
#   from shayariai.ingest_index.config import settings
#   print(settings.embeddings.model_name)
# ======================================================================

from pathlib import Path
import yaml
from pydantic import BaseModel, Field, ValidationError


#-----------------------------------------------------------------------
#gemini api key loading
#-----------------------------------------------------------------------
from pathlib import Path
from dotenv import load_dotenv
import os

# Resolve repo root: .../ShayariAI
REPO_ROOT = Path(__file__).resolve().parents[2]

# Load .env from repo root explicitly (don’t rely on CWD)
ENV_PATH = REPO_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

# Debug (temporary): show whether the file exists and key status
if os.getenv("GEMINI_API_KEY"):
    print("🔑 GEMINI_API_KEY loaded from .env")
else:
    print(f"⚠️ .env not loaded or key missing. Looked for: {ENV_PATH}")



# --------------------------
# Define Pydantic models (blueprints for config sections)
# --------------------------
class DataConfig(BaseModel):
    # Settings for input Excel file
    input_excel: Path                       # Path to the Excel file with shayari data
    id_column: str = Field(default="id")    # Column name for IDs
    poet_column: str = Field(default="poet") # Column name for poet names
    verse_column: str = Field(default="verse_text") # Column name for verses

class EmbeddingsConfig(BaseModel):
    # Settings for the embedding model
    model_name: str                         # HuggingFace model to use
    batch_size: int = Field(gt=0)           # Number of rows to embed at once (>0)
    device: str = Field(pattern="^(cpu|cuda)$") # Must be either "cpu" or "cuda"

class ChromaConfig(BaseModel):
    # Settings for vector database (Chroma)
    persist_dir: Path                       # Folder where Chroma index will be stored

class AppConfig(BaseModel):
    # Combines all the above sections into one config object
    data: DataConfig
    embeddings: EmbeddingsConfig
    chroma: ChromaConfig

# --------------------------
# Load YAML file into AppConfig
# --------------------------
def load_config(yaml_path: str = 'configs/shayariai.yaml') -> AppConfig:
    """
    Reads the YAML file and validates it against the Pydantic models.
    Returns a ready-to-use AppConfig object with all settings.
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)  # Parse YAML into a dictionary
    try:
        return AppConfig(**raw)  # Validate + convert dict into AppConfig
    except ValidationError as e:
        # If YAML has wrong values (e.g., wrong type, missing key), fail fast
        raise RuntimeError(f"❌ Config validation failed:\n{e}")

# --------------------------
# Expose global settings
# --------------------------
settings = load_config()  # Load settings once, reuse everywhere

# Quick banner to show what was loaded (for user confirmation)
print(f"✅ Loaded config: Excel={settings.data.input_excel}, "
      f"Embeddings={settings.embeddings.model_name}, "
      f"Chroma={settings.chroma.persist_dir}")

