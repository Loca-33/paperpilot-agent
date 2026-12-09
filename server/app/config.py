"""Infrastructure settings. User model keys never come from environment files."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("PAPERPILOT_DATA_DIR", str(ROOT / "data" / "platform"))).resolve()
DEFAULT_MODEL = "deepseek-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_INDEX_PAGES = 80
SESSION_SECONDS = 8 * 60 * 60
# Browsers cap persistent cookies at about 400 days. Renew on workspace entry.
SAVED_CREDENTIAL_COOKIE_SECONDS = 365 * 24 * 60 * 60
COOKIE_NAME = "paperpilot_session"
ALLOWED_ORIGINS = {
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:8000", "http://127.0.0.1:8000",
}

