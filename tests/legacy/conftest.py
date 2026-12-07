"""Keep the archived Streamlit regression suite independent of the new server."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "legacy" / "streamlit"))
