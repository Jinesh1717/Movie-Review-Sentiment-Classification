"""DL-06 Movie Review Sentiment Classification - Root Application Entrypoint.

Provides a unified interface conforming to the professional standard structure:
- Run interactive Streamlit UI: streamlit run app.py
- Or launch programmatically: python app.py
"""

import sys
import os
from pathlib import Path

# Add project root to sys.path at index 0
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure caching stays on D: drive
os.environ["HF_HOME"] = str(Path("D:/cache/huggingface"))
os.environ["TORCH_HOME"] = str(Path("D:/cache/torch"))


def run_app():
    """Launch the Streamlit web application."""
    import streamlit.web.cli as stcli
    app_path = ROOT_DIR / "app" / "streamlit_app.py"
    sys.argv = ["streamlit", "run", str(app_path)]
    sys.exit(stcli.main())


if __name__ == "__main__":
    # If run with 'streamlit run app.py', load streamlit_app.py
    import streamlit as st
    app_script = ROOT_DIR / "app" / "streamlit_app.py"
    with open(app_script, "r", encoding="utf-8") as f:
        code = compile(f.read(), str(app_script), "exec")
        exec(code, globals())
