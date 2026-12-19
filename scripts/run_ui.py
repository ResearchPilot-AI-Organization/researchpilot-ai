"""Start the ResearchPilot AI web interface.

    python scripts/run_ui.py                 # http://127.0.0.1:8000
    python scripts/run_ui.py --port 8010
"""

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the ResearchPilot AI web interface.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()

    os.chdir(ROOT)                       # configs/ and data/ are relative to the repository root
    import uvicorn

    from researchpilot.ui.server import create_app

    url = f"http://127.0.0.1:{args.port}"
    print(f"ResearchPilot AI: {url}  (press Control+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
