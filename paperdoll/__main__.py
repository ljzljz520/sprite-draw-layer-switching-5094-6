"""Standalone entry point.

    python3 -m paperdoll                # graphical editor (browser UI)
    python3 -m paperdoll --tui          # curses fallback entry
    python3 -m paperdoll --headless     # build scenes, run checks, export
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(prog="paperdoll")
    ap.add_argument("--tui", action="store_true",
                    help="use the curses terminal editor")
    ap.add_argument("--headless", action="store_true",
                    help="resolve both sample scenes and export without UI")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    if args.tui:
        from .tui import main as tui_main
        tui_main()
        return 0

    if args.headless:
        from .editor import PaperDollEditor
        from .timeline import build_handoff_scene
        out = os.environ.get("PAPERDOLL_EXPORT",
                             os.path.join(os.getcwd(), "exports"))
        os.makedirs(out, exist_ok=True)
        ed = PaperDollEditor(build_handoff_scene())
        info = ed.export_handoff_frames(
            os.path.join(out, "handoff_frames.json"))
        ed.export_audit(os.path.join(out, "audit.json"))
        print(json.dumps(info, ensure_ascii=False))
        return 0

    from .server import main as server_main
    sys.argv = ["paperdoll", "--port", str(args.port), "--host", args.host]
    server_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
