#!/usr/bin/env python3
"""Standalone graphical entry for the paper-doll layer-swap editor.

Running this opens the editor on the crossed-arms doll.  It serves the
HTML5 canvas UI on a local port and, when a browser is unavailable, the
same project can be driven through the curses entry (--tui) or headlessly.

Usage:
    python3 run_editor.py                # browser graphical editor
    python3 run_editor.py --tui          # terminal editor
    python3 run_editor.py --headless     # resolve + export, no UI
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paperdoll.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
