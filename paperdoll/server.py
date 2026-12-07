"""Stdlib HTTP server exposing the headless editor to the canvas front-end.

Run with:  python3 -m paperdoll.server [--port 8000]
The browser at http://localhost:8000 is the standalone graphical entry.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .editor import EditorError, PaperDollEditor
from .binding import (
    RecheckExhausted,
    triage_page_show_through,
)
from .occlusion import CycleError
from .render import ORDERABLE
from .timeline import (
    POLICY_POSE,
    POLICY_TIME,
    build_double_cross_scene,
    build_handoff_scene,
    reverse_playback,
    verify_round_trip,
)

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")

SCENES = {
    "handoff": build_handoff_scene,
    "cross": build_double_cross_scene,
}


class Session:
    def __init__(self, scene_name: str) -> None:
        self.scene_name = scene_name
        self.editor = PaperDollEditor(SCENES[scene_name]())


SESSIONS = {"default": Session("handoff")}


def _scene_payload(session: Session) -> dict:
    ed = session.editor
    result = ed.resolve()
    audit_poses = result.audit["poses"]
    return {
        "scene": session.scene_name,
        "frames": [
            {
                "frame": f,
                "pose": audit_poses[f],
                "order": result.resolutions[f].order,
                "layer_table": [
                    {"rank": e.rank, "part": e.part_id,
                     "geometric_depth": round(e.depth, 3),
                     "source": e.source, "detail": e.detail}
                    for e in result.resolutions[f].entries],
                "crossing": (
                    None if result.resolutions[f].crossing is None else
                    {"point": result.resolutions[f].crossing.point,
                     "t": result.resolutions[f].crossing.t,
                     "u": result.resolutions[f].crossing.u}),
                "ghosts": ed.ghosts_for_frame(f),
                "svg": ed._svg_frame(ed.timeline.poses[f],
                                     result.resolutions[f]),
            }
            for f in ed.timeline.frames
        ],
        "binding": {
            "direction": ed.binding().direction,
            "policy": ed.binding().policy,
            "rechecks_remaining": ed.rechecks_remaining(),
            "solid_marks": ed.binding().solid_mark_ids(),
            "handprints_remain_ghosts":
                ed.binding().handprints_remain_ghosts(),
            "folded_mockup": ed.folded_mockup_check(),
        },
        "swaps": [dataclasses.asdict(s) for s in result.swaps],
        "cells": [
            {**c, "events": [dataclasses.asdict(e) for e in c["events"]]}
            for c in result.cells],
        "segments": [s.__dict__ for s in ed.segments],
        "source_note": (
            "Layer table sources: geometry = depth sample at the forearm "
            "crossing; constraint = per-segment acyclic occlusion rule; "
            "static = fixed background depth. Audit/export keeps the "
            "original pose values used by this edit."),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "PaperDoll/1.0"

    def log_message(self, fmt, *args):  # quieter logs
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            with open(os.path.join(WEB_DIR, "index.html"), "rb") as fh:
                self._send(200, fh.read(), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/state":
            scene = qs.get("scene", ["handoff"])[0]
            if scene not in SCENES:
                self._json({"error": "unknown scene"}, 404)
                return
            SESSIONS["default"] = Session(scene)
            self._json(_scene_payload(SESSIONS["default"]))
            return
        if parsed.path == "/api/brim":
            session = SESSIONS["default"]
            frame = int(qs.get("frame", [2])[0])
            pose = session.editor.timeline.poses[frame]
            self._json(session.editor.engine.brim_coverage(pose))
            return
        if parsed.path == "/api/freeze":
            session = SESSIONS["default"]
            frame = int(qs.get("frame", [1])[0])
            pose = session.editor.timeline.poses[frame]
            sols = session.editor.engine.freeze_frame_solutions(pose)
            self._json({"solutions": sols})
            return
        if parsed.path == "/api/scrub":
            session = SESSIONS["default"]
            count = session.editor.scrub_count()
            flash = session.editor.no_flashback()
            self._json({"swap_count": count, "no_flashback": flash})
            return
        if parsed.path == "/api/ghosts":
            session = SESSIONS["default"]
            frame = int(qs.get("frame", [0])[0])
            self._json({"frame": frame,
                        "ghosts": session.editor.ghosts_for_frame(frame)})
            return
        if parsed.path == "/api/triage":
            session = SESSIONS["default"]
            ed = session.editor
            fold = ed.folded_mockup_check()
            jacket_ok = bool(ed.binding().marks) and fold["ok"]
            self._json(triage_page_show_through(
                jacket_implemented=bool(ed.binding().marks),
                jacket_fold_check_ok=fold["ok"],
                current_deadline=qs.get("deadline", ["normal"])[0]))
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "bad json"}, 400)
            return
        session = SESSIONS["default"]
        ed = session.editor
        try:
            if parsed.path == "/api/drag":
                rec = ed.drag_arm_across_torso(
                    int(data["frame"]), data["arm"],
                    (float(data["x"]), float(data["y"])))
                self._json({"ok": True, "record": rec,
                            "state": _scene_payload(session)})
            elif parsed.path == "/api/segment-order":
                ed.set_segment_order(data["segment"],
                                     data["front"], data["back"])
                self._json({"ok": True, "state": _scene_payload(session)})
            elif parsed.path == "/api/double-swap":
                from .timeline import Cell
                all_swaps = ed.resolve().swaps
                frame = int(data["frame"])
                # project every swap from the requested cell onward that
                # belongs to the same crossing run into one projection cell
                cell = Cell(0, frame)
                same_run = [
                    s for s in all_swaps
                    if abs(s.frame - frame) <= 1]
                cell.events = same_run or [
                    s for s in all_swaps if s.frame == frame]
                policy = data.get("policy", POLICY_TIME)
                ordered = ed.engine.double_swap_in_cell(cell.events, policy)
                reversed_events = reverse_playback(ordered)
                self._json({
                    "policy": policy,
                    "cell_frame": frame,
                    "events_in_cell": len(cell.events),
                    "order": [dataclasses.asdict(e) for e in ordered],
                    "reversed": [dataclasses.asdict(e)
                                 for e in reversed_events],
                    "round_trip_ok": verify_round_trip(ordered),
                })
            elif parsed.path == "/api/validate":
                ed.validate_acyclic(int(data["frame"]))
                self._json({"ok": True, "acyclic": True})
            elif parsed.path == "/api/export":
                import tempfile
                out_dir = os.environ.get("PAPERDOLL_EXPORT",
                                         os.path.join(os.getcwd(), "exports"))
                os.makedirs(out_dir, exist_ok=True)
                handoff = os.path.join(out_dir, "handoff_frames.json")
                audit = os.path.join(out_dir, "audit.json")
                info = ed.export_handoff_frames(handoff)
                ed.export_audit(audit)
                self._json({"ok": True, "handoff": info,
                            "audit_path": audit})
            elif parsed.path == "/api/trace":
                self._json(ed.trace_at(int(data["frame"]), data["part"]))
            elif parsed.path == "/api/binding-direction":
                rec = ed.set_binding_direction(data["direction"])
                self._json({"ok": True, "record": rec,
                            "state": _scene_payload(session)})
            elif parsed.path == "/api/show-through-policy":
                rec = ed.set_show_through_policy(data["policy"])
                self._json({"ok": True, "record": rec,
                            "state": _scene_payload(session)})
            elif parsed.path == "/api/bake-cover":
                rec = ed.bake_cover_ghosts()
                self._json({"ok": True, "record": rec,
                            "state": _scene_payload(session)})
            elif parsed.path == "/api/folded-mockup":
                self._json({"ok": True, "check": ed.folded_mockup_check()})
            elif parsed.path == "/api/recheck":
                self._json({"ok": True, "check":
                            ed.recheck_page_show_through()})
            elif parsed.path == "/api/match-pose":
                self._json(ed.match_pose_to_frame(
                    int(data["reference_frame"]), int(data["current_frame"]),
                    float(data.get("tolerance", 2.0))))
            elif parsed.path == "/api/revealed-gesture":
                self._json(ed.revealed_gesture(data.get("policy")))
            else:
                self._json({"error": "not found"}, 404)
        except RecheckExhausted as exc:
            self._json({"ok": False, "error": str(exc)}, 403)
        except (EditorError, CycleError, KeyError, ValueError) as exc:
            self._json({"ok": False, "error": str(exc)}, 409)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper-doll animation editor")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Paper-doll editor running at http://{args.host}:{args.port}")
    print("Open the crossed-arms doll, then drag an arm across the torso.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
