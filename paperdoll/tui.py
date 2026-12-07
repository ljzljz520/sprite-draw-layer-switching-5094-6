"""Curses fallback editor for terminals without a browser/display.

Launch:  python3 -m paperdoll.tui
Keys: ←/→ frame, d drag selected wrist across torso, t toggle segment
order, b brim coverage, s scrub count, q quit.
"""
from __future__ import annotations

import curses

from .editor import EditorError
from .timeline import build_handoff_scene


def _safe_add(win, y: int, x: int, text: str) -> None:
    h, w = win.getmaxyx()
    if 0 <= y < h and x < w:
        win.addnstr(y, x, text, max(0, w - x - 1))


def run(stdscr) -> None:
    curses.curs_set(0)
    stdscr.keypad(True)
    from .editor import PaperDollEditor
    ed = PaperDollEditor(build_handoff_scene())
    frame = 0
    selected = "left_arm"
    while True:
        stdscr.clear()
        result = ed.resolve()
        h, w = stdscr.getmaxyx()
        _safe_add(stdscr, 0, 0,
                  "纸偶动画编辑器 (curses)  q 退出 | ←→ 换帧 | d 拖腕跨躯干 | "
                  "x 换选中臂 | b 帽沿 | s 计数")
        frames = ed.timeline.frames
        frame = max(frames[0], min(frame, frames[-1]))
        pose = ed.timeline.poses[frame]
        res = result.resolutions[frame]
        _safe_add(stdscr, 2, 0,
                  f"帧 {frame}  选中臂={selected}  备注={pose.note}")
        if res.crossing:
            c = res.crossing
            _safe_add(stdscr, 3, 0,
                      f"前臂交叉点=({c.point[0]:.1f},{c.point[1]:.1f}) "
                      f"t={c.t:.2f} u={c.u:.2f}")
        else:
            _safe_add(stdscr, 3, 0, "前臂未交叉")
        _safe_add(stdscr, 5, 0, "遮挡层次表（后→前）:")
        for i, e in enumerate(res.entries):
            _safe_add(stdscr, 6 + i, 2,
                      f"{e.rank}. {e.part_id:<12} 深度={e.depth:7.2f} "
                      f"来源={e.source:<10} {e.detail[:w-46]}")
        y0 = 6 + len(res.entries) + 1
        _safe_add(stdscr, y0, 0,
                  f"换层事件: {len(result.swaps)} 个")
        for i, s in enumerate(result.swaps[:6]):
            _safe_add(stdscr, y0 + 1 + i, 2,
                      f"帧{s.frame}: {s.before_front} -> {s.after_front}")
        _safe_add(stdscr, h - 2, 0,
                  "来源: geometry=交叉点深度采样 constraint=动作段无环约束 "
                  "static=固定背景深度")
        key = stdscr.getch()
        if key in (ord("q"), ord("Q")):
            break
        if key == curses.KEY_RIGHT:
            frame = min(frames[-1], frame + 1)
        elif key == curses.KEY_LEFT:
            frame = max(frames[0], frame - 1)
        elif key in (ord("x"), ord("X")):
            selected = ("right_arm" if selected == "left_arm"
                        else "left_arm")
        elif key in (ord("d"), ord("D")):
            wrist = pose.chain(selected)[-1]
            target = (wrist[0] + (30 if selected == "left_arm" else -30),
                      wrist[1] - 10)
            try:
                ed.drag_arm_across_torso(frame, selected, target)
            except EditorError as exc:
                _safe_add(stdscr, h - 1, 0, f"拒绝: {exc}")
                stdscr.getch()
        elif key in (ord("b"), ord("B")):
            cov = ed.engine.brim_coverage(pose)
            _safe_add(stdscr, h - 1, 0,
                      f"盖住帽沿的手: {cov['covering_hand']} "
                      f"计数={cov['coverage_counts']}")
            stdscr.getch()
        elif key in (ord("s"), ord("S")):
            count = ed.scrub_count()
            _safe_add(stdscr, h - 1, 0, f"来回播放实际换层次数: {count}")
            stdscr.getch()


def main() -> None:
    curses.wrapper(run)


if __name__ == "__main__":
    main()
