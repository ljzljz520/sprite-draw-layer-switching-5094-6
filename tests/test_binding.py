"""Regression cases for book binding and page-side show-through (透印).

The values follow the handoff/double-cross sample geometry: interior leaves
map one-to-one onto timeline frames, ghost ranks live below the solid band,
and the cut-centre double swap reveals the arm that ends in front.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paperdoll.binding import (
    BIND_LEFT,
    BIND_RIGHT,
    FOLD_LINE,
    HANDPRINT,
    INNER_BRUSH,
    COVER_TYPE,
    POLICY_KEEP_INNER_BRUSH,
    POLICY_SUPPRESS_COVER_TYPE,
    RecheckExhausted,
    RecheckGate,
    binding_revealed_gesture,
    match_skeleton_pose,
    mislayering_violations,
    triage_page_show_through,
    verify_folded_mockup,
)
from paperdoll.editor import PaperDollEditor
from paperdoll.model import LEFT_ARM, RIGHT_ARM
from paperdoll.timeline import POLICY_POSE, POLICY_TIME, build_handoff_scene


class BindingStructureTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())
        self.binding = self.ed.binding()

    def test_leaves_cover_jacket_and_every_frame(self):
        roles = [lf.role for lf in self.binding.leaves]
        self.assertEqual(roles[0], "front_cover")
        self.assertEqual(roles[1], "front_inside")
        self.assertEqual(roles[-2], "back_inside")
        self.assertEqual(roles[-1], "back_cover")
        interior = [lf for lf in self.binding.leaves
                    if lf.role == "interior"]
        self.assertEqual(len(interior), len(self.ed.timeline.frames))
        self.assertEqual([lf.frame for lf in interior],
                         self.ed.timeline.frames)

    def test_show_through_source_flips_with_direction(self):
        binding = self.ed.binding()
        leaf = binding.leaves[3]
        self.assertEqual(binding.direction, BIND_LEFT)
        left_source = leaf.show_through_source
        self.assertEqual(left_source, 4)
        self.ed.set_binding_direction(BIND_RIGHT)
        self.assertEqual(binding.leaves[3].show_through_source, 2)
        self.assertNotEqual(binding.leaves[3].show_through_source,
                            left_source)

    def test_double_sided_turn_marks_each_interior_leaf(self):
        # every interior leaf gets a facing handprint and a fold-line ghost
        for frame in self.ed.timeline.frames:
            marks = self.binding.marks_for_frame(frame)
            self.assertTrue(any(m.kind == FOLD_LINE for m in marks))
            handprints = [m for m in marks if m.kind == HANDPRINT]
            self.assertTrue(handprints)
            self.assertEqual(
                {m.part_id for m in handprints},
                {LEFT_ARM, RIGHT_ARM})


class MislayeringTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())

    def test_ghosts_never_reach_solid_band(self):
        violations = mislayering_violations(self.ed.binding(),
                                            first_solid_rank=0)
        self.assertEqual(violations, [])
        for mark in self.ed.binding().marks:
            self.assertLess(mark.rank, 0)

    def test_folded_mockup_check_passes_on_clean_binding(self):
        check = self.ed.folded_mockup_check()
        self.assertTrue(check["ok"])
        self.assertEqual(check["mislayerings"], [])
        self.assertEqual(check["expected_order"], check["actual_order"])

    def test_mislayering_detected_when_ghost_rank_invades_solid_band(self):
        binding = self.ed.binding()
        binding.marks[0].rank = 5.0  # force a ghost above solid rank 0
        violations = mislayering_violations(binding, first_solid_rank=0)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].mark_id, binding.marks[0].mark_id)
        check = self.ed.folded_mockup_check()
        self.assertFalse(check["ok"])


class BakingTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())

    def test_only_registration_marks_bake(self):
        rec = self.ed.bake_cover_ghosts()
        self.assertTrue(rec["baked"])
        self.assertTrue(rec["handprints_remain_ghosts"])
        for mark in self.ed.binding().marks:
            if mark.is_handprint:
                self.assertFalse(mark.baked)
                self.assertFalse(mark.solid)
            elif mark.mark_id in rec["baked"]:
                self.assertTrue(mark.solid)

    def test_reversing_binding_clears_bake_and_keeps_hands_as_ghosts(self):
        self.ed.bake_cover_ghosts()
        self.assertTrue(self.ed.binding().solid_mark_ids())
        rec = self.ed.set_binding_direction(BIND_RIGHT)
        self.assertTrue(rec["handprints_remain_ghosts"])
        self.assertEqual(self.ed.binding().solid_mark_ids(), [])
        self.assertTrue(self.ed.binding().handprints_remain_ghosts())
        # no mark of any kind is still baked after the reversal
        self.assertFalse(any(m.baked for m in self.ed.binding().marks))

    def test_suppress_policy_removes_cover_type_but_keeps_inner_brush(self):
        binding = self.ed.binding()
        self.assertTrue(any(m.kind == COVER_TYPE for m in binding.marks))
        self.assertTrue(any(m.kind == INNER_BRUSH for m in binding.marks))
        self.ed.set_show_through_policy(POLICY_SUPPRESS_COVER_TYPE)
        kinds = {m.kind for m in binding.marks}
        self.assertNotIn(COVER_TYPE, kinds)
        self.assertIn(INNER_BRUSH, kinds)
        self.ed.set_show_through_policy(POLICY_KEEP_INNER_BRUSH)
        self.assertIn(COVER_TYPE, {m.kind for m in binding.marks})


class SkeletonPoseTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())
        self.tl = self.ed.timeline

    def test_identical_pose_matches_within_tolerance(self):
        # frames 2 and 4 share the visible crossed-arm skeleton
        match = match_skeleton_pose(self.tl.poses[2], self.tl.poses[4])
        self.assertTrue(match.matched)
        self.assertEqual(match.max_distance, 0.0)
        skeleton = match.reference_skeleton()
        self.assertEqual(skeleton[LEFT_ARM],
                         self.tl.poses[2].left_chain)

    def test_rest_vs_crossed_pose_fails_and_reports_joint_deltas(self):
        match = match_skeleton_pose(self.tl.poses[1], self.tl.poses[0],
                                    tolerance=2.0)
        self.assertFalse(match.matched)
        self.assertGreater(match.max_distance, 2.0)
        # every joint of both arms is reported for the GUI to restore
        self.assertEqual(len(match.joints), 6)
        wrist = next(j for j in match.joints
                     if j.arm_id == LEFT_ARM and j.joint == "wrist")
        self.assertNotEqual(wrist.delta, (0.0, 0.0))

    def test_editor_match_pose_includes_handprint_marks(self):
        rec = self.ed.match_pose_to_frame(3, 4)
        self.assertTrue(rec["matched"])
        self.assertTrue(rec["handprint_marks"])
        self.assertTrue(all(m["kind"] == HANDPRINT
                            for m in rec["handprint_marks"]))


class RevealedGestureTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())

    def test_revealed_gesture_is_final_front_arm(self):
        rec = self.ed.revealed_gesture(POLICY_TIME)
        events = rec["ordered_events"]
        self.assertEqual(rec["revealed_gesture"],
                         events[-1]["after_front"])
        # the cut-centre swap ends with the left arm in front
        self.assertEqual(rec["revealed_gesture"], LEFT_ARM)

    def test_revealed_gesture_helper_on_event_objects(self):
        from paperdoll.timeline import Cell, resolve_double_swap
        events = resolve_double_swap(
            Cell(0, 3, events=list(self.ed.resolve().swaps)), POLICY_TIME)
        self.assertEqual(binding_revealed_gesture(events),
                         events[-1].after_front)

    def test_gesture_respects_serialisation_policy(self):
        by_time = self.ed.revealed_gesture(POLICY_TIME)
        by_pose = self.ed.revealed_gesture(POLICY_POSE)
        self.assertEqual(by_time["policy"], POLICY_TIME)
        self.assertEqual(by_pose["policy"], POLICY_POSE)
        # both policies reveal a legal arm id
        self.assertIn(by_time["revealed_gesture"], (LEFT_ARM, RIGHT_ARM))
        self.assertIn(by_pose["revealed_gesture"], (LEFT_ARM, RIGHT_ARM))


class RecheckGateTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())

    def test_only_one_supplementary_verification(self):
        self.assertEqual(self.ed.rechecks_remaining(), 1)
        first = self.ed.recheck_page_show_through()
        self.assertTrue(first["ok"])
        self.assertEqual(self.ed.rechecks_remaining(), 0)
        with self.assertRaises(RecheckExhausted):
            self.ed.recheck_page_show_through()

    def test_gate_is_independent_and_reusable(self):
        gate = RecheckGate(attempts_allowed=1)
        gate.recheck(lambda: self.ed.folded_mockup_check())
        with self.assertRaises(RecheckExhausted):
            gate.recheck(lambda: self.ed.folded_mockup_check())


class TriageTests(unittest.TestCase):
    def test_page_show_through_prioritised_only_after_jacket_ready(self):
        deferred = triage_page_show_through(
            jacket_implemented=False, jacket_fold_check_ok=False,
            current_deadline="normal")
        self.assertEqual(deferred["decision"], "deferred_to_next_item")
        self.assertEqual(deferred["deadline"], "normal")

        ready = triage_page_show_through(
            jacket_implemented=True, jacket_fold_check_ok=True,
            current_deadline="normal")
        self.assertEqual(ready["decision"], "priority_now")
        self.assertEqual(ready["deadline"], "shortened")

        # implemented jacket that fails the mockup still defers
        broken = triage_page_show_through(
            jacket_implemented=True, jacket_fold_check_ok=False,
            current_deadline="normal")
        self.assertEqual(broken["decision"], "deferred_to_next_item")


class SvgOverlayTests(unittest.TestCase):
    def test_svg_carries_ghost_layer_below_solid_parts(self):
        ed = PaperDollEditor(build_handoff_scene())
        result = ed.resolve()
        svg = ed._svg_frame(ed.timeline.poses[2],
                            result.resolutions[2])
        self.assertIn("data-ghost=", svg)
        self.assertIn('data-kind="handprint"', svg)
        # ghost polygons are emitted before solid part polygons
        first_ghost = svg.index("data-ghost=")
        first_solid = svg.index("data-part=")
        self.assertLess(first_ghost, first_solid)
        # baking turns a registration mark solid-coloured but never a hand
        ed.bake_cover_ghosts()
        svg_baked = ed._svg_frame(ed.timeline.poses[2],
                                  ed.resolve().resolutions[2])
        self.assertIn('data-baked="true"', svg_baked)


if __name__ == "__main__":
    unittest.main(verbosity=2)
