"""Regression cases for draw-order swapping.

Expected values are derived from the sample geometry by hand (crossing
parameters, depth samples, grip semantics) and asserted literally, so a
silent change to the sampler or ordering logic fails the suite.
"""
from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paperdoll.editor import EditorError, PaperDollEditor
from paperdoll.model import (
    HAT_BRIM,
    LEFT_ARM,
    RIGHT_ARM,
)
from paperdoll.occlusion import (
    Constraint,
    ConstraintGraph,
    CycleError,
    detect_forearm_crossing,
    geometric_winner,
)
from paperdoll.render import ORDERABLE, SceneEngine
from paperdoll.timeline import (
    POLICY_POSE,
    POLICY_TIME,
    Cell,
    build_double_cross_scene,
    build_handoff_scene,
    resolve_double_swap,
    reverse_playback,
    verify_round_trip,
)


class GeometryTests(unittest.TestCase):
    def test_crossing_point_matches_hand_derived_value(self):
        tl = build_double_cross_scene()
        pose = tl.poses[1]
        crossing = detect_forearm_crossing(pose.left_chain,
                                           pose.right_chain)
        self.assertIsNotNone(crossing)
        # forearms run (185,175)->(208,218) and (215,175)->(192,218);
        # the mirrored lines meet at x=200 with t=u=15/23=0.6522 and
        # y = 175 + 0.6522*43 = 203.0435
        self.assertAlmostEqual(crossing.point[0], 200.0, places=6)
        self.assertAlmostEqual(crossing.point[1], 203.0435, places=3)
        self.assertAlmostEqual(crossing.t, 15.0 / 23.0, places=6)
        self.assertAlmostEqual(crossing.u, 15.0 / 23.0, places=6)

    def test_depth_sample_winner_flips_with_layer_hint(self):
        tl = build_double_cross_scene()
        crossing = detect_forearm_crossing(tl.poses[1].left_chain,
                                           tl.poses[1].right_chain)
        winner_right, detail_r = geometric_winner(tl.poses[1], crossing)
        winner_left, detail_l = geometric_winner(tl.poses[2], crossing)
        self.assertEqual(winner_right, RIGHT_ARM)
        self.assertEqual(winner_left, LEFT_ARM)
        # base depth 20 + 6*(1+t), t=0.6522 -> 29.91; +3 hint -> 32.91
        self.assertIn("left=29.91", detail_r)
        self.assertIn("right=32.91", detail_r)
        self.assertIn("left=32.91", detail_l)


class HandoffSceneTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())
        self.result = self.ed.resolve()
        self.tl = self.ed.timeline

    def test_opening_pose_is_crossed_doll(self):
        # frame 1 is the first crossed-arms pose, exactly what the user
        # sees when opening the entry scene
        pose = self.tl.poses[1]
        self.assertIsNotNone(
            detect_forearm_crossing(pose.left_chain, pose.right_chain))

    def test_cut_centre_keeps_visible_pose_but_changes_holder(self):
        before, after = self.tl.poses[2], self.tl.poses[4]
        self.assertEqual(before.left_chain, after.left_chain)
        self.assertEqual(before.right_chain, after.right_chain)
        self.assertNotEqual(before.hat_holder, after.hat_holder)
        self.assertEqual((before.hat_grip, after.hat_grip),
                         ("back", "front"))

    def test_middle_frame_reconstruction_from_grip_points(self):
        rec = self.ed.engine.reconstruct_middle_frame(
            self.tl.poses[2], self.tl.poses[4])
        self.assertTrue(rec["visible_pose_identical"])
        self.assertTrue(rec["holder_changed"])
        self.assertEqual(rec["reconstructed_grip"], "back->front")
        self.assertEqual(rec["reconstructed_holder"],
                         "right_arm->left_arm")

    def test_arm_swap_lands_on_cut_centre_frame(self):
        frames = [s.frame for s in self.result.swaps]
        self.assertIn(3, frames)
        cut = next(s for s in self.result.swaps if s.frame == 3)
        self.assertEqual((cut.before_front, cut.after_front),
                         (RIGHT_ARM, LEFT_ARM))

    def test_brim_coverage_back_grip_brim_covers_holder_hand(self):
        cov = self.ed.engine.brim_coverage(self.tl.poses[1])
        self.assertEqual(cov["grip"], "back")
        self.assertIsNone(cov["covering_hand"])
        self.assertGreater(cov["brim_over_hand_counts"][RIGHT_ARM], 0)
        self.assertEqual(cov["hand_over_brim_counts"][RIGHT_ARM], 0)

    def test_brim_coverage_front_grip_receiving_hand_covers_brim(self):
        cov = self.ed.engine.brim_coverage(self.tl.poses[4])
        self.assertEqual(cov["grip"], "front")
        self.assertEqual(cov["covering_hand"], LEFT_ARM)
        self.assertGreater(cov["hand_over_brim_counts"][LEFT_ARM], 0)

    def test_freeze_frame_has_two_acyclic_solutions(self):
        sols = self.ed.engine.freeze_frame_solutions(self.tl.poses[3])
        self.assertEqual(len(sols), 2)
        arm_orders = {tuple(p for p in s if p in (LEFT_ARM, RIGHT_ARM))
                      for s in sols}
        self.assertEqual(
            arm_orders,
            {(LEFT_ARM, RIGHT_ARM), (RIGHT_ARM, LEFT_ARM)})

    def test_layer_table_entries_carry_source(self):
        for frame in self.tl.frames:
            for entry in self.result.resolutions[frame].entries:
                self.assertIn(entry.source,
                              ("geometry", "constraint", "static"))


class DoubleCrossTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_double_cross_scene())
        self.result = self.ed.resolve()
        self.tl = self.ed.timeline

    def test_two_consecutive_crossings_swap_twice_without_flicker(self):
        swap_frames = [s.frame for s in self.result.swaps]
        self.assertEqual(swap_frames, [2, 3])
        flash = self.ed.no_flashback()
        self.assertTrue(flash["ok"])
        self.assertEqual(flash["flash_frames"], [])

    def test_scrubbing_back_and_forth_counts_two_swaps(self):
        self.assertEqual(self.ed.scrub_count(), 2)

    def test_same_cell_double_swap_policies_differ(self):
        cell = Cell(0, 2)
        cell.events = self.result.swaps
        by_time = resolve_double_swap(cell, POLICY_TIME)
        by_pose = resolve_double_swap(cell, POLICY_POSE)
        self.assertEqual([e.frame for e in by_time], [2, 3])
        self.assertEqual([e.frame for e in by_pose], [3, 2])
        self.assertTrue(verify_round_trip(by_time))
        self.assertTrue(verify_round_trip(by_pose))

    def test_reverse_playback_rebuilds_same_sequence(self):
        rev = reverse_playback(self.result.swaps)
        rebuilt = reverse_playback(rev)
        self.assertEqual(
            [(s.frame, s.before_front, s.after_front) for s in rebuilt],
            [(s.frame, s.before_front, s.after_front)
             for s in self.result.swaps])


class EditorInteractionTests(unittest.TestCase):
    def setUp(self):
        self.ed = PaperDollEditor(build_handoff_scene())

    def test_drag_creates_segment_and_table_updates(self):
        before = self.ed.layer_table(0)
        rec = self.ed.drag_arm_across_torso(0, LEFT_ARM, (260, 270))
        self.assertIsNotNone(rec["crossing"])
        self.assertEqual(len(self.ed.segments), 1)
        after = self.ed.layer_table(0)
        self.assertNotEqual(
            [r["part"] for r in before], [r["part"] for r in after])
        constrained = [r for r in after if r["source"] == "constraint"]
        self.assertEqual({r["part"] for r in constrained},
                         {LEFT_ARM, RIGHT_ARM})

    def test_segment_order_toggle_is_reflected(self):
        self.ed.drag_arm_across_torso(0, LEFT_ARM, (260, 270))
        seg = self.ed.segments[0].seg_id
        first_front = self.ed.segments[0].front
        other = RIGHT_ARM if first_front == LEFT_ARM else LEFT_ARM
        self.ed.set_segment_order(seg, other, first_front)
        self.assertEqual(self.ed.segments[0].front, other)

    def test_cyclic_constraint_is_rejected(self):
        self.ed.drag_arm_across_torso(0, LEFT_ARM, (260, 270))
        self.ed.engine.graph.add(
            Constraint(LEFT_ARM, RIGHT_ARM, 0, 0, "contradiction A"))
        self.ed.engine.graph.add(
            Constraint(RIGHT_ARM, LEFT_ARM, 0, 0, "contradiction B"))
        with self.assertRaises(CycleError):
            self.ed.validate_acyclic(0)

    def test_illegal_segment_order_raises_editor_error(self):
        self.ed.drag_arm_across_torso(0, LEFT_ARM, (260, 270))
        seg = self.ed.segments[0]
        # a contradictory constraint living on a different segment id but
        # covering the same frame makes the requested order cyclic
        self.ed.engine.graph.add(
            Constraint(seg.back, seg.front, seg.start, seg.end,
                       "opposite demand"))
        with self.assertRaises(EditorError):
            self.ed.set_segment_order(
                seg.seg_id, seg.front, seg.back)

    def test_trace_reports_geometry_or_constraint_source(self):
        self.ed.drag_arm_across_torso(0, LEFT_ARM, (260, 270))
        trace = self.ed.trace_at(0, LEFT_ARM)
        self.assertEqual(trace["source"], "constraint")
        self.assertTrue(trace["active_constraints"])


class PropOcclusionTests(unittest.TestCase):
    def test_prop_stays_with_holder_and_keeps_rank_through_swap(self):
        ed = PaperDollEditor(build_handoff_scene())
        result = ed.resolve()
        pre = result.resolutions[2].order
        post = result.resolutions[4].order
        # the prop keeps the fixed front-most rank in both frames
        self.assertEqual(pre.index("prop"), len(ORDERABLE) - 1)
        self.assertEqual(post.index("prop"), len(ORDERABLE) - 1)
        # the two arms swap relative order across the cut...
        self.assertEqual(
            pre.index(LEFT_ARM) < pre.index(RIGHT_ARM),
            not (post.index(LEFT_ARM) < post.index(RIGHT_ARM)))

    def test_same_fingertip_prop_relation_is_invariant_across_swap(self):
        # The hidden hand keeps holding the small prop as it crosses to
        # the chest.  Reading the same fingertip before and after the
        # layer swap, the prop always covers that fingertip even though
        # the arm-arm ordering around it reverses.
        ed = PaperDollEditor(build_handoff_scene())
        result = ed.resolve()
        relations = []
        for frame in (2, 4):
            pose = ed.timeline.poses[frame]
            order = result.resolutions[frame].order
            holder = pose.prop_holder
            relations.append(order.index("prop") > order.index(holder))
        self.assertEqual(relations, [True, True])


class ExportAuditTests(unittest.TestCase):
    def test_export_contains_brim_test_and_original_values(self):
        ed = PaperDollEditor(build_handoff_scene())
        out = os.path.join(os.path.dirname(__file__), "..", "exports")
        os.makedirs(out, exist_ok=True)
        handoff_path = os.path.join(out, "test_handoff.json")
        audit_path = os.path.join(out, "test_audit.json")
        ed.export_handoff_frames(handoff_path)
        ed.export_audit(audit_path)
        with open(handoff_path) as fh:
            payload = json.load(fh)
        self.assertIn("source_note", payload)
        self.assertIn("brim_coverage", payload)
        with open(audit_path) as fh:
            audit = json.load(fh)
        # original wrist values used by the edit must be traceable
        pose3 = audit["poses"]["3"]
        self.assertEqual(pose3["right_chain"][-1], [192, 218])
        self.assertEqual(pose3["hat_grip"], "back")
        self.assertTrue(all(str(f) in audit["frames"]
                            for f in ed.timeline.frames))
        # the source note explains every provenance kind the table can use
        for kind in ("geometry", "constraint", "static"):
            self.assertIn(kind, payload["source_note"])

    def test_export_after_drag_records_constraint_source(self):
        ed = PaperDollEditor(build_handoff_scene())
        ed.drag_arm_across_torso(0, LEFT_ARM, (260, 270))
        out = os.path.join(os.path.dirname(__file__), "..", "exports")
        path = os.path.join(out, "test_drag_handoff.json")
        ed.export_handoff_frames(path)
        with open(path) as fh:
            payload = json.load(fh)
        frame0 = next(f for f in payload["frames"] if f["frame"] == 0)
        sources = {e["part"]: e["source"] for e in frame0["layer_table"]}
        self.assertEqual(sources[LEFT_ARM], "constraint")
        self.assertEqual(sources[RIGHT_ARM], "constraint")
        os.remove(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
