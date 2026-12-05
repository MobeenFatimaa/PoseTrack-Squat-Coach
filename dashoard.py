import time
import cv2
import numpy as np


class AnalyticsDashboard:
    def __init__(self, width=420):
        self.width = width
        self.start_time = time.perf_counter()

    def reset_timer(self):
        self.start_time = time.perf_counter()

    def _draw_mini_pose(self, canvas, results, box_x, box_y, box_w, box_h):
        """Draw a normalized live pose stick-figure inside the dashboard box."""
        cv2.rectangle(canvas, (box_x, box_y), (box_x + box_w, box_y + box_h), (24, 28, 36), -1)
        cv2.rectangle(canvas, (box_x, box_y), (box_x + box_w, box_y + box_h), (60, 70, 88), 1)
        cv2.putText(
            canvas,
            "LIVE POSE TRACKER",
            (box_x + 12, box_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (150, 170, 200),
            1,
        )

        if not results.pose_landmarks:
            cv2.putText(
                canvas,
                "No Pose Detected",
                (box_x + 115, box_y + box_h // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (90, 100, 120),
                1,
            )
            return

        pad_x = 35
        pad_y = 35
        draw_w = box_w - 2 * pad_x
        draw_h = box_h - 2 * pad_y

        lms = results.pose_landmarks.landmark
        pts = {}
        for idx, lm in enumerate(lms):
            if lm.visibility > 0.35:
                px = int(box_x + pad_x + lm.x * draw_w)
                py = int(box_y + pad_y + lm.y * draw_h)
                pts[idx] = (px, py)

        connections = [
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (27, 29), (29, 31),
            (24, 26), (26, 28), (28, 30), (30, 32),
        ]

        for a_idx, b_idx in connections:
            if a_idx in pts and b_idx in pts:
                cv2.line(canvas, pts[a_idx], pts[b_idx], (0, 215, 255), 2)

        for _, pt in pts.items():
            cv2.circle(canvas, pt, 3, (0, 255, 140), -1)

    def render(self, height, results, counter, pose_is_set, setup_msg):
        """Build and return the right-side analytics panel image of shape (height, self.width, 3)."""
        panel = np.zeros((height, self.width, 3), dtype=np.uint8)
        panel[:] = (16, 19, 25)  # Dark slate background

        # Header
        cv2.rectangle(panel, (0, 0), (self.width, 54), (26, 32, 44), -1)
        cv2.putText(
            panel,
            "SQUAT ANALYTICS DASHBOARD",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
        )

        # Live Pose Mini-Canvas (fits cleanly even on shorter videos)
        pose_box_h = max(140, min(220, int(height * 0.28)))
        self._draw_mini_pose(panel, results, 18, 68, self.width - 36, pose_box_h)

        y = 68 + pose_box_h + 24

        # Reps & Stage row
        stage_color = (0, 220, 120) if counter.stage == "up" else (0, 180, 255)
        cv2.putText(panel, "REPS", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (145, 160, 185), 1)
        cv2.putText(panel, "STAGE", (190, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (145, 160, 185), 1)

        y += 38
        cv2.putText(panel, str(counter.reps), (18, y), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 255, 140), 3)
        cv2.putText(panel, counter.stage.upper(), (190, y), cv2.FONT_HERSHEY_SIMPLEX, 1.05, stage_color, 2)

        # Current Knee Angle & Best Depth
        y += 42
        cur_ang_str = f"{int(counter.current_angle)} deg" if counter.current_angle is not None else "--"
        best_ang_str = f"{int(counter.deepest_angle)} deg" if counter.deepest_angle is not None else "--"
        cv2.putText(panel, f"Knee Angle: {cur_ang_str}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 0), 2)

        y += 30
        cv2.putText(panel, f"Deepest Angle: {best_ang_str}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (210, 220, 235), 1)

        # Squat Depth Progress Bar (170 deg = 0%, <= down_threshold = 100%)
        y += 26
        bar_x, bar_w, bar_h = 18, self.width - 36, 18
        if counter.current_angle is not None:
            span = max(1.0, 170.0 - counter.down_threshold)
            progress = np.clip((170.0 - counter.current_angle) / span, 0.0, 1.0)
        else:
            progress = 0.0

        cv2.rectangle(panel, (bar_x, y), (bar_x + bar_w, y + bar_h), (42, 48, 62), -1)
        fill_w = int(bar_w * progress)
        bar_color = (0, 255, 120) if progress >= 0.85 else (0, 190, 255)
        cv2.rectangle(panel, (bar_x, y), (bar_x + fill_w, y + bar_h), bar_color, -1)
        cv2.rectangle(panel, (bar_x, y), (bar_x + bar_w, y + bar_h), (90, 105, 130), 1)

        # Pace, Elapsed Time & Average Rep Depth
        elapsed = int(time.perf_counter() - self.start_time)
        mins, secs = divmod(elapsed, 60)
        last_rep_str = f"{counter.last_rep_sec:.1f}s" if counter.last_rep_sec is not None else "--"
        avg_depth_str = (
            f"{np.mean(counter.rep_depths):.1f} deg" if counter.rep_depths else "--"
        )

        y += 46
        cv2.putText(panel, f"Session Time: {mins:02d}:{secs:02d}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 205, 225), 1)
        y += 28
        cv2.putText(panel, f"Last Rep Time: {last_rep_str}   Avg Depth: {avg_depth_str}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (190, 205, 225), 1)

        # Status / Coach Box at bottom
        coach_text = counter.feedback if pose_is_set else f"Setup: {setup_msg}"
        y += 38
        if y + 45 < height:
            cv2.rectangle(panel, (18, y - 22), (self.width - 18, y + 18), (30, 38, 52), -1)
            cv2.putText(
                panel,
                coach_text[:42],
                (26, y + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (120, 240, 255),
                1,
            )

        return panel
