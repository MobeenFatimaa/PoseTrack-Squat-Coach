import time
import cv2
import numpy as np

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]


class AnalyticsDashboard:
    """Renders a scale-aware side-by-side analytics panel for squat tracking."""

    def __init__(self, width=None):
        # If width is None, it adapts dynamically to frame height for clean proportions
        self.fixed_width = int(width) if width is not None else None
        self.width = int(width) if width is not None else 480
        self.start_time = time.perf_counter()

    def reset_timer(self):
        self.start_time = time.perf_counter()

    def compute_width(self, frame_height):
        if self.fixed_width is not None:
            self.width = self.fixed_width
        else:
            # ~46% of frame height gives crisp proportions on both 720p and 1080p+ videos
            self.width = max(420, min(680, int(frame_height * 0.46)))
        return self.width

    @staticmethod
    def _wrap_text(text, max_chars=46):
        words = text.split()
        lines = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word[:max_chars]
        if current:
            lines.append(current)
        return lines[:2]

    def _draw_mini_pose(self, canvas, results, box_x, box_y, box_w, box_h, s):
        """Draw a normalized live pose stick-figure inside the dashboard box."""
        cv2.rectangle(canvas, (box_x, box_y), (box_x + box_w, box_y + box_h), (24, 28, 36), -1)
        cv2.rectangle(canvas, (box_x, box_y), (box_x + box_w, box_y + box_h), (60, 70, 88), max(1, int(round(s))))
        cv2.putText(
            canvas,
            "LIVE POSE TRACKER",
            (box_x + int(14 * s), box_y + int(26 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 * s,
            (150, 170, 200),
            max(1, int(round(1.1 * s))),
        )

        if not results or not results.pose_landmarks:
            cv2.putText(
                canvas,
                "No Pose Detected",
                (box_x + max(16, int(box_w * 0.25)), box_y + box_h // 2 + int(6 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65 * s,
                (90, 100, 120),
                max(1, int(round(1.2 * s))),
            )
            return

        pad_x = int(36 * s)
        pad_y = int(36 * s)
        draw_w = max(24, box_w - 2 * pad_x)
        draw_h = max(24, box_h - 2 * pad_y)

        lms = results.pose_landmarks.landmark
        pts = {}
        for idx, lm in enumerate(lms):
            if lm.visibility > 0.35:
                px = int(box_x + pad_x + lm.x * draw_w)
                py = int(box_y + pad_y + lm.y * draw_h)
                pts[idx] = (px, py)

        line_thick = max(2, int(round(2.2 * s)))
        dot_rad = max(3, int(round(3.5 * s)))

        for a_idx, b_idx in POSE_CONNECTIONS:
            if a_idx in pts and b_idx in pts:
                cv2.line(canvas, pts[a_idx], pts[b_idx], (0, 215, 255), line_thick)

        for _, pt in pts.items():
            cv2.circle(canvas, pt, dot_rad, (0, 255, 140), -1)

    def render(self, height, results, counter, pose_is_set, setup_msg):
        """Build and return the right-side analytics panel image of shape (height, self.width, 3)."""
        w_panel = self.compute_width(height)
        # Scale factor normalized around a 720p vertical reference
        s = max(0.85, min(1.85, height / 720.0))
        pad = int(20 * s)

        panel = np.zeros((height, w_panel, 3), dtype=np.uint8)
        panel[:] = (16, 19, 25)

        # Header
        header_h = int(62 * s)
        cv2.rectangle(panel, (0, 0), (w_panel, header_h), (26, 32, 44), -1)
        cv2.putText(
            panel,
            "SQUAT ANALYTICS DASHBOARD",
            (pad, int(40 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72 * s,
            (255, 255, 255),
            max(1, int(round(2.0 * s))),
        )

        # Live Pose Mini-Canvas
        pose_box_y = header_h + int(14 * s)
        pose_box_h = max(150, min(250, int(height * 0.27)))
        self._draw_mini_pose(panel, results, pad, pose_box_y, w_panel - 2 * pad, pose_box_h, s)

        y = pose_box_y + pose_box_h + int(28 * s)
        stage_x = pad + int((w_panel - 2 * pad) * 0.46)

        # Reps & Stage labels
        stage_color = (0, 220, 120) if counter.stage == "up" else (0, 180, 255)
        label_scale = 0.58 * s
        label_thick = max(1, int(round(1.2 * s)))
        cv2.putText(panel, "REPS", (pad, y), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (145, 160, 185), label_thick)
        cv2.putText(panel, "STAGE", (stage_x, y), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (145, 160, 185), label_thick)

        # Reps & Stage values
        y += int(42 * s)
        cv2.putText(
            panel,
            str(counter.reps),
            (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.30 * s,
            (0, 255, 140),
            max(2, int(round(3.0 * s))),
        )
        cv2.putText(
            panel,
            counter.stage.upper(),
            (stage_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.05 * s,
            stage_color,
            max(2, int(round(2.2 * s))),
        )

        # Current Knee Angle & Deepest Angle
        y += int(44 * s)
        cur_ang_str = f"{int(counter.current_angle)} deg" if counter.current_angle is not None else "--"
        best_ang_str = f"{int(counter.deepest_angle)} deg" if counter.deepest_angle is not None else "--"
        cv2.putText(
            panel,
            f"Knee Angle: {cur_ang_str}",
            (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66 * s,
            (255, 255, 0),
            max(1, int(round(1.8 * s))),
        )

        y += int(32 * s)
        cv2.putText(
            panel,
            f"Deepest Angle: {best_ang_str}",
            (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62 * s,
            (210, 220, 235),
            max(1, int(round(1.3 * s))),
        )

        # Squat Depth Progress Bar (170 deg = 0%, <= down_threshold = 100%)
        y += int(20 * s)
        bar_x = pad
        bar_w = w_panel - 2 * pad
        bar_h = max(18, int(22 * s))
        if counter.current_angle is not None:
            span = max(1.0, 170.0 - counter.down_threshold)
            progress = float(np.clip((170.0 - counter.current_angle) / span, 0.0, 1.0))
        else:
            progress = 0.0

        cv2.rectangle(panel, (bar_x, y), (bar_x + bar_w, y + bar_h), (42, 48, 62), -1)
        fill_w = int(bar_w * progress)
        bar_color = (0, 255, 120) if progress >= 0.85 else (0, 190, 255)
        cv2.rectangle(panel, (bar_x, y), (bar_x + fill_w, y + bar_h), bar_color, -1)
        cv2.rectangle(panel, (bar_x, y), (bar_x + bar_w, y + bar_h), (90, 105, 130), max(1, int(round(s))))

        # Pace, Elapsed Time & Average Rep Depth
        elapsed = int(time.perf_counter() - self.start_time)
        mins, secs = divmod(elapsed, 60)
        last_rep_str = f"{counter.last_rep_sec:.1f}s" if counter.last_rep_sec is not None else "--"
        avg_depth_str = f"{float(np.mean(counter.rep_depths)):.1f} deg" if counter.rep_depths else "--"

        stat_scale = 0.60 * s
        stat_thick = max(1, int(round(1.3 * s)))
        y += bar_h + int(32 * s)
        cv2.putText(
            panel,
            f"Session Time: {mins:02d}:{secs:02d}",
            (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            stat_scale,
            (190, 205, 225),
            stat_thick,
        )

        y += int(30 * s)
        cv2.putText(
            panel,
            f"Last Rep: {last_rep_str}   Avg Depth: {avg_depth_str}",
            (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            stat_scale,
            (190, 205, 225),
            stat_thick,
        )

        # Coach / Setup Box
        coach_text = counter.feedback if pose_is_set else f"Setup: {setup_msg}"
        max_chars = max(32, int(bar_w / (10.5 * s)))
        lines = self._wrap_text(coach_text, max_chars=max_chars)
        line_step = int(24 * s)
        box_h = int(16 * s) + (len(lines) * line_step)
        y += int(24 * s)

        if y + box_h <= height - int(10 * s):
            cv2.rectangle(panel, (bar_x, y), (bar_x + bar_w, y + box_h), (30, 38, 52), -1)
            for idx, line in enumerate(lines):
                cv2.putText(
                    panel,
                    line,
                    (bar_x + int(10 * s), y + int(22 * s) + idx * line_step),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56 * s,
                    (120, 240, 255),
                    max(1, int(round(1.2 * s))),
                )

        return panel
