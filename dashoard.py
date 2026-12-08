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
    """Modern dark-UI analytics dashboard with live pose, angle curve & rep depth chart."""

    def __init__(self, width=None):
        self.fixed_width = int(width) if width is not None else None
        self.width = int(width) if width is not None else 520
        self.start_time = time.perf_counter()

    def reset_timer(self):
        self.start_time = time.perf_counter()

    def compute_width(self, frame_height):
        if self.fixed_width is not None:
            self.width = self.fixed_width
        else:
            self.width = max(460, min(760, int(frame_height * 0.50)))
        return self.width

    @staticmethod
    def _wrap_text(text, max_chars=48):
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

    def _draw_card(self, canvas, x, y, w, h, fill=(22, 27, 38), border=(46, 56, 76), s=1.0):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), fill, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), border, max(1, int(round(s))))

    def _draw_mini_pose(self, canvas, results, box_x, box_y, box_w, box_h, s):
        self._draw_card(canvas, box_x, box_y, box_w, box_h, fill=(20, 25, 35), border=(48, 60, 82), s=s)
        cv2.putText(
            canvas,
            "LIVE SKELETON",
            (box_x + int(12 * s), box_y + int(22 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48 * s,
            (130, 155, 190),
            max(1, int(round(1.1 * s))),
            cv2.LINE_AA,
        )

        if not results or not results.pose_landmarks:
            cv2.putText(
                canvas,
                "Waiting for pose...",
                (box_x + max(14, box_w // 2 - int(75 * s)), box_y + box_h // 2 + int(6 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * s,
                (100, 115, 140),
                max(1, int(round(1.1 * s))),
                cv2.LINE_AA,
            )
            return

        pad_x = int(24 * s)
        pad_top = int(30 * s)
        pad_bot = int(14 * s)
        draw_w = max(20, box_w - 2 * pad_x)
        draw_h = max(20, box_h - pad_top - pad_bot)

        lms = results.pose_landmarks.landmark
        pts = {}
        for idx, lm in enumerate(lms):
            if lm.visibility > 0.4:
                px = int(box_x + pad_x + lm.x * draw_w)
                py = int(box_y + pad_top + lm.y * draw_h)
                pts[idx] = (px, py)

        line_t = max(2, int(round(2.2 * s)))
        dot_r = max(2, int(round(3.2 * s)))
        for a_idx, b_idx in POSE_CONNECTIONS:
            if a_idx in pts and b_idx in pts:
                col = (80, 255, 150) if a_idx >= 23 and b_idx >= 23 else (0, 215, 255)
                cv2.line(canvas, pts[a_idx], pts[b_idx], col, line_t, cv2.LINE_AA)

        for _, pt in pts.items():
            cv2.circle(canvas, pt, dot_r, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_angle_curve(self, canvas, history, down_thresh, up_thresh, box_x, box_y, box_w, box_h, s):
        self._draw_card(canvas, box_x, box_y, box_w, box_h, fill=(20, 25, 35), border=(48, 60, 82), s=s)
        cv2.putText(
            canvas,
            "KNEE ANGLE CURVE (60°-180°)",
            (box_x + int(12 * s), box_y + int(22 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46 * s,
            (130, 155, 190),
            max(1, int(round(1.1 * s))),
            cv2.LINE_AA,
        )

        gx = box_x + int(12 * s)
        gy = box_y + int(30 * s)
        gw = max(20, box_w - int(24 * s))
        gh = max(20, box_h - int(40 * s))

        min_deg, max_deg = 60.0, 180.0

        def deg_to_y(deg):
            norm = float(np.clip((deg - min_deg) / (max_deg - min_deg), 0.0, 1.0))
            return int(gy + gh - norm * gh)

        # Target depth threshold reference line
        ty = deg_to_y(down_thresh)
        cv2.line(canvas, (gx, ty), (gx + gw, ty), (60, 220, 130), max(1, int(round(s))), cv2.LINE_AA)

        if len(history) >= 2:
            vals = list(history)
            n = len(vals)
            step_x = gw / float(max(1, n - 1))
            curve_pts = []
            for i, deg in enumerate(vals):
                px = int(round(gx + i * step_x))
                py = deg_to_y(deg)
                curve_pts.append((px, py))

            for i in range(1, len(curve_pts)):
                cv2.line(
                    canvas,
                    curve_pts[i - 1],
                    curve_pts[i],
                    (0, 225, 255),
                    max(2, int(round(2.2 * s))),
                    cv2.LINE_AA,
                )

    def _draw_rep_bars(self, canvas, rep_depths, down_thresh, box_x, box_y, box_w, box_h, s):
        self._draw_card(canvas, box_x, box_y, box_w, box_h, fill=(20, 25, 35), border=(48, 60, 82), s=s)
        cv2.putText(
            canvas,
            "REP MIN KNEE ANGLE (LOWER = DEEPER)",
            (box_x + int(12 * s), box_y + int(22 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46 * s,
            (130, 155, 190),
            max(1, int(round(1.1 * s))),
            cv2.LINE_AA,
        )

        if not rep_depths:
            cv2.putText(
                canvas,
                "Complete a rep to see depth bars",
                (box_x + int(12 * s), box_y + box_h // 2 + int(10 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50 * s,
                (100, 115, 140),
                max(1, int(round(1.1 * s))),
                cv2.LINE_AA,
            )
            return

        recent = rep_depths[-10:]
        bx = box_x + int(12 * s)
        by = box_y + int(32 * s)
        bw = max(20, box_w - int(24 * s))
        bh = max(18, box_h - int(42 * s))

        slot_w = bw / float(len(recent))
        bar_w = max(6, int(slot_w * 0.62))

        for i, deg in enumerate(recent):
            # 170 deg -> small bar, <= 80 deg -> full bar
            depth_ratio = float(np.clip((170.0 - deg) / 90.0, 0.12, 1.0))
            col_h = int(bh * depth_ratio)
            x0 = int(round(bx + i * slot_w + (slot_w - bar_w) * 0.5))
            y0 = by + bh - col_h
            color = (70, 245, 140) if deg <= down_thresh else (0, 190, 255)
            cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, by + bh), color, -1)

    def render(self, height, results, counter, pose_is_set, setup_msg):
        """Build and return the right-side analytics panel image of shape (height, self.width, 3)."""
        w_panel = self.compute_width(height)
        s = max(0.8, min(2.0, height / 720.0))
        pad = int(16 * s)
        inner_w = w_panel - 2 * pad

        panel = np.zeros((height, w_panel, 3), dtype=np.uint8)
        panel[:] = (13, 16, 23)

        # Header
        header_h = int(56 * s)
        cv2.rectangle(panel, (0, 0), (w_panel, header_h), (22, 28, 40), -1)
        cv2.line(panel, (0, header_h), (w_panel, header_h), (0, 200, 255), max(2, int(round(2.0 * s))))
        cv2.putText(
            panel,
            "SQUAT BIOMECHANICS STUDIO",
            (pad, int(37 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66 * s,
            (255, 255, 255),
            max(2, int(round(2.0 * s))),
            cv2.LINE_AA,
        )

        # Top row: Reps Card + Stage Card
        y = header_h + int(12 * s)
        kpi_h = int(78 * s)
        half_w = (inner_w - int(10 * s)) // 2

        self._draw_card(panel, pad, y, half_w, kpi_h, s=s)
        cv2.putText(
            panel, "TOTAL REPS", (pad + int(12 * s), y + int(22 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (140, 160, 190), max(1, int(round(1.1 * s))), cv2.LINE_AA
        )
        cv2.putText(
            panel, str(counter.reps), (pad + int(12 * s), y + int(62 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 1.25 * s, (70, 255, 150), max(2, int(round(2.8 * s))), cv2.LINE_AA
        )

        stage_x = pad + half_w + int(10 * s)
        stage_col = (70, 255, 150) if counter.stage == "up" else (0, 195, 255)
        self._draw_card(panel, stage_x, y, half_w, kpi_h, s=s)
        cv2.putText(
            panel, "CURRENT STAGE", (stage_x + int(12 * s), y + int(22 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (140, 160, 190), max(1, int(round(1.1 * s))), cv2.LINE_AA
        )
        cv2.putText(
            panel, counter.stage.upper(), (stage_x + int(12 * s), y + int(60 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 1.05 * s, stage_col, max(2, int(round(2.4 * s))), cv2.LINE_AA
        )

        # Second row: Live Skeleton + Knee Angle Curve
        y += kpi_h + int(10 * s)
        split_h = max(135, min(220, int(height * 0.22)))
        self._draw_mini_pose(panel, results, pad, y, half_w, split_h, s)
        self._draw_angle_curve(
            panel, counter.angle_history, counter.down_threshold, counter.up_threshold,
            stage_x, y, half_w, split_h, s
        )

        # Third row: Angle Readouts + Depth Gauge
        y += split_h + int(10 * s)
        gauge_h = int(78 * s)
        self._draw_card(panel, pad, y, inner_w, gauge_h, s=s)

        cur_str = f"{int(round(counter.current_angle))}°" if counter.current_angle is not None else "--"
        best_str = f"{int(round(counter.deepest_angle))}°" if counter.deepest_angle is not None else "--"
        cv2.putText(
            panel, f"Knee: {cur_str}", (pad + int(12 * s), y + int(25 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56 * s, (0, 235, 255), max(1, int(round(1.6 * s))), cv2.LINE_AA
        )
        cv2.putText(
            panel, f"Deepest: {best_str}", (pad + int(12 * s) + half_w, y + int(25 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56 * s, (215, 225, 240), max(1, int(round(1.4 * s))), cv2.LINE_AA
        )

        bx = pad + int(12 * s)
        bw = inner_w - int(24 * s)
        by = y + int(40 * s)
        bh = max(16, int(20 * s))

        if counter.current_angle is not None:
            span = max(1.0, 170.0 - counter.down_threshold)
            prog = float(np.clip((170.0 - counter.current_angle) / span, 0.0, 1.0))
        else:
            prog = 0.0

        cv2.rectangle(panel, (bx, by), (bx + bw, by + bh), (36, 44, 58), -1)
        fill_col = (70, 255, 150) if prog >= 0.85 else (0, 195, 255)
        cv2.rectangle(panel, (bx, by), (bx + int(bw * prog), by + bh), fill_col, -1)
        cv2.rectangle(panel, (bx, by), (bx + bw, by + bh), (85, 100, 125), max(1, int(round(s))))

        # Fourth row: Per-rep depth bars
        y += gauge_h + int(10 * s)
        bars_h = max(95, min(160, int(height * 0.15)))
        if y + bars_h + int(75 * s) < height:
            self._draw_rep_bars(panel, counter.rep_depths, counter.down_threshold, pad, y, inner_w, bars_h, s)
            y += bars_h + int(10 * s)

        # Stats & Coach footer
        elapsed = int(time.perf_counter() - self.start_time)
        mins, secs = divmod(elapsed, 60)
        last_rep_str = f"{counter.last_rep_sec:.1f}s" if counter.last_rep_sec is not None else "--"
        avg_depth_str = f"{float(np.mean(counter.rep_depths)):.1f}°" if counter.rep_depths else "--"

        stat_h = int(52 * s)
        if y + stat_h < height:
            self._draw_card(panel, pad, y, inner_w, stat_h, s=s)
            cv2.putText(
                panel,
                f"Time {mins:02d}:{secs:02d}  |  Last {last_rep_str}  |  Avg Depth {avg_depth_str}",
                (pad + int(12 * s), y + int(32 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50 * s,
                (205, 218, 235),
                max(1, int(round(1.2 * s))),
                cv2.LINE_AA,
            )
            y += stat_h + int(10 * s)

        coach_text = counter.feedback if pose_is_set else f"Setup: {setup_msg}"
        lines = self._wrap_text(coach_text, max_chars=max(34, int(inner_w / (10.5 * s))))
        coach_h = int(16 * s) + len(lines) * int(22 * s)
        if y + coach_h <= height - int(8 * s):
            self._draw_card(panel, pad, y, inner_w, coach_h, fill=(24, 34, 48), border=(0, 190, 240), s=s)
            for idx, line in enumerate(lines):
                cv2.putText(
                    panel,
                    line,
                    (pad + int(12 * s), y + int(22 * s) + idx * int(22 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52 * s,
                    (120, 245, 255),
                    max(1, int(round(1.2 * s))),
                    cv2.LINE_AA,
                )

        return panel
