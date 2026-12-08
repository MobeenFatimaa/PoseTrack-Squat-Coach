import time
import cv2
import numpy as np


class AnalyticsDashboard:
    """Multi-panel biomechanics timeline dashboard inspired by multi-joint angle trackers."""

    def __init__(self, width=None):
        self.fixed_width = int(width) if width is not None else None
        self.width = int(width) if width is not None else 720
        self.start_time = time.perf_counter()

    def reset_timer(self):
        self.start_time = time.perf_counter()

    def compute_width(self, frame_height):
        if self.fixed_width is not None:
            self.width = self.fixed_width
        else:
            # Wide enough so the 3 bottom joint charts and top timeline have plenty of room
            self.width = max(680, min(1180, int(frame_height * 0.88)))
        return self.width

    def _draw_card(self, canvas, x, y, w, h, fill=(20, 23, 29), border=(42, 48, 58), s=1.0):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), fill, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), border, max(1, int(round(s))))

    @staticmethod
    def _draw_dashed_hline(canvas, x0, x1, y, color, dash_len=8, gap_len=6, thickness=1):
        x = float(x0)
        while x < x1:
            seg_end = min(x1, x + dash_len)
            cv2.line(canvas, (int(round(x)), y), (int(round(seg_end)), y), color, thickness, cv2.LINE_AA)
            x += dash_len + gap_len

    @staticmethod
    def _draw_dashed_vline(canvas, x, y0, y1, color, dash_len=6, gap_len=5, thickness=1):
        y = float(y0)
        while y < y1:
            seg_end = min(y1, y + dash_len)
            cv2.line(canvas, (x, int(round(y))), (x, int(round(seg_end))), color, thickness, cv2.LINE_AA)
            y += dash_len + gap_len

    def _time_to_x(self, t, t_min, t_span, gx, gw):
        ratio = float(np.clip((t - t_min) / max(1e-6, t_span), 0.0, 1.0))
        return int(round(gx + ratio * gw))

    def _val_to_y(self, val, v_min, v_max, gy, gh):
        ratio = float(np.clip((val - v_min) / max(1e-6, v_max - v_min), 0.0, 1.0))
        return int(round(gy + gh - ratio * gh))

    def _draw_primary_panel(
        self,
        canvas,
        counter,
        elapsed_sec,
        box_x,
        box_y,
        box_w,
        box_h,
        s,
    ):
        """Draw the large top Knee Angle timeline card with rep markers, cursor & time axis."""
        self._draw_card(canvas, box_x, box_y, box_w, box_h, fill=(21, 24, 30), border=(46, 52, 64), s=s)

        # Title & big right-aligned value
        title_y = box_y + int(28 * s)
        cv2.putText(
            canvas,
            f"Knee angle  (Reps: {counter.reps} | {counter.stage.upper()})",
            (box_x + int(16 * s), title_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58 * s,
            (0, 200, 255),
            max(1, int(round(1.5 * s))),
            cv2.LINE_AA,
        )

        val_str = f"{int(round(counter.current_angle))}" if counter.current_angle is not None else "--"
        val_scale = 1.05 * s
        val_thick = max(2, int(round(2.4 * s)))
        (vw, _), _ = cv2.getTextSize(val_str, cv2.FONT_HERSHEY_SIMPLEX, val_scale, val_thick)
        deg_scale = 0.56 * s
        (dw, _), _ = cv2.getTextSize("deg", cv2.FONT_HERSHEY_SIMPLEX, deg_scale, max(1, int(round(1.3 * s))))

        right_edge = box_x + box_w - int(16 * s)
        cv2.putText(
            canvas,
            "deg",
            (right_edge - dw, title_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            deg_scale,
            (150, 160, 175),
            max(1, int(round(1.3 * s))),
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            val_str,
            (right_edge - dw - int(8 * s) - vw, title_y + int(3 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            val_scale,
            (255, 255, 255),
            val_thick,
            cv2.LINE_AA,
        )

        # Plot area bounds (leave room on left for y-ticks, top for rep labels, bottom for time ticks)
        left_margin = int(42 * s)
        right_margin = int(18 * s)
        top_margin = int(56 * s)
        bot_margin = int(28 * s)

        gx = box_x + left_margin
        gy = box_y + top_margin
        gw = max(40, box_w - left_margin - right_margin)
        gh = max(40, box_h - top_margin - bot_margin)

        v_min, v_max = 30.0, 195.0
        for tick_deg in (30, 90, 120, 150, 180):
            ty = self._val_to_y(tick_deg, v_min, v_max, gy, gh)
            cv2.putText(
                canvas,
                str(tick_deg),
                (box_x + int(8 * s), ty + int(4 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42 * s,
                (130, 140, 155),
                max(1, int(round(1.0 * s))),
                cv2.LINE_AA,
            )

        # Target depth threshold dashed horizontal line
        thresh_y = self._val_to_y(counter.down_threshold, v_min, v_max, gy, gh)
        self._draw_dashed_hline(
            canvas, gx, gx + gw, thresh_y, (70, 175, 110),
            dash_len=int(8 * s), gap_len=int(6 * s), thickness=max(1, int(round(s)))
        )

        # Time window (rolling 24s window so timeline stays crisp & readable)
        window_sec = 24.0
        t_end = max(window_sec, float(elapsed_sec))
        t_start = t_end - window_sec

        # Shaded rep windows & rep numbers / 'x' markers
        overlay = canvas.copy()
        for m in counter.rep_markers:
            if m["end_t"] < t_start or m["start_t"] > t_end:
                continue
            x_a = self._time_to_x(m["start_t"], t_start, window_sec, gx, gw)
            x_b = self._time_to_x(m["end_t"], t_start, window_sec, gx, gw)
            if x_b > x_a:
                shade_col = (34, 58, 42) if m["label"] != "x" else (42, 46, 54)
                cv2.rectangle(overlay, (x_a, gy), (x_b, gy + gh), shade_col, -1)

            x_peak = self._time_to_x(m["min_t"], t_start, window_sec, gx, gw)
            self._draw_dashed_vline(canvas, x_peak, gy, gy + gh, (95, 108, 125))
            cv2.putText(
                canvas,
                m["label"],
                (x_peak - int(4 * s), gy - int(8 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50 * s,
                (235, 240, 248) if m["label"] != "x" else (150, 160, 175),
                max(1, int(round(1.3 * s))),
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)

        # Knee angle curve
        pts = [
            (self._time_to_x(item["t"], t_start, window_sec, gx, gw), self._val_to_y(item["knee"], v_min, v_max, gy, gh))
            for item in counter.timeline
            if t_start <= item["t"] <= t_end
        ]

        if len(pts) >= 2:
            for i in range(1, len(pts)):
                cv2.line(
                    canvas,
                    pts[i - 1],
                    pts[i],
                    (0, 200, 255),
                    max(2, int(round(2.8 * s))),
                    cv2.LINE_AA,
                )

            # Vertical cursor & marker dot at latest point
            cx, cy = pts[-1]
            cv2.line(canvas, (cx, gy), (cx, gy + gh), (210, 220, 235), max(1, int(round(1.2 * s))), cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(5, int(round(6.5 * s))), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(3, int(round(4.2 * s))), (0, 200, 255), -1, cv2.LINE_AA)

        # Bottom time axis ticks
        num_ticks = 6
        for i in range(num_ticks):
            frac = i / float(num_ticks - 1)
            t_label = int(round(t_start + frac * window_sec))
            tx = int(round(gx + frac * gw))
            cv2.putText(
                canvas,
                f"{t_label}s",
                (tx - int(10 * s), gy + gh + int(18 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42 * s,
                (130, 140, 155),
                max(1, int(round(1.0 * s))),
                cv2.LINE_AA,
            )

    def _draw_sub_joint_card(
        self,
        canvas,
        title,
        val,
        key_name,
        line_color,
        counter,
        elapsed_sec,
        box_x,
        box_y,
        box_w,
        box_h,
        s,
        v_min=30.0,
        v_max=190.0,
    ):
        """Draw one of the three bottom joint-angle cards (Hip, Torso, Ankle)."""
        self._draw_card(canvas, box_x, box_y, box_w, box_h, fill=(21, 24, 30), border=(46, 52, 64), s=s)

        hy = box_y + int(24 * s)
        cv2.putText(
            canvas,
            title,
            (box_x + int(12 * s), hy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50 * s,
            line_color,
            max(1, int(round(1.4 * s))),
            cv2.LINE_AA,
        )

        val_txt = f"{int(round(val))}" if val is not None else "--"
        v_scale = 0.72 * s
        v_thick = max(1, int(round(1.8 * s)))
        (vw, _), _ = cv2.getTextSize(val_txt, cv2.FONT_HERSHEY_SIMPLEX, v_scale, v_thick)
        d_scale = 0.44 * s
        (dw, _), _ = cv2.getTextSize("deg", cv2.FONT_HERSHEY_SIMPLEX, d_scale, max(1, int(round(1.1 * s))))

        right_x = box_x + box_w - int(12 * s)
        cv2.putText(
            canvas,
            "deg",
            (right_x - dw, hy),
            cv2.FONT_HERSHEY_SIMPLEX,
            d_scale,
            (145, 155, 170),
            max(1, int(round(1.1 * s))),
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            val_txt,
            (right_x - dw - int(6 * s) - vw, hy + int(2 * s)),
            cv2.FONT_HERSHEY_SIMPLEX,
            v_scale,
            (255, 255, 255),
            v_thick,
            cv2.LINE_AA,
        )

        lm_x = int(34 * s)
        gx = box_x + lm_x
        gy = box_y + int(34 * s)
        gw = max(30, box_w - lm_x - int(12 * s))
        gh = max(30, box_h - int(46 * s))

        for tick in (int(v_min), int((v_min + v_max) * 0.5), int(v_max)):
            ty = self._val_to_y(tick, v_min, v_max, gy, gh)
            cv2.putText(
                canvas,
                str(tick),
                (box_x + int(6 * s), ty + int(4 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38 * s,
                (125, 135, 150),
                max(1, int(round(1.0 * s))),
                cv2.LINE_AA,
            )

        # Subtle grid lines
        for frac in (0.25, 0.5, 0.75):
            fy = int(round(gy + frac * gh))
            cv2.line(canvas, (gx, fy), (gx + gw, fy), (34, 39, 48), 1)

        window_sec = 24.0
        t_end = max(window_sec, float(elapsed_sec))
        t_start = t_end - window_sec

        pts = [
            (self._time_to_x(item["t"], t_start, window_sec, gx, gw), self._val_to_y(item[key_name], v_min, v_max, gy, gh))
            for item in counter.timeline
            if t_start <= item["t"] <= t_end
        ]

        if len(pts) >= 2:
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], line_color, max(2, int(round(2.0 * s))), cv2.LINE_AA)

            cx, cy = pts[-1]
            cv2.line(canvas, (cx, gy), (cx, gy + gh), (200, 210, 225), max(1, int(round(1.1 * s))), cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(4, int(round(5.0 * s))), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(2, int(round(3.2 * s))), line_color, -1, cv2.LINE_AA)

    def render(self, height, results, counter, pose_is_set, setup_msg, elapsed_sec=None):
        """Build and return the right-side analytics panel image of shape (height, self.width, 3)."""
        w_panel = self.compute_width(height)
        s = max(0.75, min(1.85, height / 720.0))
        pad = int(12 * s)
        gap = int(10 * s)

        if elapsed_sec is None:
            elapsed_sec = time.perf_counter() - self.start_time

        panel = np.zeros((height, w_panel, 3), dtype=np.uint8)
        panel[:] = (12, 14, 18)

        inner_w = w_panel - 2 * pad
        inner_h = height - 2 * pad

        # Top primary card (~60% of panel height) + Bottom row of 3 joint cards (~40%)
        top_h = max(140, int(inner_h * 0.60))
        bot_h = max(100, inner_h - top_h - gap)

        self._draw_primary_panel(
            panel,
            counter=counter,
            elapsed_sec=elapsed_sec,
            box_x=pad,
            box_y=pad,
            box_w=inner_w,
            box_h=top_h,
            s=s,
        )

        sub_y = pad + top_h + gap
        sub_w = max(80, (inner_w - 2 * gap) // 3)

        # 1. Hip angle
        self._draw_sub_joint_card(
            panel,
            title="Hip angle",
            val=counter.hip_angle,
            key_name="hip",
            line_color=(245, 165, 65),
            counter=counter,
            elapsed_sec=elapsed_sec,
            box_x=pad,
            box_y=sub_y,
            box_w=sub_w,
            box_h=bot_h,
            s=s,
            v_min=40.0,
            v_max=190.0,
        )

        # 2. Torso lean angle (0 deg = upright, 60 deg = heavy forward lean)
        self._draw_sub_joint_card(
            panel,
            title="Torso lean",
            val=counter.torso_angle,
            key_name="torso",
            line_color=(110, 215, 110),
            counter=counter,
            elapsed_sec=elapsed_sec,
            box_x=pad + sub_w + gap,
            box_y=sub_y,
            box_w=sub_w,
            box_h=bot_h,
            s=s,
            v_min=0.0,
            v_max=80.0,
        )

        # 3. Ankle angle
        self._draw_sub_joint_card(
            panel,
            title="Ankle angle",
            val=counter.ankle_angle,
            key_name="ankle",
            line_color=(210, 130, 235),
            counter=counter,
            elapsed_sec=elapsed_sec,
            box_x=pad + 2 * (sub_w + gap),
            box_y=sub_y,
            box_w=inner_w - 2 * (sub_w + gap),
            box_h=bot_h,
            s=s,
            v_min=50.0,
            v_max=150.0,
        )

        return panel
