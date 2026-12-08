import argparse
import ctypes
import os
import sys
import time
import cv2
from dashboard import AnalyticsDashboard
from pose_setup import PoseCalibrator
from pose_utils import PoseHelper
from squat_counter import SquatCounter

DEFAULT_SOURCE = "squat_test1.mp4"
DEFAULT_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output.mp4")
WINDOW_NAME = "Squat Counter & Live Analytics"


def parse_source(raw_source):
    """Convert numeric strings (like '0') into webcam indices, otherwise return path."""
    try:
        return int(raw_source)
    except ValueError:
        return raw_source


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time Squat Counter & Biomechanics Dashboard")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Video file path or webcam index (e.g., 0)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output annotated video path")
    parser.add_argument("--no-record", action="store_true", help="Disable writing output video file")
    parser.add_argument(
        "--max-record-height",
        type=int,
        default=1080,
        help="Max pixel height for output frame (0 = native resolution)",
    )
    parser.add_argument("--down-angle", type=float, default=95.0, help="Knee angle threshold for squat bottom")
    parser.add_argument("--up-angle", type=float, default=160.0, help="Knee angle threshold for standing top")
    parser.add_argument("--hold-frames", type=int, default=10, help="Frames required to hold starting pose")
    return parser.parse_args()


def fit_max_height(frame_bgr, max_height):
    """Downscale frame if taller than max_height while preserving aspect ratio."""
    if max_height <= 0:
        return frame_bgr
    h, w, _ = frame_bgr.shape
    if h <= max_height:
        return frame_bgr
    scale = max_height / float(h)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    new_w -= new_w % 2
    new_h -= new_h % 2
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def create_video_writer(output_path, fps, frame_size):
    """Create a playable VideoWriter using reliable fallback codecs."""
    root, ext = os.path.splitext(output_path)
    ext_lower = ext.lower()

    if ext_lower == ".avi":
        candidates = [
            (output_path, "MJPG"),
            (output_path, "XVID"),
        ]
    else:
        candidates = [
            (f"{root}.avi", "MJPG"),
            (f"{root}.avi", "XVID"),
            (output_path, "mp4v"),
        ]

    for path_candidate, fourcc_str in candidates:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(path_candidate, fourcc, fps, frame_size)
        if writer.isOpened():
            return writer, path_candidate, fourcc_str
        writer.release()

    raise RuntimeError(f"Could not open VideoWriter for: {output_path}")


def get_screen_size():
    """Return (screen_width, screen_height) with a safe cross-platform fallback."""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            pass
    return 1920, 1080


def fit_to_screen(frame_w, frame_h, max_ratio=0.92):
    """Calculate window (width, height) keeping full aspect ratio inside screen bounds."""
    screen_w, screen_h = get_screen_size()
    target_w = int(screen_w * max_ratio)
    target_h = int(screen_h * max_ratio)

    scale = min(target_w / max(1, frame_w), target_h / max(1, frame_h))
    return max(320, int(frame_w * scale)), max(240, int(frame_h * scale))


def draw_hud_badge(frame_bgr, lines, accent_color=(0, 220, 255)):
    """Draw a sleek floating HUD pill in the top-left corner of the video feed."""
    h, w, _ = frame_bgr.shape
    s = max(0.75, min(1.6, h / 720.0))
    pad_x = int(14 * s)
    pad_y = int(10 * s)
    line_gap = int(26 * s)

    f_main = 0.64 * s
    f_sub = 0.48 * s
    t_main = max(2, int(round(1.8 * s)))
    t_sub = max(1, int(round(1.2 * s)))

    sizes = []
    for idx, text in enumerate(lines):
        fs = f_main if idx == 0 else f_sub
        ft = t_main if idx == 0 else t_sub
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        sizes.append((tw, th, fs, ft))

    box_w = min(w - 24, max((sz[0] for sz in sizes), default=120) + 2 * pad_x + 8)
    box_h = pad_y * 2 + (len(lines) - 1) * line_gap + (sizes[0][1] if sizes else 20)
    x0, y0 = int(14 * s), int(14 * s)

    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.78, frame_bgr, 0.22, 0, frame_bgr)
    cv2.rectangle(frame_bgr, (x0, y0), (x0 + box_w, y0 + box_h), accent_color, max(1, int(round(1.5 * s))))

    cur_y = y0 + pad_y + (sizes[0][1] if sizes else 18)
    for idx, (text, (_, _, fs, ft)) in enumerate(zip(lines, sizes)):
        col = (255, 255, 255) if idx == 0 else (195, 210, 230)
        cv2.putText(frame_bgr, text, (x0 + pad_x, cur_y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, ft, cv2.LINE_AA)
        cur_y += line_gap


def main():
    args = parse_args()
    video_source = parse_source(args.source)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_source}")

    is_webcam = isinstance(video_source, int)
    delay_ms = 1 if is_webcam else 25

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 25.0

    helper = PoseHelper(min_detection_confidence=0.6, min_tracking_confidence=0.6)
    calibrator = PoseCalibrator(required_hold_frames=args.hold_frames)
    counter = SquatCounter(
        down_angle_threshold=args.down_angle,
        up_angle_threshold=args.up_angle,
    )
    dashboard = AnalyticsDashboard(width=None)

    writer = None
    actual_output_path = None
    actual_codec = None
    window_configured = False
    is_fullscreen = False
    win_w, win_h = 1280, 720
    pose_is_set = False
    status_msg = "Initializing..."

    session_start = time.perf_counter()
    dashboard.start_time = session_start

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if is_webcam:
                frame = cv2.flip(frame, 1)

            elapsed_sec = time.perf_counter() - session_start
            h, w, _ = frame.shape
            results = helper.process_frame(frame)
            helper.draw_skeleton(frame, results)

            if not pose_is_set:
                pose_is_set, status_msg, color = calibrator.evaluate_setup(frame, results)
                draw_hud_badge(
                    frame,
                    [f"SETUP: {status_msg}", "[f] Fullscreen   [q] Quit"],
                    accent_color=color,
                )
            else:
                counter.update(frame, results, elapsed_sec=elapsed_sec)
                if counter.last_joint_triad is not None and counter.current_angle is not None:
                    hip, knee, ankle = counter.last_joint_triad
                    helper.draw_squat_focus(
                        frame, hip, knee, ankle, counter.current_angle, counter.is_deep
                    )
                badge_col = (70, 255, 150) if counter.stage == "up" else (0, 195, 255)
                draw_hud_badge(
                    frame,
                    [
                        f"REPS: {counter.reps}   |   {counter.stage.upper()}",
                        f"{counter.feedback}  •  [r] Reset  [c] Calibrate  [f] Full  [q] Quit",
                    ],
                    accent_color=badge_col,
                )

            panel = dashboard.render(h, results, counter, pose_is_set, status_msg, elapsed_sec=elapsed_sec)
            combined = cv2.hconcat([frame, panel])
            final_frame = fit_max_height(combined, args.max_record_height)
            fin_h, fin_w, _ = final_frame.shape

            if not args.no_record:
                if writer is None:
                    writer, actual_output_path, actual_codec = create_video_writer(
                        args.output, fps, (fin_w, fin_h)
                    )
                writer.write(final_frame)

            if not window_configured:
                win_w, win_h = fit_to_screen(fin_w, fin_h, max_ratio=0.92)
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
                window_configured = True

            cv2.imshow(WINDOW_NAME, final_frame)
            key = cv2.waitKey(delay_ms) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                counter.reset()
                session_start = time.perf_counter()
                dashboard.start_time = session_start
            elif key == ord("c"):
                pose_is_set = False
                calibrator.reset()
                counter.reset()
                session_start = time.perf_counter()
                dashboard.start_time = session_start
            elif key == ord("f"):
                is_fullscreen = not is_fullscreen
                mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)
                if not is_fullscreen:
                    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)

    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
        helper.close()
        if not args.no_record and actual_output_path:
            print(f"Saved output video to: {actual_output_path} (codec: {actual_codec})")
        print(f"Session complete — Total Reps: {counter.reps}")


if __name__ == "__main__":
    main()
