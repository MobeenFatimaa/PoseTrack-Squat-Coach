import argparse
import ctypes
import os
import sys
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
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output annotated MP4 path")
    parser.add_argument("--no-record", action="store_true", help="Disable writing output video file")
    parser.add_argument("--down-angle", type=float, default=95.0, help="Knee angle threshold for squat bottom")
    parser.add_argument("--up-angle", type=float, default=160.0, help="Knee angle threshold for standing top")
    parser.add_argument("--hold-frames", type=int, default=10, help="Frames required to hold starting pose")
    return parser.parse_args()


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
    # width=None lets AnalyticsDashboard scale proportionally with video height
    dashboard = AnalyticsDashboard(width=None)

    writer = None
    window_configured = False
    is_fullscreen = False
    win_w, win_h = 1280, 720
    pose_is_set = False
    status_msg = "Initializing..."

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if is_webcam:
                frame = cv2.flip(frame, 1)

            h, w, _ = frame.shape
            results = helper.process_frame(frame)
            helper.draw_skeleton(frame, results)

            # Balanced banner sizing for both HD and widescreen videos
            banner_scale = max(0.65, min(1.35, h / 650.0))
            banner_h = int(84 * banner_scale)
            cv2.rectangle(frame, (0, 0), (w, banner_h), (25, 25, 25), -1)

            main_thick = max(2, int(round(2.0 * banner_scale)))
            sub_thick = max(1, int(round(1.3 * banner_scale)))

            if not pose_is_set:
                pose_is_set, status_msg, color = calibrator.evaluate_setup(frame, results)
                cv2.putText(
                    frame,
                    f"SETUP: {status_msg}",
                    (18, int(34 * banner_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.82 * banner_scale,
                    color,
                    main_thick,
                )
                cv2.putText(
                    frame,
                    "Keys: [f] Fullscreen  [q] Quit",
                    (18, int(66 * banner_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58 * banner_scale,
                    (200, 200, 200),
                    sub_thick,
                )
            else:
                counter.update(frame, results)
                cv2.putText(
                    frame,
                    f"REPS: {counter.reps}   STAGE: {counter.stage.upper()}",
                    (18, int(34 * banner_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.88 * banner_scale,
                    (0, 255, 0),
                    main_thick,
                )
                cv2.putText(
                    frame,
                    f"Coach: {counter.feedback}  |  [r] Reset  [c] Recalibrate  [f] Fullscreen  [q] Quit",
                    (18, int(66 * banner_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58 * banner_scale,
                    (230, 230, 230),
                    sub_thick,
                )

            panel = dashboard.render(h, results, counter, pose_is_set, status_msg)
            combined = cv2.hconcat([frame, panel])
            comb_h, comb_w, _ = combined.shape

            if not args.no_record:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.output, fourcc, fps, (comb_w, comb_h))
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open VideoWriter for: {args.output}")
                writer.write(combined)

            if not window_configured:
                win_w, win_h = fit_to_screen(comb_w, comb_h, max_ratio=0.92)
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
                window_configured = True

            cv2.imshow(WINDOW_NAME, combined)
            key = cv2.waitKey(delay_ms) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                counter.reset()
                dashboard.reset_timer()
            elif key == ord("c"):
                pose_is_set = False
                calibrator.reset()
                counter.reset()
                dashboard.reset_timer()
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
        if not args.no_record and writer is not None:
            print(f"Saved output video to: {args.output}")
        print(f"Session complete — Total Reps: {counter.reps}")


if __name__ == "__main__":
    main()
