import ctypes
import os
import cv2
from dashboard import AnalyticsDashboard
from pose_setup import PoseCalibrator
from pose_utils import PoseHelper
from squat_counter import SquatCounter

# Change to 0 to use your live webcam instead of a video file
VIDEO_SOURCE = "squat_test1.mp4"
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output.mp4")
WINDOW_NAME = "Squat Counter & Live Analytics"


def get_screen_size():
    """Return (screen_width, screen_height) on Windows."""
    user32 = ctypes.windll.user32
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def fit_to_screen(frame_w, frame_h, max_ratio=0.92):
    """Calculate window (width, height) keeping full aspect ratio inside screen bounds."""
    screen_w, screen_h = get_screen_size()
    target_w = int(screen_w * max_ratio)
    target_h = int(screen_h * max_ratio)

    scale = min(target_w / frame_w, target_h / frame_h)
    return max(320, int(frame_w * scale)), max(240, int(frame_h * scale))


def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    is_webcam = isinstance(VIDEO_SOURCE, int)
    delay_ms = 1 if is_webcam else 25

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 25.0

    helper = PoseHelper(min_detection_confidence=0.6, min_tracking_confidence=0.6)
    calibrator = PoseCalibrator(required_hold_frames=10)
    counter = SquatCounter(down_angle_threshold=95.0, up_angle_threshold=160.0)
    dashboard = AnalyticsDashboard(width=420)

    writer = None
    window_configured = False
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

            # Top banner on main video frame
            font_scale = max(0.55, w / 1200.0)
            banner_h = int(88 * font_scale)
            cv2.rectangle(frame, (0, 0), (w, banner_h), (25, 25, 25), -1)

            if not pose_is_set:
                pose_is_set, status_msg, color = calibrator.evaluate_setup(frame, results)
                cv2.putText(
                    frame,
                    f"SETUP: {status_msg}",
                    (18, int(36 * font_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color,
                    2,
                )
                cv2.putText(
                    frame,
                    "Keys: [f] Fullscreen  [q] Quit",
                    (18, int(70 * font_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 0.72,
                    (200, 200, 200),
                    1,
                )
            else:
                counter.update(frame, results)
                cv2.putText(
                    frame,
                    f"REPS: {counter.reps}   STAGE: {counter.stage.upper()}",
                    (18, int(36 * font_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 1.0,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Coach: {counter.feedback}  |  [r] Reset  [c] Recalibrate  [f] Fullscreen  [q] Quit",
                    (18, int(70 * font_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 0.72,
                    (230, 230, 230),
                    1,
                )

            # Build right-side dashboard and combine side-by-side
            panel = dashboard.render(h, results, counter, pose_is_set, status_msg)
            combined = cv2.hconcat([frame, panel])
            comb_h, comb_w, _ = combined.shape

            # Initialize output.mp4 writer once combined frame size is known
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (comb_w, comb_h))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open VideoWriter for: {OUTPUT_PATH}")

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
                calibrator.hold_counter = 0
                counter.reset()
                dashboard.reset_timer()
            elif key == ord("f"):
                current_mode = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
                if current_mode == cv2.WINDOW_FULLSCREEN:
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
                else:
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
        helper.close()
        print(f"Saved output video to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
