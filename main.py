import cv2
from pose_setup import PoseCalibrator
from pose_utils import PoseHelper
from squat_counter import SquatCounter

# Change to 0 to use your live webcam instead of a video file
VIDEO_SOURCE = "squat_test.mp4"


def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    is_webcam = isinstance(VIDEO_SOURCE, int)
    delay_ms = 1 if is_webcam else 25

    helper = PoseHelper(min_detection_confidence=0.6, min_tracking_confidence=0.6)
    calibrator = PoseCalibrator(required_hold_frames=10)
    counter = SquatCounter(down_angle_threshold=95.0, up_angle_threshold=160.0)

    pose_is_set = False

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

            cv2.rectangle(frame, (0, 0), (w, 85), (25, 25, 25), -1)

            if not pose_is_set:
                pose_is_set, status_msg, color = calibrator.evaluate_setup(frame, results)
                cv2.putText(
                    frame,
                    f"SETUP: {status_msg}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )
                cv2.putText(
                    frame,
                    "Keys: [q] Quit",
                    (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (200, 200, 200),
                    1,
                )
            else:
                counter.update(frame, results)
                cv2.putText(
                    frame,
                    f"REPS: {counter.reps}   STAGE: {counter.stage.upper()}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Coach: {counter.feedback}  |  [r] Reset  [c] Recalibrate  [q] Quit",
                    (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 230, 230),
                    1,
                )

            cv2.imshow("Squat Counter & Pose Setup", frame)
            key = cv2.waitKey(delay_ms) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                counter.reset()
            elif key == ord("c"):
                pose_is_set = False
                calibrator.hold_counter = 0
                counter.reset()

    finally:
        cap.release()
        cv2.destroyAllWindows()
        helper.close()


if __name__ == "__main__":
    main()