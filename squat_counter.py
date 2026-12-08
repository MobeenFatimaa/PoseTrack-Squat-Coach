import time
import cv2
import mediapipe as mp
from pose_utils import PoseHelper

POSE_LANDMARK = mp.solutions.pose.PoseLandmark


class SquatCounter:
    """Tracks squat repetitions, smoothed knee angles, rep duration, and depth metrics."""

    def __init__(
        self,
        down_angle_threshold=95.0,
        up_angle_threshold=160.0,
        smoothing_alpha=0.35,
    ):
        self.down_threshold = float(down_angle_threshold)
        self.up_threshold = float(up_angle_threshold)
        self.smoothing_alpha = float(smoothing_alpha)
        self.reset()

    def reset(self):
        self.reps = 0
        self.stage = "up"  # "up" or "down"
        self.raw_angle = None
        self.current_angle = None
        self.deepest_angle = None
        self.rep_min_angle = None
        self.rep_start_time = None
        self.last_rep_sec = None
        self.rep_depths = []
        self.rep_history = []
        self.feedback = "Stand straight"

    def _smooth_angle(self, new_angle):
        if self.current_angle is None:
            return new_angle
        return (self.smoothing_alpha * new_angle) + ((1.0 - self.smoothing_alpha) * self.current_angle)

    def _select_leg_landmarks(self, landmarks, w, h):
        l_hip = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_HIP, w, h)
        l_knee = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_KNEE, w, h)
        l_ankle = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_ANKLE, w, h)

        r_hip = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_HIP, w, h)
        r_knee = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_KNEE, w, h)
        r_ankle = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_ANKLE, w, h)

        left_vis = min(l_hip[2], l_knee[2], l_ankle[2])
        right_vis = min(r_hip[2], r_knee[2], r_ankle[2])

        if left_vis >= right_vis:
            return l_hip, l_knee, l_ankle
        return r_hip, r_knee, r_ankle

    def update(self, frame_bgr, results):
        """Update rep count, depth metrics, timer, and form feedback."""
        if not results or not results.pose_landmarks:
            self.feedback = "Person lost"
            return

        h, w, _ = frame_bgr.shape
        hip, knee, ankle = self._select_leg_landmarks(results.pose_landmarks, w, h)

        raw_angle = PoseHelper.calculate_angle(hip, knee, ankle)
        self.raw_angle = raw_angle
        angle = self._smooth_angle(raw_angle)
        self.current_angle = angle

        if self.deepest_angle is None or angle < self.deepest_angle:
            self.deepest_angle = angle

        now = time.perf_counter()

        # Begin tracking a candidate rep when descending below near-standing angle
        if self.stage == "up" and angle < self.up_threshold - 10.0:
            if self.rep_start_time is None:
                self.rep_start_time = now
                self.rep_min_angle = angle
            elif self.rep_min_angle is None or angle < self.rep_min_angle:
                self.rep_min_angle = angle
        elif self.stage == "up" and angle >= self.up_threshold and self.rep_start_time is not None:
            # Returned to standing without reaching squat depth: clear incomplete attempt
            self.rep_start_time = None
            self.rep_min_angle = None

        # State transitions
        if angle <= self.down_threshold:
            if self.rep_start_time is None:
                self.rep_start_time = now
            if self.rep_min_angle is None or angle < self.rep_min_angle:
                self.rep_min_angle = angle
            self.stage = "down"
            self.feedback = "Good depth! Push up"
        elif angle >= self.up_threshold and self.stage == "down":
            self.stage = "up"
            self.reps += 1
            duration_sec = round(now - self.rep_start_time, 2) if self.rep_start_time is not None else None
            depth_deg = round(self.rep_min_angle if self.rep_min_angle is not None else angle, 1)

            self.last_rep_sec = duration_sec
            self.rep_depths.append(depth_deg)
            self.rep_history.append({
                "rep": self.reps,
                "duration_sec": duration_sec,
                "min_knee_angle_deg": depth_deg,
            })

            self.rep_start_time = None
            self.rep_min_angle = None
            self.feedback = "Rep counted!"
        elif self.stage == "up":
            self.feedback = "Lower your hips"
        else:
            if self.rep_min_angle is None or angle < self.rep_min_angle:
                self.rep_min_angle = angle
            self.feedback = "Keep pushing up"

        cv2.putText(
            frame_bgr,
            f"{int(angle)} deg",
            (knee[0] + 10, knee[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
        )
