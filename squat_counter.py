from collections import deque
import math
import time
import mediapipe as mp
from pose_utils import PoseHelper

POSE_LANDMARK = mp.solutions.pose.PoseLandmark


class SquatCounter:
    """Tracks squat reps, smoothed joint angles, rep markers, and session timeline."""

    def __init__(
        self,
        down_angle_threshold=95.0,
        up_angle_threshold=160.0,
        smoothing_alpha=0.35,
        history_len=450,
    ):
        self.down_threshold = float(down_angle_threshold)
        self.up_threshold = float(up_angle_threshold)
        self.smoothing_alpha = float(smoothing_alpha)
        self.history_len = int(history_len)
        self.reset()

    def reset(self):
        self.reps = 0
        self.stage = "up"  # "up" or "down"
        self.raw_angle = None
        self.current_angle = None
        self.hip_angle = None
        self.torso_angle = None
        self.ankle_angle = None
        self.deepest_angle = None
        self.rep_min_angle = None
        self.rep_start_time = None
        self.rep_start_sec = None
        self.last_rep_sec = None
        self.rep_depths = []
        self.rep_history = []
        # Each entry: {"t": elapsed_sec, "knee": float, "hip": float, "torso": float, "ankle": float}
        self.timeline = deque(maxlen=self.history_len)
        # Each marker: {"label": "1" | "x", "start_t": float, "end_t": float, "min_t": float, "min_deg": float}
        self.rep_markers = []
        self._active_attempt = None
        self.last_joint_triad = None
        self.is_deep = False
        self.feedback = "Stand straight"

    def _smooth(self, prev_val, new_val):
        if new_val is None:
            return prev_val
        if prev_val is None:
            return new_val
        return (self.smoothing_alpha * new_val) + ((1.0 - self.smoothing_alpha) * prev_val)

    @staticmethod
    def _torso_vertical_angle(shoulder, hip):
        """Angle in degrees of the hip->shoulder segment relative to vertical upward (0 deg = upright)."""
        dx = shoulder[0] - hip[0]
        dy = shoulder[1] - hip[1]  # negative y is upward in image coordinates
        # Angle from upward vertical vector (0, -1)
        dot = -dy
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return 0.0
        cos_theta = max(-1.0, min(1.0, dot / norm))
        return math.degrees(math.acos(cos_theta))

    def _select_side_landmarks(self, landmarks, w, h):
        l_sh = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_SHOULDER, w, h)
        l_hip = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_HIP, w, h)
        l_knee = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_KNEE, w, h)
        l_ankle = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_ANKLE, w, h)
        l_foot = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_FOOT_INDEX, w, h)

        r_sh = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_SHOULDER, w, h)
        r_hip = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_HIP, w, h)
        r_knee = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_KNEE, w, h)
        r_ankle = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_ANKLE, w, h)
        r_foot = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_FOOT_INDEX, w, h)

        left_vis = min(l_hip[2], l_knee[2], l_ankle[2])
        right_vis = min(r_hip[2], r_knee[2], r_ankle[2])

        if left_vis >= right_vis:
            return l_sh, l_hip, l_knee, l_ankle, l_foot
        return r_sh, r_hip, r_knee, r_ankle, r_foot

    def update(self, frame_bgr, results, elapsed_sec=0.0):
        """Update rep count, joint angles, rep markers, and coaching feedback."""
        if not results or not results.pose_landmarks:
            self.feedback = "Person lost"
            self.last_joint_triad = None
            return

        h, w, _ = frame_bgr.shape
        sh, hip, knee, ankle, foot = self._select_side_landmarks(results.pose_landmarks, w, h)
        self.last_joint_triad = (hip, knee, ankle)

        raw_knee = PoseHelper.calculate_angle(hip, knee, ankle)
        raw_hip = PoseHelper.calculate_angle(sh, hip, knee)
        raw_torso = self._torso_vertical_angle(sh, hip)
        raw_ankle = PoseHelper.calculate_angle(knee, ankle, foot)

        self.raw_angle = raw_knee
        knee_deg = self._smooth(self.current_angle, raw_knee)
        hip_deg = self._smooth(self.hip_angle, raw_hip)
        torso_deg = self._smooth(self.torso_angle, raw_torso)
        ankle_deg = self._smooth(self.ankle_angle, raw_ankle)

        self.current_angle = knee_deg
        self.hip_angle = hip_deg
        self.torso_angle = torso_deg
        self.ankle_angle = ankle_deg
        self.is_deep = knee_deg <= self.down_threshold

        self.timeline.append({
            "t": float(elapsed_sec),
            "knee": float(knee_deg),
            "hip": float(hip_deg),
            "torso": float(torso_deg),
            "ankle": float(ankle_deg),
        })

        if self.deepest_angle is None or knee_deg < self.deepest_angle:
            self.deepest_angle = knee_deg

        now = time.perf_counter()

        # Track candidate descent attempt
        if self.stage == "up" and knee_deg < self.up_threshold - 10.0:
            if self.rep_start_time is None:
                self.rep_start_time = now
                self.rep_start_sec = float(elapsed_sec)
                self.rep_min_angle = knee_deg
                self._active_attempt = {
                    "start_t": float(elapsed_sec),
                    "min_t": float(elapsed_sec),
                    "min_deg": float(knee_deg),
                }
            else:
                if self.rep_min_angle is None or knee_deg < self.rep_min_angle:
                    self.rep_min_angle = knee_deg
                if self._active_attempt is not None and knee_deg < self._active_attempt["min_deg"]:
                    self._active_attempt["min_deg"] = float(knee_deg)
                    self._active_attempt["min_t"] = float(elapsed_sec)
        elif self.stage == "up" and knee_deg >= self.up_threshold and self.rep_start_time is not None:
            # Shallow / incomplete attempt that returned upright without hitting down_threshold
            if self._active_attempt is not None:
                self.rep_markers.append({
                    "label": "x",
                    "start_t": self._active_attempt["start_t"],
                    "end_t": float(elapsed_sec),
                    "min_t": self._active_attempt["min_t"],
                    "min_deg": self._active_attempt["min_deg"],
                })
            self._active_attempt = None
            self.rep_start_time = None
            self.rep_start_sec = None
            self.rep_min_angle = None

        # State transitions
        if knee_deg <= self.down_threshold:
            if self.rep_start_time is None:
                self.rep_start_time = now
                self.rep_start_sec = float(elapsed_sec)
            if self._active_attempt is None:
                self._active_attempt = {
                    "start_t": float(elapsed_sec),
                    "min_t": float(elapsed_sec),
                    "min_deg": float(knee_deg),
                }
            if self.rep_min_angle is None or knee_deg < self.rep_min_angle:
                self.rep_min_angle = knee_deg
            if self._active_attempt is not None and knee_deg < self._active_attempt["min_deg"]:
                self._active_attempt["min_deg"] = float(knee_deg)
                self._active_attempt["min_t"] = float(elapsed_sec)
            self.stage = "down"
            self.feedback = "Good depth! Push up"
        elif knee_deg >= self.up_threshold and self.stage == "down":
            self.stage = "up"
            self.reps += 1
            duration_sec = round(now - self.rep_start_time, 2) if self.rep_start_time is not None else None
            depth_deg = round(self.rep_min_angle if self.rep_min_angle is not None else knee_deg, 1)

            self.last_rep_sec = duration_sec
            self.rep_depths.append(depth_deg)
            self.rep_history.append({
                "rep": self.reps,
                "duration_sec": duration_sec,
                "min_knee_angle_deg": depth_deg,
            })

            start_t = self._active_attempt["start_t"] if self._active_attempt else float(elapsed_sec)
            min_t = self._active_attempt["min_t"] if self._active_attempt else float(elapsed_sec)
            self.rep_markers.append({
                "label": str(self.reps),
                "start_t": start_t,
                "end_t": float(elapsed_sec),
                "min_t": min_t,
                "min_deg": float(depth_deg),
            })

            self._active_attempt = None
            self.rep_start_time = None
            self.rep_start_sec = None
            self.rep_min_angle = None
            self.feedback = "Rep counted!"
        elif self.stage == "up":
            self.feedback = "Lower your hips"
        else:
            if self.rep_min_angle is None or knee_deg < self.rep_min_angle:
                self.rep_min_angle = knee_deg
            if self._active_attempt is not None and knee_deg < self._active_attempt["min_deg"]:
                self._active_attempt["min_deg"] = float(knee_deg)
                self._active_attempt["min_t"] = float(elapsed_sec)
            self.feedback = "Keep pushing up"
