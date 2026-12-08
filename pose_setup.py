import mediapipe as mp
from pose_utils import PoseHelper

POSE_LANDMARK = mp.solutions.pose.PoseLandmark


class PoseCalibrator:
    """Validates body visibility, framing, and starting standing posture before counting."""

    def __init__(self, required_hold_frames=20, min_visibility=0.6, min_standing_angle=155.0):
        self.required_hold_frames = max(1, int(required_hold_frames))
        self.min_visibility = float(min_visibility)
        self.min_standing_angle = float(min_standing_angle)
        self.hold_counter = 0

    def reset(self):
        self.hold_counter = 0

    def _select_best_side(self, landmarks, w, h):
        l_sh = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_SHOULDER, w, h)
        l_hip = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_HIP, w, h)
        l_knee = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_KNEE, w, h)
        l_ankle = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.LEFT_ANKLE, w, h)

        r_sh = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_SHOULDER, w, h)
        r_hip = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_HIP, w, h)
        r_knee = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_KNEE, w, h)
        r_ankle = PoseHelper.get_landmark_xy(landmarks, POSE_LANDMARK.RIGHT_ANKLE, w, h)

        left_vis = min(l_sh[2], l_hip[2], l_knee[2], l_ankle[2])
        right_vis = min(r_sh[2], r_hip[2], r_knee[2], r_ankle[2])

        if left_vis >= right_vis:
            return l_sh, l_hip, l_knee, l_ankle, left_vis
        return r_sh, r_hip, r_knee, r_ankle, right_vis

    def evaluate_setup(self, frame_bgr, results):
        """
        Evaluate whether the user is framed properly and holding a standing starting pose.
        Returns (is_ready: bool, status_msg: str, color_bgr: tuple).
        """
        if not results or not results.pose_landmarks:
            self.reset()
            return False, "No person detected. Step into camera view.", (0, 0, 255)

        h, w, _ = frame_bgr.shape
        sh, hip, knee, ankle, vis = self._select_best_side(results.pose_landmarks, w, h)

        if vis < self.min_visibility:
            self.reset()
            return False, "Step back so shoulder-to-ankle are visible.", (0, 165, 255)

        margin = max(16, int(0.03 * h))
        for pt in (sh, hip, knee, ankle):
            if pt[1] < margin or pt[1] > h - margin:
                self.reset()
                return False, "Adjust camera angle: full body must fit in frame.", (0, 165, 255)

        knee_angle = PoseHelper.calculate_angle(hip, knee, ankle)
        if knee_angle < self.min_standing_angle:
            self.reset()
            return False, f"Stand tall to set starting pose (Knee: {int(knee_angle)} deg).", (0, 165, 255)

        self.hold_counter += 1
        if self.hold_counter < self.required_hold_frames:
            pct = int((self.hold_counter / self.required_hold_frames) * 100)
            return False, f"Hold starting pose... {pct}%", (0, 255, 255)

        return True, "Pose set! Start squatting.", (0, 255, 0)
