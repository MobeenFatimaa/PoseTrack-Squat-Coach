import cv2
from pose_utils import PoseHelper


class PoseCalibrator:
    def __init__(self, required_hold_frames=20):
        self.required_hold_frames = required_hold_frames
        self.hold_counter = 0

    def evaluate_setup(self, frame_bgr, results):
        """
        Return (is_ready: bool, status_msg: str, color_bgr: tuple).
        Checks visibility of shoulder, hip, knee, and ankle and starting standing angle.
        """
        if not results.pose_landmarks:
            self.hold_counter = 0
            return False, "No person detected. Step into camera view.", (0, 0, 255)

        h, w, _ = frame_bgr.shape
        mp_pose = PoseHelper().mp_pose.PoseLandmark

        # Use left side by default; fall back to right side if left visibility is low
        l_sh = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.LEFT_SHOULDER, w, h)
        l_hip = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.LEFT_HIP, w, h)
        l_knee = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.LEFT_KNEE, w, h)
        l_ankle = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.LEFT_ANKLE, w, h)

        r_sh = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.RIGHT_SHOULDER, w, h)
        r_hip = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.RIGHT_HIP, w, h)
        r_knee = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.RIGHT_KNEE, w, h)
        r_ankle = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.RIGHT_ANKLE, w, h)

        left_vis = min(l_sh[2], l_hip[2], l_knee[2], l_ankle[2])
        right_vis = min(r_sh[2], r_hip[2], r_knee[2], r_ankle[2])

        if left_vis >= right_vis:
            sh, hip, knee, ankle, vis = l_sh, l_hip, l_knee, l_ankle, left_vis
        else:
            sh, hip, knee, ankle, vis = r_sh, r_hip, r_knee, r_ankle, right_vis

        if vis < 0.6:
            self.hold_counter = 0
            return False, "Step back so head-to-ankle are visible.", (0, 165, 255)

        # Ensure landmarks aren't clipped at top/bottom frame edges
        margin = 20
        for pt in (sh, hip, knee, ankle):
            if pt[1] < margin or pt[1] > h - margin:
                self.hold_counter = 0
                return False, "Adjust camera angle: full body must fit in frame.", (0, 165, 255)

        knee_angle = PoseHelper.calculate_angle(hip, knee, ankle)
        if knee_angle < 155.0:
            self.hold_counter = 0
            return False, f"Stand tall to set starting pose (Knee: {int(knee_angle)} deg).", (0, 165, 255)

        self.hold_counter += 1
        if self.hold_counter < self.required_hold_frames:
            pct = int((self.hold_counter / self.required_hold_frames) * 100)
            return False, f"Hold starting pose... {pct}%", (0, 255, 255)

        return True, "Pose set! Start squatting.", (0, 255, 0)