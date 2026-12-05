import time
import cv2
from pose_utils import PoseHelper


class SquatCounter:
    def __init__(self, down_angle_threshold=95.0, up_angle_threshold=160.0):
        self.down_threshold = down_angle_threshold
        self.up_threshold = up_angle_threshold
        self.reset()

    def reset(self):
        self.reps = 0
        self.stage = "up"  # "up" or "down"
        self.current_angle = None
        self.deepest_angle = None
        self.rep_min_angle = None
        self.rep_start_time = None
        self.last_rep_sec = None
        self.rep_depths = []
        self.feedback = "Stand straight"

    def update(self, frame_bgr, results):
        """Update rep count, depth metrics, timer, and form feedback."""
        if not results.pose_landmarks:
            self.feedback = "Person lost"
            return

        h, w, _ = frame_bgr.shape
        mp_pose = PoseHelper().mp_pose.PoseLandmark

        l_hip = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.LEFT_HIP, w, h)
        l_knee = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.LEFT_KNEE, w, h)
        l_ankle = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.LEFT_ANKLE, w, h)

        r_hip = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.RIGHT_HIP, w, h)
        r_knee = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.RIGHT_KNEE, w, h)
        r_ankle = PoseHelper.get_landmark_xy(results.pose_landmarks, mp_pose.RIGHT_ANKLE, w, h)

        left_vis = min(l_hip[2], l_knee[2], l_ankle[2])
        right_vis = min(r_hip[2], r_knee[2], r_ankle[2])

        if left_vis >= right_vis:
            hip, knee, ankle = l_hip, l_knee, l_ankle
        else:
            hip, knee, ankle = r_hip, r_knee, r_ankle

        angle = PoseHelper.calculate_angle(hip, knee, ankle)
        self.current_angle = angle

        if self.deepest_angle is None or angle < self.deepest_angle:
            self.deepest_angle = angle

        now = time.perf_counter()

        # Start rep timer when descending from standing
        if self.stage == "up" and angle < self.up_threshold - 10.0:
            if self.rep_start_time is None:
                self.rep_start_time = now
                self.rep_min_angle = angle
            elif self.rep_min_angle is None or angle < self.rep_min_angle:
                self.rep_min_angle = angle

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
            if self.rep_start_time is not None:
                self.last_rep_sec = round(now - self.rep_start_time, 2)
            self.rep_depths.append(round(self.rep_min_angle if self.rep_min_angle is not None else angle, 1))
            self.rep_start_time = None
            self.rep_min_angle = None
            self.feedback = "Rep counted!"
        elif self.stage == "up":
            self.feedback = "Lower your hips"
        else:
            if self.rep_min_angle is None or angle < self.rep_min_angle:
                self.rep_min_angle = angle
            self.feedback = "Keep pushing up"

        # Draw live knee angle on main video frame
        cv2.putText(
            frame_bgr,
            f"{int(angle)} deg",
            (knee[0] + 10, knee[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
        )
