import math
import mediapipe as mp


class PoseHelper:
    def __init__(self, min_detection_confidence=0.6, min_tracking_confidence=0.6):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_frame(self, frame_bgr):
        """Convert BGR to RGB, run pose estimation, and return results."""
        import cv2

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.pose.process(frame_rgb)
        return results

    def draw_skeleton(self, frame_bgr, results):
        """Draw detected landmarks and connections on the frame."""
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame_bgr,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
            )
        return frame_bgr

    @staticmethod
    def get_landmark_xy(landmarks, landmark_enum, frame_width, frame_height):
        """Return (x_px, y_px, visibility) for a given MediaPipe PoseLandmark."""
        lm = landmarks.landmark[landmark_enum.value]
        return int(lm.x * frame_width), int(lm.y * frame_height), lm.visibility

    @staticmethod
    def calculate_angle(a, b, c):
        """Calculate angle in degrees at vertex b between points a and c."""
        ax, ay = a[0], a[1]
        bx, by = b[0], b[1]
        cx, cy = c[0], c[1]

        angle_rad = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
        angle_deg = abs(math.degrees(angle_rad))
        if angle_deg > 180.0:
            angle_deg = 360.0 - angle_deg
        return angle_deg

    def close(self):
        self.pose.close()
