import math
import cv2
import mediapipe as mp

POSE_LANDMARK = mp.solutions.pose.PoseLandmark

# Color-coded anatomical segments (BGR)
UPPER_LIMB_CONNECTIONS = [
    ((11, 13), (255, 190, 50)),   # Left shoulder -> elbow (warm gold/cyan)
    ((13, 15), (255, 150, 40)),   # Left elbow -> wrist
    ((12, 14), (255, 190, 50)),   # Right shoulder -> elbow
    ((14, 16), (255, 150, 40)),   # Right elbow -> wrist
]

TORSO_CONNECTIONS = [
    ((11, 12), (255, 110, 180)),  # Shoulders (magenta-violet)
    ((23, 24), (255, 110, 180)),  # Hips
    ((11, 23), (0, 220, 255)),    # Left torso (bright cyan)
    ((12, 24), (0, 220, 255)),    # Right torso (bright cyan)
]

LEG_CONNECTIONS = [
    ((23, 25), (80, 255, 140)),   # Left thigh (neon mint/green)
    ((25, 27), (40, 220, 110)),   # Left shin
    ((27, 29), (40, 220, 110)),   # Left heel
    ((27, 31), (40, 220, 110)),   # Left foot index
    ((29, 31), (40, 220, 110)),
    ((24, 26), (80, 255, 140)),   # Right thigh
    ((26, 28), (40, 220, 110)),   # Right shin
    ((28, 30), (40, 220, 110)),   # Right heel
    ((28, 32), (40, 220, 110)),   # Right foot index
    ((30, 32), (40, 220, 110)),
]

KEY_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


class PoseHelper:
    """Wrapper around MediaPipe Pose with stylized biomechanical visualizations."""

    def __init__(self, min_detection_confidence=0.6, min_tracking_confidence=0.6):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_frame(self, frame_bgr):
        """Convert BGR to RGB, run pose estimation, and return MediaPipe results."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        return self.pose.process(frame_rgb)

    def _draw_styled_line(self, canvas, p1, p2, color, thickness, glow=True):
        if glow:
            overlay = canvas.copy()
            cv2.line(overlay, p1, p2, color, thickness + 5, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)
        cv2.line(canvas, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    def draw_skeleton(self, frame_bgr, results):
        """Draw an attractive color-coded skeleton with glowing joints."""
        if not results or not results.pose_landmarks:
            return frame_bgr

        h, w, _ = frame_bgr.shape
        scale = max(0.8, min(2.2, h / 720.0))
        bone_thick = max(2, int(round(3.2 * scale)))
        joint_r = max(4, int(round(5.5 * scale)))

        lms = results.pose_landmarks.landmark
        pts = {}
        for idx, lm in enumerate(lms):
            if lm.visibility > 0.45:
                pts[idx] = (int(lm.x * w), int(lm.y * h))

        for group in (UPPER_LIMB_CONNECTIONS, TORSO_CONNECTIONS, LEG_CONNECTIONS):
            for (a_idx, b_idx), color in group:
                if a_idx in pts and b_idx in pts:
                    self._draw_styled_line(frame_bgr, pts[a_idx], pts[b_idx], color, bone_thick, glow=True)

        for idx in KEY_JOINTS:
            if idx in pts:
                cx, cy = pts[idx]
                cv2.circle(frame_bgr, (cx, cy), joint_r + 2, (20, 24, 32), -1, lineType=cv2.LINE_AA)
                cv2.circle(frame_bgr, (cx, cy), joint_r, (0, 245, 255), -1, lineType=cv2.LINE_AA)
                cv2.circle(frame_bgr, (cx, cy), max(2, joint_r // 2), (255, 255, 255), -1, lineType=cv2.LINE_AA)

        return frame_bgr

    def draw_squat_focus(self, frame_bgr, hip, knee, ankle, angle, is_deep):
        """Highlight the active hip-knee-ankle squat triangle, angle arc, and floating badge."""
        h, w, _ = frame_bgr.shape
        scale = max(0.8, min(2.0, h / 720.0))
        accent = (60, 255, 150) if is_deep else (0, 215, 255)

        p_hip = (int(hip[0]), int(hip[1]))
        p_knee = (int(knee[0]), int(knee[1]))
        p_ankle = (int(ankle[0]), int(ankle[1]))

        # Subtle highlight legs
        thick = max(3, int(round(4.0 * scale)))
        cv2.line(frame_bgr, p_hip, p_knee, accent, thick, lineType=cv2.LINE_AA)
        cv2.line(frame_bgr, p_knee, p_ankle, accent, thick, lineType=cv2.LINE_AA)

        # Angle arc at knee
        radius = int(38 * scale)
        ang_hip = math.degrees(math.atan2(p_hip[1] - p_knee[1], p_hip[0] - p_knee[0]))
        ang_ank = math.degrees(math.atan2(p_ankle[1] - p_knee[1], p_ankle[0] - p_knee[0]))
        start_a, end_a = min(ang_hip, ang_ank), max(ang_hip, ang_ank)
        if end_a - start_a > 180.0:
            start_a, end_a = end_a, start_a + 360.0

        overlay = frame_bgr.copy()
        cv2.ellipse(
            overlay,
            p_knee,
            (radius, radius),
            0,
            start_a,
            end_a,
            accent,
            max(3, int(round(4.0 * scale))),
            lineType=cv2.LINE_AA,
        )
        cv2.addWeighted(overlay, 0.55, frame_bgr, 0.45, 0, frame_bgr)

        # Knee callout pill
        label = f"{int(round(angle))}°"
        f_scale = 0.65 * scale
        f_thick = max(2, int(round(2.0 * scale)))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, f_scale, f_thick)
        bx = min(max(10, p_knee[0] + int(16 * scale)), w - tw - 24)
        by = min(max(th + 16, p_knee[1] - int(12 * scale)), h - 16)

        cv2.rectangle(
            frame_bgr,
            (bx - 8, by - th - 8),
            (bx + tw + 8, by + 6),
            (18, 22, 30),
            -1,
        )
        cv2.rectangle(
            frame_bgr,
            (bx - 8, by - th - 8),
            (bx + tw + 8, by + 6),
            accent,
            max(1, int(round(1.5 * scale))),
        )
        cv2.putText(
            frame_bgr,
            label,
            (bx, by),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_scale,
            (255, 255, 255),
            f_thick,
            cv2.LINE_AA,
        )

    @staticmethod
    def get_landmark_xy(landmarks, landmark_enum, frame_width, frame_height):
        """Return (x_px, y_px, visibility) for a given MediaPipe PoseLandmark."""
        lm = landmarks.landmark[landmark_enum.value]
        return int(lm.x * frame_width), int(lm.y * frame_height), float(lm.visibility)

    @staticmethod
    def calculate_angle(a, b, c):
        """Calculate the interior angle in degrees at vertex b between points a and c."""
        ax, ay = a[0], a[1]
        bx, by = b[0], b[1]
        cx, cy = c[0], c[1]

        angle_rad = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
        angle_deg = abs(math.degrees(angle_rad))
        if angle_deg > 180.0:
            angle_deg = 360.0 - angle_deg
        return angle_deg

    def close(self):
        """Release MediaPipe Pose resources."""
        if self.pose is not None:
            self.pose.close()
