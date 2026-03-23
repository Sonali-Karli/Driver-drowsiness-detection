import cv2
import mediapipe as mp
import numpy as np
import threading
import winsound
import sys

# ===================== Alarm Control =====================
alarm_on = False
warning_played = False

def loud_alarm():
    """Very loud continuous alarm"""
    while alarm_on:
        winsound.Beep(2800, 800)
        winsound.Beep(3300, 800)

def warning_beep():
    """Single warning beep"""
    winsound.Beep(2000, 500)

# ===================== Mediapipe Setup =====================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ===================== Parameters =====================
EYE_CLOSED_THRESHOLD = 0.18
WARNING_FRAMES = 12     # First beep
ALARM_FRAMES = 20       # Continuous alarm

closed_frames = 0

# ===================== EAR Function =====================
def eye_aspect_ratio(eye, landmarks):
    v1 = np.linalg.norm(landmarks[eye[1]] - landmarks[eye[5]])
    v2 = np.linalg.norm(landmarks[eye[2]] - landmarks[eye[4]])
    h = np.linalg.norm(landmarks[eye[0]] - landmarks[eye[3]])
    return (v1 + v2) / (2.0 * h)

# ===================== Camera =====================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not accessible")
    sys.exit()

print("✅ Camera started")
print("Blink = No sound | Warning beep | Loud alarm")

# ===================== Main Loop =====================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        landmarks = np.array([
            [p.x * frame.shape[1], p.y * frame.shape[0]]
            for p in result.multi_face_landmarks[0].landmark
        ])

        left_ear = eye_aspect_ratio(LEFT_EYE, landmarks)
        right_ear = eye_aspect_ratio(RIGHT_EYE, landmarks)
        ear = (left_ear + right_ear) / 2

        if ear < EYE_CLOSED_THRESHOLD:
            closed_frames += 1
        else:
            closed_frames = 0
            alarm_on = False
            warning_played = False

        # ⚠ WARNING BEEP (ONCE)
        if closed_frames == WARNING_FRAMES and not warning_played:
            warning_played = True
            threading.Thread(
                target=warning_beep,
                daemon=True
            ).start()

        # 🚨 CONTINUOUS ALARM
        if closed_frames >= ALARM_FRAMES:
            cv2.putText(
                frame,
                "WAKE UP DRIVER !!!",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3
            )

            if not alarm_on:
                alarm_on = True
                threading.Thread(
                    target=loud_alarm,
                    daemon=True
                ).start()

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===================== Cleanup =====================
alarm_on = False
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
sys.exit()