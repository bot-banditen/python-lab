import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat
import math

model_path = "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17)              # Palm connections
]

# Basisoptionen
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
landmarker = vision.HandLandmarker.create_from_options(options)

# Hilfsfunktion: Landmarks einer Hand in ein handliches Format umwandeln
def get_hand_landmarks(landmarks_list, handedness):
    # landmarks_list[0] enthält die 21 NormalizedLandmark für die erste Hand
    # Wir geben eine Liste der Punkte (x, y, z) zurück
    return [(lm.x, lm.y, lm.z) for lm in landmarks_list]

# Finger-Posen erkennen (gleiche Logik wie vorher)
def count_fingers_up(landmarks, handedness_label):
    """
    Erwartet eine Liste von (x,y,z) für 21 Landmarks.
    handedness_label: "Left" oder "Right"
    Gibt Liste von 5 bool (Daumen, Zeige, Mittel, Ring, Klein) zurück.
    """
    # Daumen: x-Richtung abhängig von der Hand
    thumb_tip_x = landmarks[4][0]
    thumb_ip_x = landmarks[3][0]
    if handedness_label == "Right":
        thumb_up = thumb_tip_x > thumb_ip_x
    else:
        thumb_up = thumb_tip_x < thumb_ip_x

    fingers = [thumb_up]

    # Andere vier Finger: Spitze (y) muss kleiner als PIP-Gelenk sein (weil y nach unten zunimmt)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for tip, pip in zip(tips, pips):
        fingers.append(landmarks[tip][1] < landmarks[pip][1])

    return fingers  # z.B. [True, True, False, False, False]

def is_thumb_up(landmarks, handedness):
    # Einfache Regel: Daumen zeigt nach oben (y-Wert niedrig)
    # und alle anderen Spitzen sind unter ihren PIPs
    fingers_up = count_fingers_up(landmarks, handedness)
    return fingers_up[0] and not any(fingers_up[1:])

def is_peace_sign(landmarks, handedness):
    fingers_up = count_fingers_up(landmarks, handedness)
    return fingers_up == [False, True, True, False, False]  # Daumen kann unterschiedlich sein, klassisch ist er eingeklappt

# Webcam öffnen
cap = cv2.VideoCapture(4)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # MediaPipe Tasks erwartet RGB und ein mp.Image-Objekt
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = Image(image_format=ImageFormat.SRGB, data=frame_rgb)

    # Handerkennung ausführen
    detection_result = landmarker.detect(mp_image)

    # Ergebnisse zeichnen und auswerten
    if detection_result.hand_landmarks:
        for i, hand_landmarks in enumerate(detection_result.hand_landmarks):
            handedness = detection_result.hand_world_landmarks  # falsch! So geht's:
            # Die Handedness ist in detection_result.handedness gespeichert
            handedness_label = detection_result.handedness[i][0].category_name  # "Left" oder "Right"

            # Landmarks zeichnen (selbst oder mit Hilfsfunktion)
            # Hier ein einfaches Zeichnen aller Landmarks
            h, w, _ = frame.shape

            for start_idx, end_idx in HAND_CONNECTIONS:
                x1 = int(hand_landmarks[start_idx].x * w)
                y1 = int(hand_landmarks[start_idx].y * h)
                x2 = int(hand_landmarks[end_idx].x * w)
                y2 = int(hand_landmarks[end_idx].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # Landmarks als Liste für unsere Funktionen
            landmarks_list = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]

            # Fingerstatus
            fingers = count_fingers_up(landmarks_list, handedness_label)
            thumb_up = is_thumb_up(landmarks_list, handedness_label)
            peace = is_peace_sign(landmarks_list, handedness_label)

            # Info aufs Bild schreiben
            text = f"Hand: {handedness_label} | Fingers: {fingers}"
            cv2.putText(frame, text, (10, 30 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            if thumb_up:
                cv2.putText(frame, "Thumb Up!", (10, 60 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            if peace:
                cv2.putText(frame, "Peace!", (10, 90 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    cv2.imshow('Finger Pose', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
