import cv2
import numpy as np
import mediapipe as mp

# MediaPipe hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Canvas to draw
canvas = None

# Default brush
brush_color = (255, 0, 0)  # Blue
brush_thickness = 5

# Color palette positions
colors = {
    "Blue":   ((255, 0, 0),  (20, 80)),
    "Green":  ((0, 255, 0), (100, 160)),
    "Red":    ((0, 0, 255), (180, 240)),
    "Yellow": ((0, 255, 255), (260, 320)),
    "Eraser": ((0, 0, 0),   (340, 400))
}

def draw_palette(frame):
    """Draw the top color palette."""
    for name, (color, (x1, x2)) in colors.items():
        cv2.rectangle(frame, (x1, 10), (x2, 60), color, -1)
        cv2.putText(frame, name, (x1 + 5, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)

cap = cv2.VideoCapture(0)

prev_x, prev_y = 0, 0

while True:
    success, frame = cap.read()
    if not success:
        print("❌ Failed to open camera")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    draw_palette(frame)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            lm_list = []
            for id, lm in enumerate(handLms.landmark):
                lm_list.append([id, int(lm.x * w), int(lm.y * h)])

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            ix, iy = lm_list[8][1], lm_list[8][2]  # Index tip

            # Touching color palette area
            if iy < 60:
                for name, (color, (x1, x2)) in colors.items():
                    if x1 < ix < x2:
                        brush_color = color
                        brush_thickness = 35 if name == "Eraser" else 5

            # Drawing when index finger is downwards
            if lm_list[8][2] > lm_list[6][2]:
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = ix, iy

                cv2.line(canvas, (prev_x, prev_y), (ix, iy),
                         brush_color, brush_thickness)

                prev_x, prev_y = ix, iy
            else:
                prev_x, prev_y = 0, 0

    # Merge canvas and frame
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.imshow("Virtual Air Canvas - Color Palette", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
