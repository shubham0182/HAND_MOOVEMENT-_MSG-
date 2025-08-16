import cv2
import mediapipe as mp
from collections import deque

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Create buffers
word_buffer = deque(maxlen=50)  # Collects words to form a message
last_gesture = None
cooldown = 20
count = 0

def detect_gesture(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]

    # Gesture conditions
    if all([
        index_tip.y < wrist.y,
        middle_tip.y < wrist.y,
        ring_tip.y < wrist.y,
        pinky_tip.y < wrist.y,
        thumb_tip.x < thumb_ip.x
    ]):
        return "Hello"

    if all([
        abs(index_tip.y - wrist.y) < 0.05,
        abs(middle_tip.y - wrist.y) < 0.05,
        abs(ring_tip.y - wrist.y) < 0.05,
        abs(pinky_tip.y - wrist.y) < 0.05
    ]):
        return "SEND"

    if (thumb_tip.y < wrist.y and
        index_tip.y > wrist.y and
        middle_tip.y > wrist.y):
        return "Yes"

    if (thumb_tip.y > wrist.y and
        index_tip.y > wrist.y and
        middle_tip.y > wrist.y):
        return "No"

    if (index_tip.x > thumb_tip.x and  # OK sign (roughly)
        abs(index_tip.y - thumb_tip.y) < 0.05):
        return "CLEAR"

    return None

# Start detection
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_gesture = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                current_gesture = detect_gesture(hand_landmarks)

        # Debounce
        if current_gesture and current_gesture != last_gesture:
            if count == 0:
                if current_gesture == "SEND":
                    message = " ".join(word_buffer)
                    print(f"\n✅ Message Sent: {message}")
                    word_buffer.clear()  # Clear after sending
                elif current_gesture == "CLEAR":
                    word_buffer.clear()
                    print("🧹 Message Cleared")
                else:
                    word_buffer.append(current_gesture)
                    print(f"✍️ Added: {current_gesture}")
                last_gesture = current_gesture
                count = cooldown
        else:
            if count > 0:
                count -= 1
            else:
                last_gesture = None

        # Display current message on screen
        message_preview = " ".join(word_buffer)
        cv2.putText(frame, f"Message: {message_preview}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        if current_gesture:
            cv2.putText(frame, f"Detected: {current_gesture}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow("Sign to Message", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

cap.release()
cv2.destroyAllWindows()
