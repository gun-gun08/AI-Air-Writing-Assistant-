import cv2
import os
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

# Initialize Hand Landmarker

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    num_hands=1,
    running_mode=vision.RunningMode.IMAGE
)

detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

# Create output folder
os.makedirs("output", exist_ok=True)

prev_x, prev_y = None, None
canvas = None

# Pen settings
pen_color = (0, 0, 255)   # Default = Red
brush_size = 5
eraser_mode = False

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    # ======================================
    # Draw Color Palette

    cv2.rectangle(frame, (0, 0), (100, 60), (0, 0, 255), -1)       # Red
    cv2.rectangle(frame, (100, 0), (200, 60), (0, 255, 0), -1)     # Green
    cv2.rectangle(frame, (200, 0), (300, 60), (255, 0, 0), -1)     # Blue
    cv2.rectangle(frame, (300, 0), (420, 60), (200, 200, 200), -1)  # Eraser
    cv2.rectangle(frame, (420, 0), (540, 60), (0, 165, 255), -1)   # Clear

    cv2.putText(frame, "Red", (25, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, "Green", (110, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    cv2.putText(frame, "Blue", (220, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, "Erase", (325, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    cv2.putText(frame, "Clear", (445, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    if canvas is None:
        canvas = frame.copy()
        canvas[:] = 0

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    # Detect Hand
    result = detector.detect(mp_image)

    h, w, _ = frame.shape

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        # Finger Landmarks
        index_tip = hand[8]
        index_joint = hand[6]

        middle_tip = hand[12]
        middle_joint = hand[10]

        # Check Finger State
        index_up = index_tip.y < index_joint.y
        middle_up = middle_tip.y < middle_joint.y

        # Convert to Pixel Coordinates
        x = int(index_tip.x * w)
        y = int(index_tip.y * h)

        if y < 60:

            if x < 100:
                pen_color = (0, 0, 255)      # Red
                eraser_mode = False

            elif x < 200:
                pen_color = (0, 255, 0)      # Green
                eraser_mode = False

            elif x < 300:
                pen_color = (255, 0, 0)      # Blue
                eraser_mode = False

            elif x < 420:
                eraser_mode = True           # Eraser

            elif x < 540:
                canvas[:] = 0                # Clear

            prev_x = None
            prev_y = None
            continue

        # Draw Fingertip
        cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

        if index_up and not middle_up:

            cv2.putText(
                frame,
                "DRAW MODE",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3
            )

            if prev_x is not None and prev_y is not None:
                if eraser_mode:
                    cv2.circle(
                        canvas,
                        (x, y),
                        20,
                        (0, 0, 0),
                        -1
                    )
                else:
                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (x, y),
                        pen_color,
                        brush_size
                    )

            prev_x = x
            prev_y = y

        # MOVE MODE
        

        elif index_up and middle_up:

            cv2.putText(
                frame,
                "MOVE MODE",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            prev_x = None
            prev_y = None

        else:
            prev_x = None
            prev_y = None

    else:
        prev_x = None
        prev_y = None


    # Merge Webcam + Canvas

    output = cv2.add(frame, canvas)
    tool = "ERASER" if eraser_mode else "PEN"

    cv2.putText(
        output,
        f"Tool : {tool}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "1/2/3 = Brush | C = Clear | S = Save | L = Load | Q = Quit",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("AI Air Writing Assistant", output)

    # Keyboard Controls

    key = cv2.waitKey(1) & 0xFF

    if key == ord("1"):
        brush_size = 3

    elif key == ord("2"):
        brush_size = 7

    elif key == ord("3"):
        brush_size = 12

    elif key == ord("c"):
        canvas[:] = 0
        print("Canvas Cleared")

    elif key == ord("s"):
        cv2.imwrite("output/drawing.png", output)
        print("Drawing Saved Successfully!")

    elif key == ord("l"):
        img = cv2.imread("output/drawing.png")

        if img is not None:
            canvas = img.copy()
            print("Drawing Loaded Successfully!")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()