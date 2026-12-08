
import cv2
import os
import time

# Configuration
OUTPUT_DIR = "dataset_dynamic"
DURATION = 3

GOOD_DIR = os.path.join(OUTPUT_DIR, "good_morning")
NO_SIGN_DIR = os.path.join(OUTPUT_DIR, "no_sign")

os.makedirs(GOOD_DIR, exist_ok=True)
os.makedirs(NO_SIGN_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

fps = 20
count_good = len([
    f for f in os.listdir(GOOD_DIR)
    if f.lower().endswith(".mp4")
])
count_no = len([
    f for f in os.listdir(NO_SIGN_DIR)
    if f.lower().endswith(".mp4")
])

print("\nDYNAMIC SIGN DATA COLLECTION")
print("-----------------------------")
print("G = Record GOOD MORNING")
print("N = Record NO SIGN")
print("Q = Quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    display = frame.copy()

    cv2.putText(
        display,
        "G: GOOD MORNING | N: NO SIGN | Q: QUIT",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Good Morning: {count_good} | No Sign: {count_no}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.imshow("Dynamic Dataset Collection", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('g') or key == ord('n'):

        if key == ord('g'):
            folder = GOOD_DIR
            count_good += 1
            filename = f"GM_{count_good:03d}.mp4"
            label = "GOOD MORNING"
        else:
            folder = NO_SIGN_DIR
            count_no += 1
            filename = f"NS_{count_no:03d}.mp4"
            label = "NO SIGN"

        path = os.path.join(folder, filename)

        height, width = frame.shape[:2]

        writer = cv2.VideoWriter(
            path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        print(f"\nRecording {label}: {filename}")

        start = time.time()

        while time.time() - start < DURATION:

            ret, frame = cap.read()

            if not ret:
                break

            remaining = DURATION - (time.time() - start)

            cv2.putText(
                frame,
                f"{label} - {remaining:.1f}s",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            writer.write(frame)
            cv2.imshow("Dynamic Dataset Collection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        writer.release()

        print("Saved:", path)

cap.release()
cv2.destroyAllWindows()

print("\nCollection finished!")
print("GOOD MORNING:", count_good)
print("NO SIGN:", count_no)
