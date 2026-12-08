
import os
import cv2
import numpy as np
import mediapipe as mp

# ---------------- CONFIGURATION ----------------

INPUT_FOLDER = "dataset_dynamic/good_morning"
OUTPUT_FOLDER = "dataset_dynamic/processed/good_morning"

SEQUENCE_LENGTH = 30
MAX_NUM_HANDS = 1

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

mp_hands = mp.solutions.hands


def extract_hand_landmarks(video_path):
    """
    Extract 63 hand landmark features from a video.
    Each video is converted into a 30-frame sequence.
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open:", video_path)
        return None, 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        print("Invalid video:", video_path)
        return None, 0

    # Select 30 evenly distributed frames
    frame_indices = np.linspace(
        0, total_frames - 1, SEQUENCE_LENGTH
    ).astype(int)

    frames = []
    detected_count = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_NUM_HANDS,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        current_index = 0
        target_position = 0

        while target_position < SEQUENCE_LENGTH:
            ret, frame = cap.read()

            if not ret:
                break

            if current_index == frame_indices[target_position]:

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                result = hands.process(rgb)

                landmarks = np.zeros(63, dtype=np.float32)

                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]

                    values = []

                    for point in hand.landmark:
                        values.extend([
                            point.x,
                            point.y,
                            point.z
                        ])

                    landmarks = np.array(
                        values, dtype=np.float32
                    )

                    detected_count += 1

                frames.append(landmarks)
                target_position += 1

            current_index += 1

    cap.release()

    if len(frames) != SEQUENCE_LENGTH:
        print("Incomplete sequence:", video_path)
        return None, detected_count

    sequence = np.array(frames, dtype=np.float32)

    return sequence, detected_count


# ---------------- PROCESS ALL VIDEOS ----------------

video_files = [
    file for file in os.listdir(INPUT_FOLDER)
    if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
]

video_files.sort()

print("\n===================================")
print(" SIGNFLOW - DYNAMIC DATA EXTRACTION")
print("===================================")

print("Videos found:", len(video_files))

successful = 0

for index, filename in enumerate(video_files, start=1):

    video_path = os.path.join(INPUT_FOLDER, filename)

    print(f"\n[{index}/{len(video_files)}] Processing: {filename}")

    sequence, detected = extract_hand_landmarks(video_path)

    if sequence is None:
        print("FAILED")
        continue

    output_name = os.path.splitext(filename)[0] + ".npy"

    output_path = os.path.join(
        OUTPUT_FOLDER, output_name
    )

    np.save(output_path, sequence)

    detection_percentage = (
        detected / SEQUENCE_LENGTH
    ) * 100

    print("Saved:", output_path)
    print("Sequence shape:", sequence.shape)
    print(f"Hand detected in {detected}/{SEQUENCE_LENGTH} frames")
    print(f"Detection coverage: {detection_percentage:.1f}%")

    if detection_percentage < 70:
        print("WARNING: Low hand detection. Review this video.")

    successful += 1


print("\n===================================")
print(" EXTRACTION COMPLETED")
print("===================================")

print("Total videos:", len(video_files))
print("Successful extractions:", successful)
print("Failed extractions:", len(video_files) - successful)

print("\nOutput folder:", OUTPUT_FOLDER)
print("Expected sequence shape:", (30, 63))
