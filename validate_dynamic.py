
import os
import numpy as np

DATASET_DIR = "dataset_dynamic/processed/good_morning"

files = sorted([
    f for f in os.listdir(DATASET_DIR)
    if f.endswith(".npy")
])

print("\n===== GOOD MORNING DATASET VALIDATION =====")

print("Total sequences:", len(files))

valid = 0
invalid = 0

for filename in files:
    path = os.path.join(DATASET_DIR, filename)

    try:
        data = np.load(path)

        if data.shape != (30, 63):
            print("INVALID SHAPE:", filename, data.shape)
            invalid += 1
            continue

        if not np.isfinite(data).all():
            print("INVALID VALUES:", filename)
            invalid += 1
            continue

        detected_frames = np.any(data != 0, axis=1).sum()

        print(
            f"{filename}: Shape={data.shape}, "
            f"Detected frames={detected_frames}/30"
        )

        valid += 1

    except Exception as e:
        print("ERROR:", filename, e)
        invalid += 1

print("\n===== SUMMARY =====")
print("Valid sequences:", valid)
print("Invalid sequences:", invalid)

if valid:
    print("Dataset validation: PASSED")

if invalid:
    print("Please inspect invalid files.")
