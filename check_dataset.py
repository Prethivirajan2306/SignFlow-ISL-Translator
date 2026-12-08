
import os
import numpy as np
from collections import Counter

counts = Counter()
shapes = Counter()
bad_files = []

for gesture in os.listdir("dataset"):
    folder = os.path.join("dataset", gesture)

    if not os.path.isdir(folder):
        continue

    for filename in os.listdir(folder):
        if filename.endswith(".npy"):
            path = os.path.join(folder, filename)

            try:
                data = np.load(path)
                counts[gesture] += 1
                shapes[str(data.shape)] += 1

                if not np.isfinite(data).all():
                    bad_files.append(path)

            except Exception as error:
                bad_files.append(f"{path}: {error}")

print("\nDATASET INSPECTION")
print("------------------")
print("Samples:", dict(counts))
print("Feature shapes:", dict(shapes))
print("Invalid files:", bad_files[:10])
print("Total invalid files:", len(bad_files))
