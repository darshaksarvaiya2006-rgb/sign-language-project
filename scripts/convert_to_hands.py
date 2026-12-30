import os
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.helpers import HAND_FEATURE_DIM, LANDMARKS_DIR


def main():
    converted = 0
    skipped = 0

    for word in sorted(os.listdir(LANDMARKS_DIR)):
        word_path = os.path.join(LANDMARKS_DIR, word)
        if not os.path.isdir(word_path):
            continue

        files = sorted(f for f in os.listdir(word_path) if f.endswith('.npy'))
        print(f"Checking {word}: {len(files)} sequences")

        for filename in files:
            path = os.path.join(word_path, filename)
            seq = np.load(path)
            if seq.ndim == 2 and seq.shape[1] == 258:
                # Extract hands only (last 126 dims = 21*3 + 21*3)
                hands = seq[:, -HAND_FEATURE_DIM:].astype(np.float32)
                np.save(path, hands)
                converted += 1
                print(f"  {filename}: {seq.shape} -> {hands.shape}")
            else:
                skipped += 1

    print(f"\nConversion complete! Converted: {converted}, Skipped: {skipped}")


if __name__ == '__main__':
    main()
