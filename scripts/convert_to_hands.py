import os
import numpy as np

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'landmarks')

for word in os.listdir(DATA_PATH):
    word_path = os.path.join(DATA_PATH, word)
    if not os.path.isdir(word_path):
        continue
    
    files = sorted([f for f in os.listdir(word_path) if f.endswith('.npy')])
    print(f"Converting {word}: {len(files)} sequences")
    
    for file in files:
        seq = np.load(os.path.join(word_path, file))
        if seq.shape[1] == 258:
            # Extract hands only (last 126 dims = 21*3 + 21*3)
            hands = seq[:, -126:]
            np.save(os.path.join(word_path, file), hands)
            print(f"  {file}: {seq.shape} -> {hands.shape}")

print("\nConversion complete!")