import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# ---- CONFIG ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'landmarks')
WORDS_FILE = os.path.join(BASE_DIR, '..', 'data', 'words.txt')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, '..', 'models', 'sign_model.keras')
FRAMES_PER_SEQUENCE = 30

# Load word list
with open(WORDS_FILE, 'r') as f:
    words = [line.strip() for line in f if line.strip()]

label_map = {word: idx for idx, word in enumerate(words)}
print("Label map:", label_map)

# ---- Load all sequences ----
sequences, labels = [], []

for word in words:
    word_path = os.path.join(DATA_PATH, word)
    files = sorted([f for f in os.listdir(word_path) if f.endswith('.npy')])
    print(f"{word}: {len(files)} sequences found")

    for file in files:
        seq = np.load(os.path.join(word_path, file))
        if seq.shape[0] != FRAMES_PER_SEQUENCE:
            continue
        sequences.append(seq)
        labels.append(label_map[word])

X = np.array(sequences)
y = to_categorical(labels, num_classes=len(words)).astype(int)

print(f"\nDataset shape: X={X.shape}, y={y.shape}")

# ---- Train/test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# ---- Build LSTM model ----
model = Sequential([
    Input(shape=(FRAMES_PER_SEQUENCE, X.shape[2])),
    LSTM(64, return_sequences=True, activation='tanh'),
    Dropout(0.3),
    LSTM(128, return_sequences=False, activation='tanh'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(len(words), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.summary()

# ---- Train ----
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    batch_size=8,
    callbacks=[early_stop]
)

# ---- Evaluate ----
loss, acc = model.evaluate(X_test, y_test)
print(f"\nFinal test accuracy: {acc*100:.2f}%")

# ---- Save ----
model.save(MODEL_SAVE_PATH)
print(f"Model saved to {MODEL_SAVE_PATH}")

# Save the label map too (we'll need it for inference)
import json
with open(os.path.join(BASE_DIR, '..', 'models', 'label_map.json'), 'w') as f:
    json.dump(label_map, f)
print("Label map saved to ../models/label_map.json")