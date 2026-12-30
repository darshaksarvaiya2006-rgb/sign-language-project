import argparse
import datetime
import json
import os
import random
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM, Masking
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.helpers import (
    FRAMES_PER_SEQUENCE,
    HAND_FEATURE_DIM,
    LABEL_MAP_PATH,
    LANDMARKS_DIR,
    MODEL_META_PATH,
    MODEL_PATH,
    TRAINING_REPORT_PATH,
    WORDS_FILE,
    load_words,
    transform_sequence,
)

# ---- CONFIG ----
SEED = 42
MAX_EMPTY_FRAME_RATIO = 0.5   # drop corrupted sequences that are >50% empty frames
TEST_SIZE = 0.15
VAL_SIZE = 0.15               # fraction of the FULL dataset reserved for validation
EPOCHS = 200
BATCH_SIZE = 8


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_dataset(words, feature_mode):
    label_map = {word: idx for idx, word in enumerate(words)}
    sequences, labels = [], []
    dropped_shape = 0
    dropped_nan = 0
    dropped_empty = 0

    for word in words:
        word_path = os.path.join(LANDMARKS_DIR, word)
        if not os.path.isdir(word_path):
            print(f"WARNING: missing folder for '{word}': {word_path}")
            continue

        files = sorted(f for f in os.listdir(word_path) if f.endswith('.npy'))
        word_loaded = 0

        for filename in files:
            seq = np.load(os.path.join(word_path, filename)).astype(np.float32)
            if seq.shape != (FRAMES_PER_SEQUENCE, HAND_FEATURE_DIM):
                dropped_shape += 1
                print(f"  Skipping {word}/{filename}: unexpected shape {seq.shape}")
                continue
            if not np.isfinite(seq).all():
                dropped_nan += 1
                print(f"  Skipping {word}/{filename}: contains NaN/Inf")
                continue

            empty_ratio = float(np.all(seq == 0, axis=1).mean())
            if empty_ratio > MAX_EMPTY_FRAME_RATIO:
                dropped_empty += 1
                print(f"  Skipping {word}/{filename}: {empty_ratio * 100:.0f}% empty frames")
                continue

            sequences.append(transform_sequence(seq, feature_mode=feature_mode))
            labels.append(label_map[word])
            word_loaded += 1

        print(f"  {word}: {word_loaded}/{len(files)} sequences loaded")

    if not sequences:
        raise RuntimeError("No valid training sequences found.")

    print(
        f"Dropped -> bad shape: {dropped_shape}, NaN/Inf: {dropped_nan}, "
        f"mostly empty: {dropped_empty}"
    )

    X = np.array(sequences, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    return X, y, label_map


def augment_training_data(X_train, y_train, seed=SEED, noise_std=0.015, scale_range=0.06, copies=1):
    """Apply subtle landmark jitter and scaling to training sequences only."""
    if copies <= 0:
        return X_train, y_train

    rng = np.random.default_rng(seed)
    aug_X = [X_train]
    aug_y = [y_train]

    for _ in range(copies):
        noisy = X_train.copy()
        nonzero_mask = (noisy != 0).astype(np.float32)
        noise = rng.normal(0.0, noise_std, size=noisy.shape).astype(np.float32)
        scales = rng.uniform(1.0 - scale_range, 1.0 + scale_range, size=(len(noisy), 1, 1)).astype(np.float32)
        noisy = (noisy * scales + noise) * nonzero_mask
        aug_X.append(noisy)
        aug_y.append(y_train)

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def build_model(input_shape, num_classes):
    model = Sequential([
        Input(shape=input_shape),
        Masking(mask_value=0.0),
        LSTM(64, return_sequences=True, activation='tanh'),
        Dropout(0.3),
        LSTM(128, return_sequences=False, activation='tanh'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['categorical_accuracy'],
    )
    return model


def save_training_report(history, y_true, y_pred, words, save_path=TRAINING_REPORT_PATH):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(history.history['loss'], label='train')
    axes[0].plot(history.history['val_loss'], label='val')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    # Accuracy
    axes[1].plot(history.history['categorical_accuracy'], label='train')
    axes[1].plot(history.history['val_categorical_accuracy'], label='val')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()

    # Confusion matrix (held-out test set)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(words))))
    axes[2].imshow(cm, cmap='Blues', interpolation='nearest')
    axes[2].set_title('Confusion Matrix (test)')
    axes[2].set_xlabel('Predicted')
    axes[2].set_ylabel('True')
    axes[2].set_xticks(range(len(words)))
    axes[2].set_yticks(range(len(words)))
    axes[2].set_xticklabels(words, rotation=45, ha='right')
    axes[2].set_yticklabels(words)

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                axes[2].text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha='center',
                    va='center',
                    color='white' if cm[i, j] > threshold else 'black',
                    fontsize=9,
                )

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Training report saved to {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description='Train sign language LSTM classifier.')
    parser.add_argument(
        '--mode',
        choices=['raw', 'normalized', 'normalized_vel'],
        default='normalized_vel',
        help='Feature representation (default: normalized_vel).',
    )
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--aug-copies', type=int, default=1, help='Number of augmented training copies.')
    parser.add_argument('--no-save', action='store_true', help='Evaluate without overwriting saved model.')
    return parser.parse_args()


def main():
    args = parse_args()
    set_seeds(SEED)

    words = load_words(WORDS_FILE)
    label_map = {word: idx for idx, word in enumerate(words)}
    print(f"Label map ({len(words)} classes): {label_map}")
    print(f"Feature mode: {args.mode}")

    X, y_idx, label_map = load_dataset(words, feature_mode=args.mode)
    y_oh = to_categorical(y_idx, num_classes=len(words)).astype(np.float32)
    print(f"\nDataset shape: X={X.shape}, y={y_oh.shape}")

    # Proper 3-way stratified split: train / val / test (no leakage into EarlyStopping)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y_oh, test_size=TEST_SIZE, random_state=SEED, stratify=y_idx
    )
    y_train_val_idx = np.argmax(y_train_val, axis=1)
    val_fraction_of_remaining = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction_of_remaining,
        random_state=SEED,
        stratify=y_train_val_idx,
    )

    print(f"Split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    # Augment ONLY the training split
    if args.mode == 'raw':
        noise_std = 0.004
    else:
        noise_std = 0.015
    X_train_aug, y_train_aug = augment_training_data(
        X_train, y_train, seed=SEED, noise_std=noise_std, copies=args.aug_copies
    )
    print(f"Training size after augmentation: {len(X_train_aug)}")

    model = build_model(input_shape=(FRAMES_PER_SEQUENCE, X.shape[2]), num_classes=len(words))
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=18, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-5, verbose=1),
    ]

    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nValidation loss={val_loss:.4f}, accuracy={val_acc * 100:.2f}%")
    print(f"Test       loss={test_loss:.4f}, accuracy={test_acc * 100:.2f}%")

    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\nClassification Report (held-out test set):")
    print(classification_report(y_true, y_pred, target_names=words, zero_division=0))

    if args.no_save:
        print("(--no-save enabled; skipping model and report write)")
        return

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    with open(LABEL_MAP_PATH, 'w') as f:
        json.dump(label_map, f, indent=2)
    print(f"Label map saved to {LABEL_MAP_PATH}")

    meta = {
        'feature_mode': args.mode,
        'frames_per_sequence': FRAMES_PER_SEQUENCE,
        'feature_dim': int(X.shape[2]),
        'num_classes': len(words),
        'train_samples': int(len(X_train)),
        'val_samples': int(len(X_val)),
        'test_samples': int(len(X_test)),
        'aug_copies': int(args.aug_copies),
        'val_accuracy': round(float(val_acc), 4),
        'test_accuracy': round(float(test_acc), 4),
        'epochs_run': len(history.history['loss']),
        'seed': SEED,
        'trained_at': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    with open(MODEL_META_PATH, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Model metadata saved to {MODEL_META_PATH}")

    save_training_report(history, y_true, y_pred, words, TRAINING_REPORT_PATH)


if __name__ == '__main__':
    main()
