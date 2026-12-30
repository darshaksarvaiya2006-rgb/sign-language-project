# Sign Language Recognition Project

Real-time sign language word and letter recognition built with **MediaPipe Hand Landmarker** and a **Keras LSTM** sequence classifier, featuring a frosted-glass OpenCV UI for both data collection and live inference.

## Vocabulary (11 classes)
Defined in `data/words.txt`:
`hello`, `me`, `ok`, `a`, `b`, `yes`, `no`, `c`, `d`, `my`, `name`

## Project Structure
```text
sign-language-project/
├── data/
│   ├── landmarks/<word>/*.npy   # Raw (30, 126) hand landmark sequences
│   └── words.txt                # Ordered class list
├── models/
│   ├── hand_landmarker.task     # MediaPipe Hand Landmarker model
│   ├── pose_landmarker_lite.task# MediaPipe Pose Landmarker model
│   ├── sign_model.keras         # Trained LSTM classifier
│   ├── label_map.json           # Word-to-index mapping
│   ├── model_meta.json          # Feature mode, split stats, accuracy metadata
│   └── training_report.png      # Loss/accuracy curves & held-out confusion matrix
├── scripts/
│   ├── collect_data.py          # Interactive webcam data collector
│   ├── train_model.py           # Training, augmentation, evaluation & report generation
│   ├── real_time_test.py        # Live sign recognition & sentence builder
│   ├── convert_to_hands.py      # Utility to slice legacy 258-dim sequences to 126-dim hands
│   ├── hand_holo.py             # Quick hand-landmark webcam sanity check
│   └── test_holistic.py         # Quick hand + pose webcam sanity check
├── utils/
│   ├── helpers.py               # Paths, MediaPipe helpers, normalization & transforms
│   └── ui.py                    # Shared frosted-glass OpenCV UI components
└── requirements.txt
```

## Setup
```bash
python3 -m venv signenv
source signenv/bin/activate
pip install -r requirements.txt
```

All scripts use project-root-relative paths, so they can be run from either the repository root or `scripts/`.

## Usage

### 1. Collect landmark data
```bash
python scripts/collect_data.py
```
Controls:
- `SPACE`: Start / cancel countdown, pause / resume recording
- `R`: Discard and retry the current sequence
- `S`: Skip to the next word (when not recording)
- `C`: Toggle countdown on/off (when idle)
- `Q`: Quit

Sequences are saved as raw MediaPipe coordinates `(30, 126)` under `data/landmarks/<word>/` without overwriting existing files.

### 2. Train & evaluate the model
```bash
python scripts/train_model.py
```
Options:
- `--mode {raw,normalized,normalized_vel}`: Feature representation (default: `normalized_vel`, combining wrist-centered scale-normalized hand shape with wrist velocity deltas)
- `--epochs 200`
- `--batch-size 8`
- `--aug-copies 1`
- `--no-save` (evaluate only without overwriting `models/`)

The script uses a **stratified 70/15/15 train/validation/test split** (keeping `EarlyStopping` strictly on the validation set with zero test leakage), prints a per-class classification report, saves `models/sign_model.keras`, `models/label_map.json`, and `models/model_meta.json`, and generates `models/training_report.png`.

### 3. Run real-time recognition
```bash
python scripts/real_time_test.py
```
Controls:
- `C`: Clear sentence and reset prediction state
- `Q`: Quit

`real_time_test.py` reads `models/model_meta.json` automatically so inference applies the exact same feature transform used during training.

## Notes & Known Limitations
- Current dataset (`60` sequences per class) is likely from a single signer and camera setup; adding multi-signer data and an `idle`/`none` class will further improve real-world generalization.
- Because the classifier uses hand landmarks only, signs differentiated primarily by location relative to the face or torso may benefit from adding pose landmarks back in future iterations.
