"""
Beginner-friendly lip reading (visual speech recognition) project in one file.

What this script does:
1. Optionally download a dataset ZIP from a GitHub repository.
2. Load videos and labels.
3. Preprocess each video into a fixed-length sequence of grayscale frames.
4. Train a simple CNN + LSTM model from scratch.
5. Save the trained model and label mapping.
6. Predict the spoken word from a new silent video.

Supported dataset layouts
-------------------------
Option A: Folder-per-word
dataset/
    hello/
        clip1.mp4
        clip2.mp4
    thanks/
        clip1.mp4

Option B: CSV labels file
dataset/
    videos/
        clip1.mp4
        clip2.mp4
    labels.csv

The CSV should contain at least two columns:
filename,label
clip1.mp4,hello
clip2.mp4,thanks

Useful example datasets / references
------------------------------------
- GRID Corpus: http://spandh.dcs.shef.ac.uk/gridcorpus/
- MIRACL-VC1 overview: https://abenhamadou.github.io/miraclvc1/
- Example GitHub projects that use these datasets:
  https://github.com/SARIT42/lipsyncr
  https://github.com/deepconvolution/LipNet

Notes
-----
- This is a simple word-classification project for learning purposes.
- It does not use any pretrained CNN.
- For best results, keep the dataset small and consistent at first.
- The full face frame is used here for simplicity. In a real project you would
  usually crop the mouth region first.
- Your uploaded dataset matches the GRID-style format:
  speaker folders with `.mpg` videos and `align/*.align` transcript files.
  Because each clip is a full short sentence, this script can train on one
  chosen word slot such as `digit`, `color`, or `adverb`.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.request import urlretrieve

import numpy as np

cv2 = None
tf = None
callbacks = None
layers = None
models = None


# ----------------------------
# Default configuration values
# ----------------------------
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg"}
DEFAULT_IMAGE_SIZE = 64
DEFAULT_MAX_FRAMES = 20
DEFAULT_BATCH_SIZE = 8
DEFAULT_EPOCHS = 10
DEFAULT_TEST_SPLIT = 0.2
DEFAULT_RANDOM_SEED = 42
GRID_SLOT_TO_INDEX = {
    "command": 0,
    "color": 1,
    "preposition": 2,
    "letter": 3,
    "digit": 4,
    "adverb": 5,
}
RECOMMENDED_PYTHON = (3, 10)


def set_seed(seed: int) -> None:
    """Make results more reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


def require_opencv() -> None:
    """Stop with a friendly message if OpenCV is missing."""
    global cv2
    if cv2 is None:
        try:
            cv2 = importlib.import_module("cv2")
        except Exception as exc:
            raise SystemExit(
                "OpenCV is not installed. Install it with:\n"
                "pip install opencv-python"
            ) from exc


def require_tensorflow() -> None:
    """Stop with a friendly message if TensorFlow is missing."""
    global tf, callbacks, layers, models
    if tf is None:
        try:
            tf = importlib.import_module("tensorflow")
            keras = importlib.import_module("tensorflow.keras")
            callbacks = keras.callbacks
            layers = keras.layers
            models = keras.models
        except Exception as exc:
            raise SystemExit(
                "TensorFlow is not installed or failed to load. Install it with:\n"
                "pip install tensorflow"
            ) from exc


def guard_runtime_environment() -> None:
    """
    Stop early with a clear message when the script is launched from
    the known-bad base Python environment.
    """
    if sys.version_info >= (3, 13):
        project_python = "/Users/vikramshahi/Documents/project pbl/.project_venv/bin/python"
        raise SystemExit(
            "This project should be run with the project virtual environment.\n"
            f"Current Python: {sys.version.split()[0]}\n"
            f"Recommended Python: {RECOMMENDED_PYTHON[0]}.{RECOMMENDED_PYTHON[1]}\n\n"
            "Run one of these commands:\n"
            f"{project_python} main.py train --dataset train --grid-slot digit --epochs 5 --batch-size 8\n"
            f"source \"/Users/vikramshahi/Documents/project pbl/.project_venv/bin/activate\""
        )


def download_github_zip(repo_zip_url: str, output_dir: Path) -> Path:
    """
    Download and extract a dataset ZIP from GitHub.

    Example URL:
    https://github.com/<user>/<repo>/archive/refs/heads/main.zip
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "dataset_download.zip"

    print(f"Downloading dataset from:\n{repo_zip_url}")
    urlretrieve(repo_zip_url, zip_path)
    print(f"Saved ZIP to: {zip_path}")

    extract_dir = output_dir / "downloaded_dataset"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)

    print(f"Extracted dataset to: {extract_dir}")

    # Many GitHub ZIPs extract into a single top-level folder.
    children = [p for p in extract_dir.iterdir()]
    if len(children) == 1 and children[0].is_dir():
        return children[0]
    return extract_dir


def is_video_file(path: Path) -> bool:
    """Check whether a file looks like a video file."""
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def find_labels_csv(dataset_dir: Path) -> Optional[Path]:
    """Look for a simple label file in common names."""
    candidates = [
        "labels.csv",
        "metadata.csv",
        "annotations.csv",
        "train.csv",
    ]
    for name in candidates:
        candidate = dataset_dir / name
        if candidate.exists():
            return candidate
    return None


def collect_samples_from_class_folders(dataset_dir: Path) -> List[Tuple[Path, str]]:
    """
    Read dataset/word_name/video.mp4 style datasets.
    The folder name becomes the label.
    """
    samples: List[Tuple[Path, str]] = []
    for class_dir in sorted(dataset_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        for video_path in sorted(class_dir.rglob("*")):
            if is_video_file(video_path):
                samples.append((video_path, label))
    return samples


def collect_samples_from_csv(dataset_dir: Path, csv_path: Path) -> List[Tuple[Path, str]]:
    """
    Read a CSV with filename and label columns.
    The filename can be relative to the dataset root.
    """
    samples: List[Tuple[Path, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {csv_path}")

        normalized = {name.lower(): name for name in reader.fieldnames}
        filename_key = normalized.get("filename") or normalized.get("video") or normalized.get("path")
        label_key = normalized.get("label") or normalized.get("word") or normalized.get("transcript")

        if not filename_key or not label_key:
            raise ValueError(
                f"{csv_path} must contain filename/path and label/word/transcript columns."
            )

        for row in reader:
            raw_path = (row.get(filename_key) or "").strip()
            label = (row.get(label_key) or "").strip()
            if not raw_path or not label:
                continue

            video_path = dataset_dir / raw_path
            if video_path.exists() and is_video_file(video_path):
                samples.append((video_path, label))

    return samples


def parse_grid_alignment(align_path: Path) -> List[str]:
    """
    Read a GRID `.align` file and return the spoken tokens without `sil`.

    Example raw file:
    0 23750 sil
    23750 29500 bin
    29500 34000 blue
    ...
    """
    tokens: List[str] = []
    with align_path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            word = parts[2].lower()
            # GRID alignment files may include silence markers like `sil`
            # and short pause markers like `sp`. They are not spoken labels.
            if word not in {"sil", "sp"}:
                tokens.append(word)
    return tokens


def collect_samples_from_grid_align(
    dataset_dir: Path,
    grid_slot: str,
) -> List[Tuple[Path, str]]:
    """
    Read GRID-style folders:
    data/
        s1_processed/
            xxxx.mpg
            align/xxxx.align

    Each clip contains a short sentence with six tokens.
    We convert each video into a single training label by picking one slot.
    """
    samples: List[Tuple[Path, str]] = []

    for speaker_dir in sorted(dataset_dir.glob("s*_processed")):
        if not speaker_dir.is_dir():
            continue

        align_dir = speaker_dir / "align"
        if not align_dir.exists():
            continue

        for align_path in sorted(align_dir.glob("*.align")):
            stem = align_path.stem
            tokens = parse_grid_alignment(align_path)
            if len(tokens) < 6:
                continue

            video_path = None
            for extension in (".mpg", ".mpeg", ".mp4", ".avi", ".mov", ".mkv"):
                candidate = speaker_dir / f"{stem}{extension}"
                if candidate.exists():
                    video_path = candidate
                    break

            if video_path is None:
                continue

            if grid_slot == "full":
                label = " ".join(tokens)
            else:
                label = tokens[GRID_SLOT_TO_INDEX[grid_slot]]

            samples.append((video_path, label))

    return samples


def load_dataset_index(dataset_dir: Path) -> List[Tuple[Path, str]]:
    """
    Build a list of (video_path, label) pairs.
    """
    csv_path = find_labels_csv(dataset_dir)
    if csv_path is not None:
        samples = collect_samples_from_csv(dataset_dir, csv_path)
        if samples:
            return samples

    samples = collect_samples_from_class_folders(dataset_dir)
    if samples:
        return samples

    raise ValueError(
        f"No dataset samples found in {dataset_dir}.\n"
        "Use either class folders or a CSV labels file."
    )


def load_dataset_index_auto(dataset_dir: Path, grid_slot: str) -> List[Tuple[Path, str]]:
    """
    Auto-detect the dataset type.
    Priority:
    1. GRID-style uploaded dataset with alignments
    2. CSV labels
    3. Folder-per-class dataset
    """
    grid_samples = collect_samples_from_grid_align(dataset_dir, grid_slot)
    if grid_samples:
        return grid_samples
    return load_dataset_index(dataset_dir)


def extract_frames_from_video(
    video_path: Path,
    image_size: int,
    max_frames: int,
) -> np.ndarray:
    """
    Convert a video into a fixed number of grayscale frames.

    Steps:
    - open video
    - read frames
    - convert to grayscale
    - resize to image_size x image_size
    - normalize pixels to 0..1
    - pad or truncate to max_frames
    """
    require_opencv()

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames: List[np.ndarray] = []

    while True:
        success, frame = capture.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (image_size, image_size))
        normalized = resized.astype(np.float32) / 255.0

        # Add a channel dimension so CNN layers can read grayscale images.
        normalized = np.expand_dims(normalized, axis=-1)
        frames.append(normalized)

    capture.release()

    if not frames:
        raise ValueError(f"No frames found in video: {video_path}")

    if len(frames) >= max_frames:
        frames = frames[:max_frames]
    else:
        pad_count = max_frames - len(frames)
        pad_frame = np.zeros((image_size, image_size, 1), dtype=np.float32)
        frames.extend([pad_frame] * pad_count)

    return np.array(frames, dtype=np.float32)


def save_preview_strip(video_tensor: np.ndarray, output_path: Path) -> None:
    """
    Save a simple horizontal preview image made from a few frames.
    This is useful to visually confirm preprocessing.
    """
    require_opencv()

    frame_count = video_tensor.shape[0]
    indices = np.linspace(0, frame_count - 1, num=min(5, frame_count), dtype=int)
    preview_frames = []

    for index in indices:
        frame = (video_tensor[index].squeeze() * 255.0).astype(np.uint8)
        preview_frames.append(frame)

    strip = np.concatenate(preview_frames, axis=1)
    cv2.imwrite(str(output_path), strip)


def encode_labels(labels: Sequence[str]) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    """Convert string labels into integer class IDs."""
    unique_labels = sorted(set(labels))
    label_to_id = {label: index for index, label in enumerate(unique_labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    encoded = np.array([label_to_id[label] for label in labels], dtype=np.int32)
    return encoded, label_to_id, id_to_label


def train_test_split_indices(
    sample_count: int,
    test_split: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create shuffled train/test indices without using scikit-learn."""
    indices = np.arange(sample_count)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    test_size = max(1, int(sample_count * test_split))
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]

    if len(train_indices) == 0:
        raise ValueError("Dataset is too small. Need at least 2 samples.")

    return train_indices, test_indices


def build_model(max_frames: int, image_size: int, num_classes: int) -> "tf.keras.Model":
    """
    Create a simple CNN + LSTM model from scratch.

    Why this works:
    - TimeDistributed CNN extracts features from each frame separately.
    - LSTM reads the sequence of frame features across time.
    - Dense softmax predicts the spoken word.
    """
    require_tensorflow()

    model = models.Sequential(
        [
            layers.Input(shape=(max_frames, image_size, image_size, 1)),

            # CNN block applied to every frame independently.
            layers.TimeDistributed(
                layers.Conv2D(16, (3, 3), activation="relu", padding="same")
            ),
            layers.TimeDistributed(layers.MaxPooling2D((2, 2))),

            layers.TimeDistributed(
                layers.Conv2D(32, (3, 3), activation="relu", padding="same")
            ),
            layers.TimeDistributed(layers.MaxPooling2D((2, 2))),

            layers.TimeDistributed(
                layers.Conv2D(64, (3, 3), activation="relu", padding="same")
            ),
            layers.TimeDistributed(layers.MaxPooling2D((2, 2))),

            layers.TimeDistributed(layers.Flatten()),

            # RNN block to learn motion patterns over time.
            layers.LSTM(128, return_sequences=False),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def prepare_dataset_tensors(
    samples: Sequence[Tuple[Path, str]],
    image_size: int,
    max_frames: int,
    preview_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Load every video and convert it into a tensor."""
    videos: List[np.ndarray] = []
    labels: List[str] = []

    for index, (video_path, label) in enumerate(samples, start=1):
        print(f"[{index}/{len(samples)}] Processing {video_path.name} -> {label}")
        video_tensor = extract_frames_from_video(video_path, image_size, max_frames)
        videos.append(video_tensor)
        labels.append(label)

        if preview_dir is not None and index <= 3:
            preview_dir.mkdir(parents=True, exist_ok=True)
            preview_path = preview_dir / f"preview_{index}_{video_path.stem}.png"
            save_preview_strip(video_tensor, preview_path)

    return np.array(videos, dtype=np.float32), labels


def build_tf_dataset(
    samples: Sequence[Tuple[Path, str]],
    label_to_id: Dict[str, int],
    image_size: int,
    max_frames: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> "tf.data.Dataset":
    """
    Build a TensorFlow dataset that reads and preprocesses videos on demand.
    """
    require_tensorflow()

    sample_list = list(samples)

    def generator():
        indices = list(range(len(sample_list)))
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(indices)

        for sample_index in indices:
            video_path, label = sample_list[sample_index]
            video_tensor = extract_frames_from_video(
                video_path=video_path,
                image_size=image_size,
                max_frames=max_frames,
            )
            yield video_tensor, np.int32(label_to_id[label])

    output_signature = (
        tf.TensorSpec(shape=(max_frames, image_size, image_size, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
    if shuffle:
        dataset = dataset.repeat()
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def save_training_artifacts(
    model: "tf.keras.Model",
    output_dir: Path,
    id_to_label: Dict[int, str],
    config: Dict[str, object],
) -> None:
    """Save the trained model, labels, and basic config."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "lip_reading_model.keras"
    labels_path = output_dir / "label_map.json"
    config_path = output_dir / "config.json"

    model.save(model_path)
    labels_path.write_text(json.dumps(id_to_label, indent=2), encoding="utf-8")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Model saved to: {model_path}")
    print(f"Label map saved to: {labels_path}")
    print(f"Config saved to: {config_path}")


def predict_videos_in_folder(
    model: "tf.keras.Model",
    video_dir: Path,
    id_to_label: Dict[int, str],
    image_size: int,
    max_frames: int,
) -> None:
    """
    Predict every video in a folder one by one and print the result.
    """
    require_opencv()
    require_tensorflow()

    if not video_dir.exists():
        print(f"Sample folder not found: {video_dir}")
        return

    video_files = sorted(path for path in video_dir.rglob("*") if is_video_file(path))
    if not video_files:
        print(f"No video files found in sample folder: {video_dir}")
        return

    print(f"\nRunning predictions for {len(video_files)} sample video(s):")
    for video_path in video_files:
        video_tensor = extract_frames_from_video(video_path, image_size, max_frames)
        input_tensor = np.expand_dims(video_tensor, axis=0)
        probabilities = model.predict(input_tensor, verbose=0)[0]
        predicted_id = int(np.argmax(probabilities))
        predicted_label = id_to_label[predicted_id]
        confidence = float(probabilities[predicted_id])
        print(
            f"{video_path.name} -> predicted word: {predicted_label} "
            f"(confidence: {confidence:.4f})"
        )


def load_training_artifacts(model_dir: Path) -> Tuple["tf.keras.Model", Dict[int, str], Dict[str, object]]:
    """Load a previously saved model and metadata."""
    require_tensorflow()

    model_path = model_dir / "lip_reading_model.keras"
    labels_path = model_dir / "label_map.json"
    config_path = model_dir / "config.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label map not found: {labels_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    model = tf.keras.models.load_model(model_path)

    raw_label_map = json.loads(labels_path.read_text(encoding="utf-8"))
    id_to_label = {int(key): value for key, value in raw_label_map.items()}
    config = json.loads(config_path.read_text(encoding="utf-8"))

    return model, id_to_label, config


def train_pipeline(args: argparse.Namespace) -> None:
    """Full training flow."""
    require_opencv()
    require_tensorflow()
    set_seed(args.seed)

    dataset_dir = Path(args.dataset).resolve()
    output_dir = Path(args.output).resolve()

    if args.download_url:
        dataset_dir = download_github_zip(args.download_url, dataset_dir)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    samples = load_dataset_index_auto(dataset_dir, args.grid_slot)
    if args.sample_limit is not None:
        samples = samples[: args.sample_limit]
    print(f"Found {len(samples)} samples.")

    preview_dir = output_dir / "previews" if args.save_previews else None
    if preview_dir is not None:
        print("Saving a few preprocessing preview images...")
        prepare_dataset_tensors(
            samples=samples[: min(3, len(samples))],
            image_size=args.image_size,
            max_frames=args.max_frames,
            preview_dir=preview_dir,
        )

    label_names = [label for _, label in samples]
    _, label_to_id, id_to_label = encode_labels(label_names)

    print(f"Classes: {list(label_to_id.keys())}")
    print(
        "Expected input shape per sample: "
        f"({args.max_frames}, {args.image_size}, {args.image_size}, 1)"
    )

    train_idx, test_idx = train_test_split_indices(
        sample_count=len(samples),
        test_split=args.test_split,
        seed=args.seed,
    )
    train_samples = [samples[i] for i in train_idx]
    test_samples = [samples[i] for i in test_idx]

    print(f"Training samples: {len(train_samples)}")
    print(f"Validation samples: {len(test_samples)}")

    train_dataset = build_tf_dataset(
        samples=train_samples,
        label_to_id=label_to_id,
        image_size=args.image_size,
        max_frames=args.max_frames,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    test_dataset = build_tf_dataset(
        samples=test_samples,
        label_to_id=label_to_id,
        image_size=args.image_size,
        max_frames=args.max_frames,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )
    train_steps = len(train_samples) // args.batch_size
    validation_steps = len(test_samples) // args.batch_size
    if len(train_samples) % args.batch_size != 0:
        train_steps += 1
    if len(test_samples) % args.batch_size != 0:
        validation_steps += 1

    model = build_model(
        max_frames=args.max_frames,
        image_size=args.image_size,
        num_classes=len(label_to_id),
    )
    model.summary()

    callback_list = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        train_dataset,
        validation_data=test_dataset,
        epochs=args.epochs,
        steps_per_epoch=train_steps,
        validation_steps=validation_steps,
        verbose=1,
        callbacks=callback_list,
    )

    test_loss, test_accuracy = model.evaluate(
        test_dataset,
        steps=validation_steps,
        verbose=0,
    )
    print(f"Final validation loss: {test_loss:.4f}")
    print(f"Final validation accuracy: {test_accuracy:.4f}")

    config = {
        "image_size": args.image_size,
        "max_frames": args.max_frames,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "test_split": args.test_split,
        "seed": args.seed,
        "dataset_dir": str(dataset_dir),
        "class_count": len(label_to_id),
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
    }

    if args.save_model:
        save_training_artifacts(model, output_dir, id_to_label, config)
    else:
        print("Model saving is disabled for this run.")

    if args.sample_dir:
        predict_videos_in_folder(
            model=model,
            video_dir=Path(args.sample_dir).resolve(),
            id_to_label=id_to_label,
            image_size=args.image_size,
            max_frames=args.max_frames,
        )


def predict_pipeline(args: argparse.Namespace) -> None:
    """Load a saved model and predict one new video."""
    require_opencv()
    require_tensorflow()

    model_dir = Path(args.model_dir).resolve()
    video_path = Path(args.video).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    model, id_to_label, config = load_training_artifacts(model_dir)

    image_size = int(config["image_size"])
    max_frames = int(config["max_frames"])

    video_tensor = extract_frames_from_video(video_path, image_size, max_frames)
    input_tensor = np.expand_dims(video_tensor, axis=0)

    probabilities = model.predict(input_tensor, verbose=0)[0]
    predicted_id = int(np.argmax(probabilities))
    predicted_label = id_to_label[predicted_id]
    confidence = float(probabilities[predicted_id])

    print(f"Predicted word: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")


def inspect_dataset(args: argparse.Namespace) -> None:
    """
    Small helper command that checks dataset structure and preprocessing.
    This is useful before starting training.
    """
    require_opencv()

    dataset_dir = Path(args.dataset).resolve()
    samples = load_dataset_index_auto(dataset_dir, args.grid_slot)
    if args.sample_limit is not None:
        samples = samples[: args.sample_limit]

    print(f"Found {len(samples)} samples.")
    for i, (video_path, label) in enumerate(samples[:5], start=1):
        print(f"{i}. {video_path} -> {label}")

    first_video, first_label = samples[0]
    tensor = extract_frames_from_video(first_video, args.image_size, args.max_frames)
    print(f"\nExample label: {first_label}")
    print(f"Processed tensor shape: {tensor.shape}")
    print(f"Pixel range: min={tensor.min():.4f}, max={tensor.max():.4f}")

    if args.preview_path:
        preview_path = Path(args.preview_path).resolve()
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        save_preview_strip(tensor, preview_path)
        print(f"Saved preview image to: {preview_path}")


def build_parser() -> argparse.ArgumentParser:
    """Create command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Beginner-friendly lip reading project using CNN + LSTM."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the lip reading model.")
    train_parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset directory, or a download folder when using --download-url.",
    )
    train_parser.add_argument(
        "--download-url",
        type=str,
        default=None,
        help=(
            "Optional GitHub ZIP URL. Example: "
            "https://github.com/user/repo/archive/refs/heads/main.zip"
        ),
    )
    train_parser.add_argument(
        "--output",
        type=str,
        default="trained_model",
        help="Where to save the trained model and label files.",
    )
    train_parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Resize every frame to image-size x image-size.",
    )
    train_parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help="Number of frames per video after padding/truncating.",
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Training epochs.",
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Training batch size.",
    )
    train_parser.add_argument(
        "--test-split",
        type=float,
        default=DEFAULT_TEST_SPLIT,
        help="Fraction of data to use for testing.",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed.",
    )
    train_parser.add_argument(
        "--save-previews",
        action="store_true",
        help="Save a few sample preprocessing preview images.",
    )
    train_parser.add_argument(
        "--grid-slot",
        type=str,
        default="digit",
        choices=["command", "color", "preposition", "letter", "digit", "adverb", "full"],
        help=(
            "For GRID-style datasets, choose which word slot should become the label. "
            "Default is 'digit' so each sentence clip is mapped to one spoken word."
        ),
    )
    train_parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional limit on the number of samples, useful for quick demos.",
    )
    train_parser.add_argument(
        "--sample-dir",
        type=str,
        default="sample",
        help=(
            "After training, predict videos from this folder one by one. "
            "Default is ./sample"
        ),
    )
    train_parser.add_argument(
        "--save-model",
        action="store_true",
        help="Save the trained model files. By default the model is not saved.",
    )

    predict_parser = subparsers.add_parser("predict", help="Predict a word from one video.")
    predict_parser.add_argument(
        "--model-dir",
        type=str,
        default="trained_model",
        help="Directory containing the saved model and label map.",
    )
    predict_parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to a new silent video file.",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect dataset loading and preprocessing before training.",
    )
    inspect_parser.add_argument("--dataset", type=str, required=True, help="Dataset directory.")
    inspect_parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Resize every frame to image-size x image-size.",
    )
    inspect_parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help="Number of frames per video after padding/truncating.",
    )
    inspect_parser.add_argument(
        "--preview-path",
        type=str,
        default=None,
        help="Optional path where a preview image should be saved.",
    )
    inspect_parser.add_argument(
        "--grid-slot",
        type=str,
        default="digit",
        choices=["command", "color", "preposition", "letter", "digit", "adverb", "full"],
        help="For GRID-style datasets, choose which word slot should become the label.",
    )
    inspect_parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional limit on the number of samples to inspect.",
    )

    return parser


def main() -> None:
    """Program entry point."""
    guard_runtime_environment()
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "train":
            train_pipeline(args)
        elif args.command == "predict":
            predict_pipeline(args)
        elif args.command == "inspect":
            inspect_dataset(args)
        else:
            parser.print_help()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as exc:
        print(f"\nError: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
