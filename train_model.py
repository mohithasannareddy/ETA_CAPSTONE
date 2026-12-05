import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold


BASE_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
LABEL_ALIASES = {
    "healthy cattle": {"healthy", "healthy cattle", "normal", "normal skin"},
    "Lumpy skin disease": {"lumpy", "lsd", "lumpy skin", "lumpy skin disease"},
    "Foot-and-mouth disease": {
        "fmd", "foot and mouth", "foot and mouth disease",
    },
}
DEFAULT_DATASET_SOURCE = (
    "LumpySkinDisease_DataHub, Zenodo DOI 10.5281/zenodo.11003967; CC BY 4.0. "
    "Training data prepared locally from the downloaded archive."
)


def normalize_name(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def label_for_path(image_path, data_dir):
    aliases = {
        normalize_name(alias): label
        for label, names in LABEL_ALIASES.items()
        for alias in names
    }
    for folder in reversed(image_path.relative_to(data_dir).parts[:-1]):
        label = aliases.get(normalize_name(folder))
        if label:
            return label
    return None


def collect_images(data_dir):
    if not data_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {data_dir}")

    image_groups = {}
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = label_for_path(path, data_dir)
        if label is None:
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Invalid image in dataset: {path}") from exc

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        image_groups.setdefault(digest, {}).setdefault(label, []).append(path)

    records = []
    duplicate_count = 0
    conflicting_duplicate_groups = 0
    for digest, labeled_paths in image_groups.items():
        if len(labeled_paths) > 1:
            conflicting_duplicate_groups += 1
            continue
        label, paths = next(iter(labeled_paths.items()))
        duplicate_count += len(paths) - 1
        records.append((paths[0], label, digest))

    if len({label for _, label, _ in records}) < 2:
        raise ValueError(
            "At least two recognized class folders are required. Supported "
            "folder names include Healthy/Normal, Lumpy Skin, and FMD."
        )

    counts = {}
    for _, label, _ in records:
        counts[label] = counts.get(label, 0) + 1
    if min(counts.values()) < 10:
        raise ValueError("Each class needs at least 10 unique valid images.")

    return records, duplicate_count, conflicting_duplicate_groups, counts


def split_indices(labels, groups):
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if min(np.unique(labels, return_counts=True)[1]) < 5:
        raise ValueError("Each class needs at least five independent image groups.")

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=17)
    train_validation, test = next(outer.split(np.zeros(len(labels)), labels, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=29)
    train_relative, validation_relative = next(
        inner.split(
            np.zeros(len(train_validation)),
            labels[train_validation],
            groups[train_validation],
        )
    )
    train = train_validation[train_relative]
    validation = train_validation[validation_relative]

    train_groups = set(groups[train])
    validation_groups = set(groups[validation])
    test_groups = set(groups[test])
    if train_groups & validation_groups or train_groups & test_groups \
            or validation_groups & test_groups:
        raise RuntimeError("Duplicate groups leaked across data splits.")
    return train, validation, test


def make_dataset(tf, paths, labels, indices, batch_size, shuffle):
    selected_paths = np.asarray(paths)[indices]
    selected_labels = np.asarray(labels, dtype=np.int32)[indices]
    dataset = tf.data.Dataset.from_tensor_slices((selected_paths, selected_labels))

    def load_image(path, label):
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(contents, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, (224, 224))
        return tf.cast(image, tf.float32), tf.cast(label, tf.int32)

    if shuffle:
        dataset = dataset.shuffle(len(indices), seed=43, reshuffle_each_iteration=True)
    return (
        dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def write_json(path, value):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def train(
    data_dir,
    model_path,
    metrics_path,
    epochs,
    batch_size,
    dataset_source=DEFAULT_DATASET_SOURCE,
):
    if model_path.exists() or metrics_path.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing model or evaluation report."
        )

    (
        records,
        duplicate_count,
        conflicting_duplicate_groups,
        class_counts,
    ) = collect_images(data_dir)
    class_names = sorted(class_counts)
    class_to_index = {name: index for index, name in enumerate(class_names)}
    paths = [str(path) for path, _, _ in records]
    labels = [class_to_index[label] for _, label, _ in records]
    hashes = [digest for _, _, digest in records]
    train_indices, validation_indices, test_indices = split_indices(labels, hashes)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(2026)
    thread_count = min(8, os.cpu_count() or 2)
    tf.config.threading.set_intra_op_parallelism_threads(thread_count)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    train_data = make_dataset(
        tf, paths, labels, train_indices, batch_size, True
    )
    validation_data = make_dataset(
        tf, paths, labels, validation_indices, batch_size, False
    )
    test_data = make_dataset(
        tf, paths, labels, test_indices, batch_size, False
    )

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3), name="image")
    augmented = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="training_augmentation",
    )(inputs)
    normalized = tf.keras.applications.mobilenet_v2.preprocess_input(augmented)
    features = backbone(normalized, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.25)(features)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    train_class_counts = np.bincount(
        np.asarray(labels, dtype=np.int32)[train_indices],
        minlength=len(class_names),
    )
    class_weights = {
        index: len(train_indices) / (len(class_names) * count)
        for index, count in enumerate(train_class_counts)
    }

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.25, patience=2, min_lr=1e-6
        ),
    ]
    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=2,
    )

    test_probabilities = model.predict(test_data, verbose=0)
    test_labels = np.asarray(labels, dtype=np.int32)[test_indices]
    predictions = np.argmax(test_probabilities, axis=1)
    report = classification_report(
        test_labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    test_metrics = {
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(test_labels, predictions)
        ),
        "confusion_matrix": confusion_matrix(
            test_labels, predictions, labels=list(range(len(class_names)))
        ).tolist(),
        "classification_report": report,
        "test_image_count": int(len(test_indices)),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = model_path.with_name(model_path.stem + ".tmp.keras")
    if temporary_model_path.exists():
        raise FileExistsError(f"Refusing to overwrite {temporary_model_path}")
    model.save(temporary_model_path)
    temporary_model_path.replace(model_path)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    results = {
        "model_file": model_path.name,
        "model_sha256": model_hash,
        "architecture": "MobileNetV2 transfer learning",
        "input_size": [224, 224],
        "class_names": class_names,
        "class_counts_after_exact_deduplication": class_counts,
        "exact_duplicates_removed": duplicate_count,
        "conflicting_duplicate_groups_removed": conflicting_duplicate_groups,
        "split": {
            "method": "StratifiedGroupKFold grouped by exact image SHA-256",
            "train_count": int(len(train_indices)),
            "validation_count": int(len(validation_indices)),
            **test_metrics,
        },
        "training_epochs_completed": len(history.history["loss"]),
        "dataset_source": dataset_source,
        "external_validation": False,
        "clinical_validation": False,
        "confidence_note": (
            "Inference confidence is the model's maximum softmax probability; "
            "it is not a calibrated probability of disease."
        ),
    }
    write_json(metrics_path, results)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Train and hold out test a MobileNetV2 cattle image classifier."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=BASE_DIR / "model" / "cattle_skin_mobilenetv2.keras",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=BASE_DIR / "model" / "cattle_skin_mobilenetv2.metrics.json",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dataset-source", default=DEFAULT_DATASET_SOURCE)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    train(
        args.data_dir.resolve(),
        args.model_path.resolve(),
        args.metrics_path.resolve(),
        args.epochs,
        args.batch_size,
        args.dataset_source,
    )


if __name__ == "__main__":
    main()
