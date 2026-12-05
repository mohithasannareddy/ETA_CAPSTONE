import base64
import hashlib
import json
import os
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "cattle_skin_mobilenetv2.keras"
METRICS_PATH = BASE_DIR / "model" / "cattle_skin_mobilenetv2.metrics.json"
ALLOWED_CLASSES = {
    "Foot-and-mouth disease",
    "Healthy cattle",
    "Lumpy skin disease",
}


class ModelNotVerifiedError(RuntimeError):
    """Raised when an evaluated local model is unavailable or invalid."""


def _read_model_metadata(model_path, metrics_path):
    if not model_path.is_file() or not metrics_path.is_file():
        return None
    try:
        metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    classes = metadata.get("class_names")
    expected_hash = metadata.get("model_sha256")
    if not isinstance(classes, list) or not 2 <= len(classes) <= 3:
        return None
    if len(set(classes)) != len(classes) or not set(classes) <= ALLOWED_CLASSES:
        return None
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        return None

    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        return None
    split = metadata.get("split")
    if not isinstance(split, dict):
        return None
    balanced_accuracy = split.get("balanced_accuracy")
    if not isinstance(balanced_accuracy, (float, int)) \
            or not 0 <= balanced_accuracy <= 1:
        return None
    return metadata


def get_model_status():
    if os.environ.get("OPENAI_API_KEY"):
        return {
            "ready": True,
            "provider": "openai",
            "label": "OpenAI vision screening enabled",
            "detail": (
                "Uploaded images are sent to OpenAI for experimental visual "
                "screening. This is not a veterinary diagnosis."
            ),
        }

    metadata = _read_model_metadata(MODEL_PATH, METRICS_PATH)
    if metadata is None:
        return {
            "ready": False,
            "provider": None,
            "label": "AI model not available",
            "detail": (
                "No OpenAI API key or verified local model is configured. "
                "Uploads are saved as pending records without predictions."
            ),
        }

    return {
        "ready": True,
        "provider": "local",
        "label": "Experimental model available",
        "detail": (
            "A trained MobileNetV2 model is available. It has internal "
            f"held-out balanced accuracy {metadata['split']['balanced_accuracy']:.1%}; "
            "it has not been externally or clinically validated."
        ),
    }


def _predict_with_openai(image_path, api_key):
    try:
        with Image.open(image_path) as source:
            image_format = source.format
        mime_type = Image.MIME.get(image_format)
        if mime_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise ValueError("The uploaded image format is not supported by OpenAI.")
        encoded_image = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    except (OSError, ValueError) as exc:
        raise ValueError("The uploaded image could not be prepared for AI analysis.") from exc

    categories = sorted(ALLOWED_CLASSES)
    schema_categories = categories + ["Unable to assess"]
    request_body = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Review this cattle image for an experimental visual "
                            "screening. This is not a veterinary diagnosis. Select "
                            "a category only if visual evidence supports it; choose "
                            "'Unable to assess' if the animal or relevant signs are "
                            "not clear. Do not infer hidden symptoms. Return a short "
                            "plain-language note about visible evidence and uncertainty. "
                            "Never give a confidence percentage."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:{mime_type};base64,{encoded_image}",
                        "detail": "high",
                    },
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "livestock_visual_screening",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": schema_categories,
                        },
                        "note": {"type": "string"},
                    },
                    "required": ["category", "note"],
                    "additionalProperties": False,
                },
            }
        },
        "max_output_tokens": 250,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            api_response = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"OpenAI image analysis failed with HTTP {exc.code}."
        ) from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError("Could not complete the OpenAI image analysis request.") from exc

    output_text = next(
        (
            content["text"]
            for output in api_response.get("output", [])
            for content in output.get("content", [])
            if content.get("type") == "output_text" and isinstance(content.get("text"), str)
        ),
        None,
    )
    if output_text is None:
        raise RuntimeError("OpenAI returned no screening result.")
    try:
        result = json.loads(output_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("OpenAI returned an invalid screening result.") from exc

    category = result.get("category")
    note = result.get("note")
    if category not in schema_categories or not isinstance(note, str):
        raise RuntimeError("OpenAI returned a screening result in an invalid format.")
    return {
        "category": None if category == "Unable to assess" else category,
        "confidence": None,
        "note": note[:1000],
    }


@lru_cache(maxsize=1)
def _load_model(model_path, model_modified_ns):
    del model_modified_ns
    import tensorflow as tf

    return tf.keras.models.load_model(
        model_path,
        compile=False,
        safe_mode=True,
    )


def predict_image(image_path):
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        return _predict_with_openai(
            image_path,
            api_key,
        )

    metadata = _read_model_metadata(MODEL_PATH, METRICS_PATH)
    if metadata is None:
        raise ModelNotVerifiedError(
            "A trained model with a matching evaluation report is unavailable."
        )

    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            input_array = np.asarray(image, dtype=np.float32)[np.newaxis, ...]
    except (OSError, ValueError) as exc:
        raise ValueError("The uploaded image could not be decoded for inference.") from exc

    try:
        model = _load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
        probabilities = np.asarray(model(input_array, training=False))[0]
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError("The verified model could not analyze this image.") from exc
    if (
        probabilities.ndim != 1
        or len(probabilities) != len(metadata["class_names"])
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(np.sum(probabilities), 1.0, atol=1e-3)
    ):
        raise RuntimeError("The model returned invalid class probabilities.")

    predicted_index = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_index])
    if not 0 <= confidence <= 1:
        raise RuntimeError("The model returned a confidence outside [0, 1].")
    return {
        "category": metadata["class_names"][predicted_index],
        "confidence": confidence,
        "note": None,
    }
