import csv
import io
import logging
import os
import uuid
import warnings
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from database import (
    add_animal,
    delete_animal,
    get_animal,
    get_dashboard_data,
    get_db_connection,
    get_prediction,
    get_predictions,
    init_db,
    update_animal,
)
from predict import ModelNotVerifiedError, get_model_status, predict_image


BASE_DIR = Path(__file__).resolve().parent
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_PIXELS = 20_000_000
CATEGORY_NAMES = {
    0: "Foot-and-mouth disease",
    1: "Healthy cattle",
    2: "Lumpy skin disease",
}
DISEASE_GUIDANCE = {
    "Healthy cattle": {
        "information": (
            "The image was classified as Healthy among the model's supported "
            "classes. This does not rule out illness or conditions outside its training data."
        ),
        "next_steps": (
            "Continue routine observation. Contact a veterinarian if the animal "
            "shows lesions, fever, appetite changes, lameness, or other concerns."
        ),
    },
    "Lumpy skin disease": {
        "information": (
            "The image was classified as consistent with Lumpy Skin Disease by "
            "the experimental image model. Other skin conditions can look similar."
        ),
        "next_steps": (
            "Separate the animal from the herd if feasible and contact a "
            "veterinarian promptly for examination and local reporting guidance."
        ),
    },
    "Foot-and-mouth disease": {
        "information": (
            "The image was classified as consistent with Foot-and-Mouth Disease "
            "by the experimental image model. Suspected FMD requires urgent professional assessment."
        ),
        "next_steps": (
            "Avoid moving the animal or herd, limit contact, and contact a "
            "veterinarian or local animal-health authority immediately."
        ),
    },
}

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or uuid.uuid4().hex,
    MAX_CONTENT_LENGTH=8 * 1024 * 1024,
    UPLOAD_FOLDER=str(BASE_DIR / "uploads"),
    DATABASE=str(BASE_DIR / "database" / "livestock.db"),
)
logging.basicConfig(level=logging.INFO)
Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
init_db(app.config["DATABASE"])


def validate_image(file_storage):
    """Decode and verify an uploaded image without invoking any ML model."""
    original_name = secure_filename(file_storage.filename or "")
    suffix = Path(original_name).suffix.lower()
    if not original_name or suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Choose a JPG, PNG, or WEBP image.")

    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    if size == 0:
        raise ValueError("The selected image is empty.")
    if size > app.config["MAX_CONTENT_LENGTH"]:
        raise ValueError("The image must be 8 MB or smaller.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(file_storage.stream)
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("The image content must be JPG, PNG, or WEBP.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("The image dimensions are too large.")
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("The uploaded file is not a valid, safe image.") from exc
    finally:
        file_storage.stream.seek(0)
    return suffix


@app.route("/")
def index():
    return redirect(url_for("dashboard"))


@app.route("/dashboard")
def dashboard():
    data = get_dashboard_data(app.config["DATABASE"])
    data["model_status"] = get_model_status()
    return render_template("dashboard.html", data=data)


@app.route("/detection", methods=["GET", "POST"])
def detection():
    model_status = get_model_status()
    animals = []
    with get_db_connection(app.config["DATABASE"]) as connection:
        animals = connection.execute(
            "SELECT id, animal_id, name FROM animals WHERE is_demo = 0 ORDER BY animal_id"
        ).fetchall()

    if request.method == "POST":
        image_file = request.files.get("image")
        animal_id = request.form.get("animal_id", "").strip()
        if image_file is None or not image_file.filename:
            flash("Select an image to start a screening record.", "error")
            return render_template(
                "detection.html", animals=animals, model_status=model_status
            )
        if model_status.get("provider") == "openai" \
                and request.form.get("openai_consent") != "on":
            flash(
                "Confirm that this image may be sent to OpenAI for analysis.",
                "error",
            )
            return render_template(
                "detection.html", animals=animals, model_status=model_status
            )
        if animal_id:
            if not animal_id.isdigit() or not get_animal(
                app.config["DATABASE"], int(animal_id)
            ):
                flash("Select a valid animal record, or leave it unassigned.", "error")
                return render_template(
                    "detection.html", animals=animals, model_status=model_status
                )

        try:
            suffix = validate_image(image_file)
        except ValueError as exc:
            flash(str(exc), "error")
            return render_template(
                "detection.html", animals=animals, model_status=model_status
            )

        filename = f"{uuid.uuid4().hex}{suffix}"
        destination = Path(app.config["UPLOAD_FOLDER"]) / filename
        image_file.save(destination)
        prediction = None
        status = "pending"
        if model_status["ready"]:
            try:
                prediction = predict_image(destination)
                status = "completed"
            except (
                ModelNotVerifiedError,
                ImportError,
                OSError,
                ValueError,
                RuntimeError,
            ):
                status = "failed"
                app.logger.exception("Unable to analyze uploaded screening image")

        try:
            with get_db_connection(app.config["DATABASE"]) as connection:
                cursor = connection.execute(
                    """INSERT INTO predictions
                       (animal_fk, image_filename, status, category, confidence, model_note)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        int(animal_id) if animal_id else None,
                        filename,
                        status,
                        prediction["category"] if prediction else None,
                        prediction["confidence"] if prediction else None,
                        prediction.get("note") if prediction else None,
                    ),
                )
                prediction_id = cursor.lastrowid
        except Exception:
            destination.unlink(missing_ok=True)
            app.logger.exception("Unable to save screening record")
            flash("The screening record could not be saved. Please try again.", "error")
            return render_template("detection.html", animals=animals), 500

        if status == "completed":
            return redirect(url_for("screening_result", prediction_pk=prediction_id))
        if status == "failed":
            flash(
                "The image was saved, but model analysis failed. No disease result "
                "was recorded; please try again or consult a veterinarian.",
                "error",
            )
            return redirect(url_for("history"))

        flash(
            "Image saved as a screening record. No evaluated model is available, "
            "so no prediction was made.",
            "success",
        )
        return redirect(url_for("history"))

    return render_template(
        "detection.html", animals=animals, model_status=model_status
    )


@app.route("/animals", methods=["GET", "POST"])
def animals():
    if request.method == "POST":
        values, error = animal_form_values()
        if error:
            flash(error, "error")
        else:
            try:
                add_animal(app.config["DATABASE"], values)
                flash("Animal record added.", "success")
                return redirect(url_for("animals"))
            except Exception as exc:
                if "UNIQUE constraint failed" in str(exc):
                    flash("That animal ID is already registered.", "error")
                else:
                    app.logger.exception("Unable to add animal")
                    flash("The animal record could not be saved.", "error")

    with get_db_connection(app.config["DATABASE"]) as connection:
        animal_records = connection.execute(
            "SELECT * FROM animals WHERE is_demo = 0 ORDER BY created_at DESC"
        ).fetchall()
    return render_template("animals.html", animals=animal_records)


@app.route("/animals/<int:animal_pk>/edit", methods=["GET", "POST"])
def edit_animal(animal_pk):
    animal = get_animal(app.config["DATABASE"], animal_pk)
    if animal is None:
        abort(404)
    if request.method == "POST":
        values, error = animal_form_values()
        if error:
            flash(error, "error")
        else:
            try:
                update_animal(app.config["DATABASE"], animal_pk, values)
                flash("Animal record updated.", "success")
                return redirect(url_for("animals"))
            except Exception as exc:
                if "UNIQUE constraint failed" in str(exc):
                    flash("That animal ID is already registered.", "error")
                else:
                    app.logger.exception("Unable to update animal")
                    flash("The animal record could not be updated.", "error")
    return render_template("animals.html", animals=[], editing=animal)


@app.route("/animals/<int:animal_pk>/delete", methods=["POST"])
def remove_animal(animal_pk):
    if not delete_animal(app.config["DATABASE"], animal_pk):
        abort(404)
    flash("Animal removed. Its screening history has been retained.", "success")
    return redirect(url_for("animals"))


def animal_form_values():
    animal_id = request.form.get("animal_id", "").strip()
    name = request.form.get("name", "").strip()
    breed = request.form.get("breed", "").strip()
    owner_name = request.form.get("owner_name", "").strip()
    age_text = request.form.get("age", "").strip()
    if not all((animal_id, name, breed, owner_name, age_text)):
        return None, "Complete all animal fields."
    try:
        age = float(age_text)
        if not 0 <= age <= 100:
            raise ValueError
    except ValueError:
        return None, "Age must be a number between 0 and 100 years."
    if any(len(value) > limit for value, limit in (
        (animal_id, 64), (name, 120), (breed, 120), (owner_name, 120)
    )):
        return None, "One or more fields exceed the allowed length."
    return {
        "animal_id": animal_id,
        "name": name,
        "breed": breed,
        "age": age,
        "owner_name": owner_name,
    }, None


@app.route("/history")
def history():
    records = get_predictions(app.config["DATABASE"])
    return render_template(
        "history.html",
        predictions=records,
        disease_guidance=DISEASE_GUIDANCE,
        model_status=get_model_status(),
    )


@app.route("/health-records")
def health_records():
    records = get_predictions(app.config["DATABASE"])
    return render_template(
        "history.html",
        predictions=records,
        health_records=True,
        disease_guidance=DISEASE_GUIDANCE,
        model_status=get_model_status(),
    )


@app.route("/screening/<int:prediction_pk>")
def screening_result(prediction_pk):
    prediction = get_prediction(app.config["DATABASE"], prediction_pk)
    if prediction is None:
        abort(404)
    return render_template(
        "screening_result.html",
        prediction=prediction,
        guidance=DISEASE_GUIDANCE.get(prediction["category"]),
        model_status=get_model_status(),
    )


@app.route("/screening/<int:prediction_pk>/retry", methods=["POST"])
def retry_screening(prediction_pk):
    prediction = get_prediction(app.config["DATABASE"], prediction_pk)
    if prediction is None:
        abort(404)
    if prediction["is_demo"]:
        flash("Preview images are not analyzed or recorded as real screenings.", "error")
        return redirect(url_for("screening_result", prediction_pk=prediction_pk))
    if prediction["status"] != "pending":
        flash("Only pending screenings can be analyzed again.", "error")
        return redirect(url_for("screening_result", prediction_pk=prediction_pk))

    model_status = get_model_status()
    if model_status.get("provider") == "openai" \
            and request.form.get("openai_consent") != "on":
        flash(
            "Confirm that this image may be sent to OpenAI for analysis.",
            "error",
        )
        return redirect(url_for("screening_result", prediction_pk=prediction_pk))
    if not model_status["ready"]:
        flash(
            "No AI provider is configured yet. This screening remains pending "
            "until a verified local model or OpenAI API key is available.",
            "error",
        )
        return redirect(url_for("screening_result", prediction_pk=prediction_pk))

    image_path = Path(app.config["UPLOAD_FOLDER"]) / prediction["image_filename"]
    try:
        result = predict_image(image_path)
    except (ModelNotVerifiedError, ImportError, OSError, ValueError, RuntimeError):
        app.logger.exception("Unable to retry screening image analysis")
        with get_db_connection(app.config["DATABASE"]) as connection:
            connection.execute(
                """UPDATE predictions SET status = 'failed'
                   WHERE id = ? AND status = 'pending'""",
                (prediction_pk,),
            )
        flash(
            "The image was saved, but model analysis failed. No disease result "
            "was recorded; please try again or consult a veterinarian.",
            "error",
        )
        return redirect(url_for("screening_result", prediction_pk=prediction_pk))

    with get_db_connection(app.config["DATABASE"]) as connection:
        cursor = connection.execute(
            """UPDATE predictions
               SET status = 'completed', category = ?, confidence = ?, model_note = ?
               WHERE id = ? AND status = 'pending'""",
            (
                result["category"],
                result["confidence"],
                result.get("note"),
                prediction_pk,
            ),
        )
    if cursor.rowcount:
        flash("AI screening completed. The result is experimental, not a diagnosis.", "success")
    else:
        flash("This screening was already updated.", "success")
    return redirect(url_for("screening_result", prediction_pk=prediction_pk))


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/reports")
def reports():
    data = get_dashboard_data(app.config["DATABASE"])
    return render_template("reports.html", data=data)


@app.route("/reports/export.csv")
def export_report():
    data = get_dashboard_data(app.config["DATABASE"])
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Registered animals", data["total_animals"]])
    writer.writerow(["Screening records", data["total_screenings"]])
    writer.writerow(["AI predictions completed", data["completed_predictions"]])
    writer.writerow(["AI analysis pending", data["pending_predictions"]])
    for category in CATEGORY_NAMES.values():
        writer.writerow([category, data["category_counts"].get(category, 0)])
    response = app.response_class(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=livestock-report.csv"},
    )
    return response


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    flash("The selected file exceeds the 8 MB upload limit.", "error")
    return redirect(url_for("detection")), 413


@app.errorhandler(404)
def not_found(_error):
    return render_template("index.html", page_title="Page not found", not_found=True), 404


@app.errorhandler(500)
def internal_error(error):
    app.logger.error("Unhandled application error: %s", error)
    return render_template("index.html", page_title="Application error", server_error=True), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
