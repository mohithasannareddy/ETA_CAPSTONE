import hashlib
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from database import get_db_connection, init_db


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "database" / "livestock.db"
UPLOAD_DIR = BASE_DIR / "uploads"
PREVIEW_PHOTOS = (
    {
        "source": "brown_cow_swiss_alps.jpg",
        "animal_id": "PREVIEW-01",
        "name": "Swiss Brown Cow",
        "days_ago": 2,
        "demo_label": "Foot-and-mouth disease",
    },
    {
        "source": "cattle_maharashtra.jpg",
        "animal_id": "PREVIEW-02",
        "name": "Maharashtra Cattle",
        "days_ago": 1,
        "demo_label": "Healthy cattle",
    },
    {
        "source": "fleckvieh_cow.jpg",
        "animal_id": "PREVIEW-03",
        "name": "Fleckvieh Cow",
        "days_ago": 0,
        "demo_label": "Lumpy skin disease",
    },
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def seed_preview_data():
    init_db(DATABASE_PATH)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    sample_dir = BASE_DIR / "sample_photos"
    inserted = 0

    with get_db_connection(DATABASE_PATH) as connection:
        for item in PREVIEW_PHOTOS:
            source = sample_dir / item["source"]
            filename = f"preview_{item['source']}"
            destination = UPLOAD_DIR / filename
            if not source.is_file():
                raise FileNotFoundError(f"Preview photo is missing: {source}")
            if destination.exists():
                if sha256(source) != sha256(destination):
                    raise FileExistsError(
                        f"Refusing to overwrite a different upload: {destination}"
                    )
            else:
                shutil.copy2(source, destination)

            animal = connection.execute(
                "SELECT id, is_demo FROM animals WHERE animal_id = ?",
                (item["animal_id"],),
            ).fetchone()
            if animal and not animal["is_demo"]:
                raise ValueError(
                    f"Animal ID is already in use by a non-preview record: "
                    f"{item['animal_id']}"
                )
            if animal:
                animal_id = animal["id"]
            else:
                cursor = connection.execute(
                    """INSERT INTO animals
                       (animal_id, name, breed, age, owner_name, is_demo)
                       VALUES (?, ?, ?, 0, 'Project preview', 1)""",
                    (item["animal_id"], item["name"], "Sample photo"),
                )
                animal_id = cursor.lastrowid

            record = connection.execute(
                "SELECT is_demo FROM predictions WHERE image_filename = ?",
                (filename,),
            ).fetchone()
            if record and not record["is_demo"]:
                raise ValueError(
                    f"Image filename is already in use by a non-preview record: "
                    f"{filename}"
                )
            if record:
                if item.get("demo_label"):
                    connection.execute(
                        """UPDATE predictions SET demo_label = ?
                           WHERE image_filename = ? AND is_demo = 1""",
                        (item["demo_label"], filename),
                    )
                continue

            created_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(
                days=item["days_ago"]
            )
            connection.execute(
                """INSERT INTO predictions
                   (animal_fk, image_filename, status, is_demo, demo_label, created_at)
                   VALUES (?, ?, 'pending', 1, ?, ?)""",
                (
                    animal_id,
                    filename,
                    item.get("demo_label"),
                    created_at.strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            inserted += 1

    return inserted


if __name__ == "__main__":
    print(f"Added {seed_preview_data()} preview screening record(s).")
