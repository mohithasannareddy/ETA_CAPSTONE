import sqlite3
from contextlib import contextmanager
from pathlib import Path


def init_db(database_path):
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS animals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                animal_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                breed TEXT NOT NULL,
                age REAL NOT NULL CHECK (age >= 0 AND age <= 100),
                owner_name TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0, 1)),
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                animal_fk INTEGER REFERENCES animals(id) ON DELETE SET NULL,
                image_filename TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0, 1)),
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'completed', 'failed')),
                category TEXT CHECK (
                    category IS NULL OR category IN (
                        'Foot-and-mouth disease',
                        'Healthy cattle',
                        'Lumpy skin disease'
                    )
                ),
                demo_label TEXT CHECK (
                    demo_label IS NULL OR demo_label IN (
                        'Foot-and-mouth disease',
                        'Healthy cattle',
                        'Lumpy skin disease'
                    )
                ),
                model_note TEXT,
                confidence REAL CHECK (
                    confidence IS NULL OR (confidence >= 0 AND confidence <= 1)
                ),
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_predictions_created_at
                ON predictions(created_at DESC);
            """
        )
        for table in ("animals", "predictions"):
            columns = {
                row[1] for row in connection.execute(f"PRAGMA table_info({table})")
            }
            if "is_demo" not in columns:
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN is_demo INTEGER NOT NULL "
                    "DEFAULT 0 CHECK (is_demo IN (0, 1))"
                )
            if table == "predictions" and "demo_label" not in columns:
                connection.execute(
                    """ALTER TABLE predictions ADD COLUMN demo_label TEXT CHECK (
                        demo_label IS NULL OR demo_label IN (
                            'Foot-and-mouth disease',
                            'Healthy cattle',
                            'Lumpy skin disease'
                        )
                    )"""
                )
            if table == "predictions" and "model_note" not in columns:
                connection.execute(
                    "ALTER TABLE predictions ADD COLUMN model_note TEXT"
                )
    finally:
        connection.close()


@contextmanager
def get_db_connection(database_path):
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def add_animal(database_path, values):
    with get_db_connection(database_path) as connection:
        cursor = connection.execute(
            """INSERT INTO animals (animal_id, name, breed, age, owner_name)
               VALUES (?, ?, ?, ?, ?)""",
            (
                values["animal_id"], values["name"], values["breed"],
                values["age"], values["owner_name"],
            ),
        )
        return cursor.lastrowid


def update_animal(database_path, animal_pk, values):
    with get_db_connection(database_path) as connection:
        cursor = connection.execute(
            """UPDATE animals
               SET animal_id = ?, name = ?, breed = ?, age = ?, owner_name = ?
               WHERE id = ?""",
            (
                values["animal_id"], values["name"], values["breed"],
                values["age"], values["owner_name"], animal_pk,
            ),
        )
        return cursor.rowcount == 1


def delete_animal(database_path, animal_pk):
    with get_db_connection(database_path) as connection:
        cursor = connection.execute("DELETE FROM animals WHERE id = ?", (animal_pk,))
        return cursor.rowcount == 1


def get_animal(database_path, animal_pk):
    with get_db_connection(database_path) as connection:
        return connection.execute(
            "SELECT * FROM animals WHERE id = ?", (animal_pk,)
        ).fetchone()


def get_predictions(database_path, limit=None):
    query = """
        SELECT p.*, a.animal_id AS animal_code, a.name AS animal_name
        FROM predictions p
        LEFT JOIN animals a ON a.id = p.animal_fk
        ORDER BY p.created_at DESC, p.id DESC
    """
    params = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)
    with get_db_connection(database_path) as connection:
        return connection.execute(query, params).fetchall()


def get_prediction(database_path, prediction_pk):
    with get_db_connection(database_path) as connection:
        return connection.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_pk,)
        ).fetchone()


def get_dashboard_data(database_path):
    with get_db_connection(database_path) as connection:
        total_animals = connection.execute(
            "SELECT COUNT(*) FROM animals WHERE is_demo = 0"
        ).fetchone()[0]
        totals = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
                   SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed
            FROM predictions
            WHERE is_demo = 0
            """
        ).fetchone()
        categories = connection.execute(
            """SELECT category, COUNT(*) AS count
               FROM predictions
               WHERE is_demo = 0 AND status = 'completed' AND category IS NOT NULL
               GROUP BY category"""
        ).fetchall()
    return {
        "total_animals": total_animals,
        "total_screenings": totals["total"] or 0,
        "pending_predictions": totals["pending"] or 0,
        "completed_predictions": totals["completed"] or 0,
        "category_counts": {row["category"]: row["count"] for row in categories},
        "recent_activity": get_predictions(database_path, limit=6),
    }
