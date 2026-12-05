# Smart Livestock Health & Disease Risk Analyzer

A local-first Flask and SQLite application for cattle records, image screening,
activity summaries, and CSV reports. Image screening can use a locally trained
MobileNetV2 model with a matching evaluation report or optional OpenAI vision
screening with per-upload consent.

> AI image screening is experimental, not a veterinary diagnosis. Consult a
> veterinarian about health concerns.

## Features

- Dashboard with real animal and screening counts, recent activity, and
  completed category counts (not estimated).
- Animal create, read, update, and delete, with screening history retained if
  an animal is removed.
- JPG, PNG, and WEBP image upload with browser preview, server-side content
  verification, an 8 MB limit, and screening history.
- Experimental image classifications, raw model confidence, image, and next
  steps when a matching trained model and evaluation report are installed.
- Pending screenings can be retried from their result page after a verified
  model becomes available.
- Optional OpenAI visual screening requires an API key in the environment and
  explicit consent for each uploaded image. It does not report a confidence score.
- Run `python seed_preview_data.py` to add clearly labeled, attributed sample
  images to the dashboard activity and screening history. Preview rows are
  excluded from real animal/screening totals. One row has a fictional demo
  disease label, clearly separated from AI classifications.
- Pending and failed analysis records remain distinct from model results.
- CSV summary report.
- SQLite initialization on application startup and parameterized SQL.

## Requirements and run

Python 3.10 or later is recommended. From this project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. To use a persistent Flask session secret, set
`FLASK_SECRET_KEY` in the environment before launching. The app binds to
localhost and has Flask's debug mode disabled.

To enable OpenAI visual screening, set `OPENAI_API_KEY` in the environment
before starting the app. Do not put the key in source code or share it in chat.
Each upload requires explicit consent before its image is sent to OpenAI. The
optional `OPENAI_MODEL` variable defaults to `gpt-4.1-mini`.

## Database and routes

The SQLite file is created automatically at `database/livestock.db`. To inspect
the schema using Python's built-in SQLite module:

```powershell
python -c "import sqlite3; c=sqlite3.connect('database/livestock.db'); print(c.execute(\"SELECT name, sql FROM sqlite_master WHERE type='table'\").fetchall()); c.close()"
```

Main routes: `/dashboard`, `/detection`, `/animals`, `/history`,
`/health-records`, `/reports`, and `/reports/export.csv`.

Run the application checks with:

```powershell
python -m unittest discover -s tests -v
```

## AI training and limitations

The public [LumpySkinDisease_DataHub dataset](https://zenodo.org/records/11003967)
is licensed CC BY 4.0. It supports the labels present in that dataset; it does
not provide a Foot-and-Mouth Disease class. Do not mix unrelated image sources
to create a three-class model without checking for source leakage and obtaining
independent evaluation data. Include attribution when redistributing derived
data or results.

To train from a locally extracted, class-folder dataset (folder names must
identify Healthy/Normal and/or Lumpy Skin; FMD is optional only when present):

```powershell
python train_model.py --data-dir "C:\path\to\extracted\dataset"
```

Training removes exact duplicate images and creates train, validation, and
held-out test splits grouped by image SHA-256. It saves a MobileNetV2 model and
an evaluation JSON in `model\`. The app uses the model only when the JSON
matches its SHA-256. It reports accuracy, balanced accuracy, per-class
precision/recall, and confusion matrix.

Model confidence is the maximum softmax score, not a calibrated probability of
disease. The dataset is limited and has not been externally or clinically
validated; results are informational only and never replace veterinary care.
If the model or its evaluation report is absent or mismatched, uploaded images
are saved as pending and no prediction is shown.
