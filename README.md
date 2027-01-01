# URVARA — Render deployment package

## Deploy on Render
- Connect this GitHub repository.
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 300 app:app`
- Health check path: `/health`

This package expects `app.py`, `requirements.txt`, `static/`, and `urvara_model/` at the repository root.

## Local run
`pip install -r requirements.txt`
`python app.py`
Open http://127.0.0.1:5000

## Important
The model/data licence file is included. Review all dataset and model licences before commercial use. The PlantWild dataset has a CC BY-NC-ND 4.0 non-commercial restriction. Model performance has not been independently revalidated.
