URVARA - integrated website + AI models

This package combines the original URVARA website and its original 25-class
multi-crop model with Claude's separately trained 10-class tomato model.

Run locally:
  python -m venv .venv
  Activate the environment, then:
  pip install -r requirements.txt
  python app.py
  Open http://127.0.0.1:5000

Model routing:
- Choose Tomato in Leaf Check to use urvara_model/urvara_leaf.keras.
- Choose Auto or another crop to use the original embedded 25-class model.
- The tomato specialist's output is mapped into the website's existing class order.
- /health reports whether the tomato specialist loaded successfully.

Important:
- The Tomato Target Spot label is mapped to the existing Septoria/leaf-spot
  display class because the original website has no Target Spot class. This is
  a compatibility mapping, not a claim that the diseases are identical.
- PlantWild data has a CC BY-NC-ND 4.0 non-commercial restriction. Review the
  dataset licence before any commercial deployment.
- Model performance has not been independently revalidated by this integration.
- The included .tflite file is retained for future Android integration; this
  Flask integration currently uses the .keras model for tomato predictions.
