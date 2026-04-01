# Crop Disease Detection Web Application

This project is a simple end-to-end crop disease detection web application built with:

- Python
- TensorFlow / Keras
- Flask
- HTML / CSS

It allows you to upload a crop leaf image, runs a CNN model to classify potential diseases, and returns the **top prediction plus alternative candidates** (top‑k) with confidence scores.

If `model/crop_model.keras` is missing, the app **still starts** and shows a clear message so you can train or copy the model file first.

## Project Structure

```text
crop-disease-app/
├── model/
│   ├── train.py          # Model training script
│   ├── predict.py        # Inference helper for single-image prediction
│   └── crop_model.keras  # Trained Keras model (generated after training)
│
├── app.py                # Flask application entry point
├── templates/
│   └── index.html        # Frontend UI template
├── static/
│   └── uploads/          # Uploaded images (tracked empty via .gitkeep)
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## 1. Environment Setup

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On macOS/Linux
```

Install dependencies:

```bash
pip install -r requirements.txt
```

> Note: TensorFlow can be heavy and may require specific hardware/drivers. Refer to the official TensorFlow install docs if you encounter issues.

## 2. Preparing the Dataset

Place your dataset under the `dataset/` directory inside `crop-disease-app/` with the following structure:

```text
dataset/
├── class_name_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── class_name_2/
│   ├── image3.jpg
│   └── ...
└── ...
```

- Each subfolder name (e.g. `class_name_1`) is treated as a label.
- All images inside a class folder should belong to that class.

## 3. Training the Model

From the `crop-disease-app/` directory:

```bash
python -m model.train
```

This will:

- Load the dataset using Keras `ImageDataGenerator`
- Build and train a CNN model
- Save:
  - `model/crop_model.keras` — the trained model
  - `model/class_indices.json` — mapping from class names to numeric indices

## 4. Running Single-Image Prediction (CLI)

After training, you can test inference directly:

```bash
python -m model.predict path/to/leaf_image.jpg
```

This will print:

- Predicted class label
- Confidence score

## 5. Running the Web Application

From the `crop-disease-app/` directory:

```bash
python app.py
```

Then open your browser at:

```text
http://localhost:5000
```

Workflow:

1. Go to the homepage.
2. Upload a crop leaf image (JPG or PNG).
3. Click **Detect Disease**.
4. The page will display:
   - Top predicted class and confidence (with a visual bar)
   - Additional ranked candidates when more than one class exists
   - The uploaded image preview

Uploaded files are saved under `static/uploads/` with unique filenames. The folder is created automatically at runtime if it does not exist.

### Health check

`GET /health` returns JSON, for example:

```json
{"status": "ok", "model_loaded": true, "num_classes": 3}
```

### Security

- Uploads are limited to **5 MB** and common image extensions.
- Forms use **CSRF protection** (Flask-WTF). Do not remove the hidden `csrf_token` field from the template.

## 6. Notes and Recommendations

- For production deployment, use a WSGI server (e.g. `gunicorn` or `uwsgi`) instead of `flask run` or `python app.py`.
- Configure a secure `FLASK_SECRET_KEY` environment variable in production:

  ```bash
  set FLASK_SECRET_KEY=your-strong-secret-key  # Windows
  # export FLASK_SECRET_KEY=your-strong-secret-key  # macOS/Linux
  ```

- A `.gitignore` file excludes virtualenvs, `static/uploads/*`, and large `*.keras` checkpoints from accidental commits.
- Consider adding model versioning, monitoring, and stricter input validation if deploying in a real-world setting.
- For local debugging, enable Flask debug mode explicitly:

  ```bash
  set FLASK_DEBUG=true  # Windows
  # export FLASK_DEBUG=true  # macOS/Linux
  ```

