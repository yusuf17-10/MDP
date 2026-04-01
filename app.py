from __future__ import annotations

import logging
import os

# Quieter TensorFlow startup logs (must be set before importing TensorFlow).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pathlib import Path
from typing import Optional
from uuid import uuid4

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from flask_wtf.csrf import CSRFProtect
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from model.predict import CropDiseasePredictor, try_load_default_predictor

# ===============================
# LOGGING
# ===============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ===============================
# CONFIG
# ===============================

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_SIZE_MB = 5
TOP_K_PREDICTIONS = 3

csrf = CSRFProtect()


# ===============================
# HELPERS
# ===============================


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def unique_filename(original: str) -> str:
    """Return *original* with a random 8-char hex suffix to prevent overwrites."""
    stem = Path(secure_filename(original)).stem
    suffix = Path(secure_filename(original)).suffix
    return f"{stem}_{uuid4().hex[:8]}{suffix}"


# ===============================
# APP FACTORY
# ===============================


def create_app(predictor: Optional[CropDiseasePredictor] = None) -> Flask:
    app = Flask(__name__)

    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    app.config.setdefault("WTF_CSRF_TIME_LIMIT", None)

    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

    csrf.init_app(app)

    if predictor is not None:
        _predictor: Optional[CropDiseasePredictor] = predictor
        _load_error: Optional[str] = None
    else:
        _predictor, _load_error = try_load_default_predictor()

    if _predictor is not None:
        log.info("Predictor ready — %d classes loaded.", _predictor.num_classes)
    else:
        log.warning("Predictor not loaded: %s", _load_error)

    @app.context_processor
    def inject_model_state():
        return {
            "model_ready": _predictor is not None,
            "model_error": _load_error,
        }

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html")

    @app.route("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": _predictor is not None,
                "num_classes": _predictor.num_classes if _predictor else 0,
            }
        )

    @app.route("/predict", methods=["POST"])
    def predict_route():
        if _predictor is None:
            flash(_load_error or "Model is not available.", "error")
            return redirect(url_for("index"))

        if "file" not in request.files:
            flash("No file part in the request.", "error")
            return redirect(url_for("index"))

        file = request.files["file"]

        if not file.filename:
            flash("No file selected.", "error")
            return redirect(url_for("index"))

        if not allowed_file(file.filename):
            flash("File type not allowed. Please upload a PNG, JPG, or JPEG image.", "error")
            return redirect(url_for("index"))

        fname = unique_filename(file.filename)
        save_path = UPLOAD_FOLDER / fname
        file.save(save_path)
        log.info("Saved upload: %s", save_path)

        try:
            result = _predictor.predict(save_path, top_k=TOP_K_PREDICTIONS)
            image_url = url_for("static", filename=f"uploads/{fname}")

            log.info(
                "Prediction: %s (%.2f%%) for %s",
                result.best.label,
                result.best.confidence * 100,
                fname,
            )

            return render_template(
                "index.html",
                result=result,
                image_url=image_url,
            )

        except Exception as exc:
            log.exception("Inference failed for %s", fname)
            save_path.unlink(missing_ok=True)
            return render_template(
                "index.html",
                error="An error occurred while analysing the image. Please try again.",
                debug_error=str(exc) if app.debug else None,
            )

    # ── Error handlers ────────────────────────────────────────────────────────

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge):
        flash(f"File too large. Maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB.", "error")
        return redirect(url_for("index"))

    @app.errorhandler(404)
    def handle_404(_exc):
        return render_template("index.html", error="Page not found."), 404

    @app.errorhandler(500)
    def handle_500(_exc):
        log.exception("Unhandled server error")
        return render_template("index.html", error="Internal server error."), 500

    return app


# ===============================
# ENTRY POINT
# ===============================

if __name__ == "__main__":
    flask_app = create_app()
    flask_app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "false").lower() == "true",
    )
