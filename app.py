"""
Servidor Flask — FreshScan v2 + ESP32
"""
import os, sys, base64
from pathlib import Path
from flask import Flask, render_template, request, jsonify

sys.path.insert(0, str(Path(__file__).parent / "src"))
from predictor import get_classifier

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
os.makedirs(str(Path(__file__).parent / "static" / "uploads"), exist_ok=True)

ALLOWED = {"png", "jpg", "jpeg", "webp", "bmp", "gif"}

# ── Estado compartido para ESP32 ──────────────────────────────
# Guarda el último resultado y si ya fue leído por el ESP32
esp32_state = {
    "class_raw":  "",
    "category":   "",
    "state_raw":  "",
    "confidence": 0.0,
    "new_result": False   # Se pone True al clasificar, False cuando ESP32 lo lee
}

def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED


@app.route("/")
def index():
    clf = get_classifier()
    return render_template("index.html", demo_mode=clf.is_demo)


@app.route("/predict/upload", methods=["POST"])
def predict_upload():
    if "image" not in request.files:
        return jsonify({"error": "No se recibió imagen"}), 400
    f = request.files["image"]
    if not f.filename or not allowed(f.filename):
        return jsonify({"error": "Formato no permitido"}), 400
    try:
        result = get_classifier().predict(f.read())
        _update_esp32_state(result)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict/base64", methods=["POST"])
def predict_base64():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No se recibió imagen"}), 400
    try:
        img_data = data["image"]
        if "," in img_data:
            img_data = img_data.split(",", 1)[1]
        result = get_classifier().predict(base64.b64decode(img_data))
        _update_esp32_state(result)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/esp32/estado")
def esp32_estado():
    """
    Endpoint que consulta el ESP32 cada 500ms.
    Retorna el último resultado y marca new_result=False
    para que el LED no se repita si no hay nueva detección.
    """
    global esp32_state
    response = dict(esp32_state)
    esp32_state["new_result"] = False   # Marcar como leído
    return jsonify(response)


@app.route("/status")
def status():
    clf = get_classifier()
    return jsonify({
        "demo_mode":      clf.is_demo,
        "num_classes":    len(clf.classes),
        "fruit_classes":  clf.fruit_classes,
        "veggie_classes": clf.veggie_classes,
        "version":        "2.1-ESP32"
    })


def _update_esp32_state(result):
    """Actualiza el estado que leerá el ESP32."""
    global esp32_state
    is_fruit = result["category"] == "fruta"
    if is_fruit:
        state_raw = result["fruit"]["state_raw"]
    else:
        state_raw = result["vegetable"]["state_raw"]

    esp32_state = {
        "class_raw":  result["class_raw"],
        "category":   result["category"],
        "state_raw":  state_raw,
        "confidence": result["confidence"],
        "new_result": True
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  FreshScan v2 + ESP32")
    print("  Web app : http://localhost:5000")
    print("  ESP32   : http://<TU-IP>:5000/esp32/estado")
    print("=" * 60)
    # host="0.0.0.0" es OBLIGATORIO para que el ESP32 pueda conectarse
    app.run(debug=True, host="0.0.0.0", port=5000)
