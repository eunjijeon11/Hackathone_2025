from flask import Flask, request, jsonify, render_template
from datetime import datetime
import base64, os
from transformers import Qwen3VLMoeForConditionalGeneration, AutoProcessor
import torch


app = Flask(__name__)

@app.route("/camera")
def camera():
    return render_template("camera.html")

@app.route("/upload", methods=["POST"])
def upload():
    data = request.json or {}
    img_b64 = data.get("image_base64", "")
    if not img_b64.startswith("data:image"):
        return jsonify({"ok": False, "message": "이미지 형식이 아닙니다"}), 400

    header, b64data = img_b64.split(",", 1)
    binary = base64.b64decode(b64data)
    os.makedirs("captures", exist_ok=True)
    fname = f"captures/capture_{datetime.now().strftime('%Y%m%d_%H%M%S%f')}.jpg"
    with open(fname, "wb") as f:
        f.write(binary)
    return jsonify({"ok": True, "message": f"{fname} 저장 완료", "file": fname})

@app.route("/analyze", methods=["GET"])
def analyze():
    # 데모용: 실제 모델 대신 고정 문구 반환
    
    output_text = "Hello World"
    
    return jsonify({"ok": True, "message": output_text})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False)
