"""
Depth 전용 서버 (GPU 1)
포트: 5001
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import cv2
import torch
import numpy as np
import os
import sys
from threading import Thread
import subprocess
import warnings

# Depth Anything V2 모듈 임포트
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'Depth-Anything-V2'))
from depth_anything_v2.dpt import DepthAnythingV2

warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # CORS 활성화

# Depth 설정
DEPTH_MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
}

DEPTH_ENCODER = 'vits'
DEPTH_CHECKPOINT_PATH = 'Depth-Anything-V2/checkpoints/depth_anything_v2_vits.pth'
DEPTH_INPUT_SIZE = 256
USE_LOW_RES_INPUT = True
DISTANCE_THRESHOLD = 0.7
WARNING_PIXEL_RATIO = 0.15

print("=" * 60)
print("Depth 전용 서버 시작 (GPU 1)")
print("=" * 60)

# GPU 1 사용
DEVICE = 'cuda:0'  # 이 프로세스에서는 0번으로 보임
torch.cuda.set_device(0)

# Depth 모델 로드
depth_model = DepthAnythingV2(**DEPTH_MODEL_CONFIGS[DEPTH_ENCODER])
depth_model.load_state_dict(torch.load(DEPTH_CHECKPOINT_PATH, map_location='cpu'))
depth_model = depth_model.to(DEVICE).eval()
print(f"✓ Depth 모델 로드 완료 (GPU 1)")

# 속도 측정
import time
test_img = np.random.randint(0, 255, (360, 480, 3), dtype=np.uint8)
_ = depth_model.infer_image(test_img, input_size=DEPTH_INPUT_SIZE)
print("워밍업 완료")

times = []
for i in range(10):
    start_time = time.time()
    _ = depth_model.infer_image(test_img, input_size=DEPTH_INPUT_SIZE)
    elapsed = (time.time() - start_time) * 1000
    times.append(elapsed)

DEPTH_INFERENCE_TIME = 500
print(f"✓ 권장 캡처 간격: {DEPTH_INFERENCE_TIME}ms")
print("=" * 60)


def analyze_depth(depth_map):
    """Depth map 분석"""
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    close_pixels = depth_normalized > DISTANCE_THRESHOLD
    close_ratio = close_pixels.sum() / depth_normalized.size
    warning = close_ratio > WARNING_PIXEL_RATIO
    
    return {
        'warning': warning,
        'close_ratio': float(close_ratio),
        'min_depth': float(depth_normalized.min()),
        'mean_depth': float(depth_normalized.mean()),
        'max_depth': float(depth_normalized.max())
    }


def save_depth_visualization(depth_map):
    """Depth map을 base64로 변환"""
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    depth_normalized = (depth_normalized * 255).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
    _, buffer = cv2.imencode('.jpg', depth_colored, [cv2.IMWRITE_JPEG_QUALITY, 60])
    depth_b64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{depth_b64}"


def play_warning_sound():
    """경고음 재생"""
    try:
        for _ in range(3):
            subprocess.run(['beep', '-f', '1000', '-l', '200'], 
                         stdout=subprocess.DEVNULL, 
                         stderr=subprocess.DEVNULL)
    except:
        try:
            print('\a' * 3)
        except:
            pass


@app.route("/analyze_depth", methods=["POST"])
def analyze_depth_endpoint():
    """Depth 분석"""
    data = request.json or {}
    img_b64 = data.get("image_base64", "")
    
    if not img_b64:
        return jsonify({"ok": False, "message": "이미지가 없습니다"}), 400
    
    try:
        # 이미지 디코딩
        header, b64data = img_b64.split(",", 1)
        binary = base64.b64decode(b64data)
        img = cv2.imdecode(np.frombuffer(binary, np.uint8), cv2.IMREAD_COLOR)
        
        # 리사이즈
        if USE_LOW_RES_INPUT:
            h, w = img.shape[:2]
            if w > 320:
                scale = 320 / w
                new_w, new_h = 320, int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Depth 추론
        depth_map = depth_model.infer_image(img, input_size=DEPTH_INPUT_SIZE)
        depth_result = analyze_depth(depth_map)
        depth_b64 = save_depth_visualization(depth_map)
        
        # 경고음
        if depth_result['warning']:
            Thread(target=play_warning_sound, daemon=True).start()
        
        return jsonify({
            "ok": True,
            "depth": {
                'warning': bool(depth_result['warning']),
                'close_ratio': float(depth_result['close_ratio']),
                'min_depth': float(depth_result['min_depth']),
                'mean_depth': float(depth_result['mean_depth']),
                'max_depth': float(depth_result['max_depth']),
                'depth_image_base64': depth_b64
            }
        })
    except Exception as e:
        print(f"Depth 분석 오류: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/get_timing")
def get_timing():
    """타이밍 정보"""
    return jsonify({"inference_time_ms": DEPTH_INFERENCE_TIME})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=True)

