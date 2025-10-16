from flask import Flask, request, jsonify, render_template, send_from_directory
from datetime import datetime
import base64, os, sys
from transformers import Qwen3VLMoeForConditionalGeneration, AutoProcessor
import torch
import cv2
import numpy as np
from threading import Thread
import subprocess
import warnings

# Depth Anything V2 모듈 임포트
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'Depth-Anything-V2'))
from depth_anything_v2.dpt import DepthAnythingV2

# 경고 메시지 억제
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# 빠른 데모용: Surveillance 모델 제어 (Depth는 항상 실행됨)
FAST_MODE = False  # 두 GPU 사용으로 병렬 처리 가능

# Depth Anything V2 설정
DEPTH_MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}

# 거리 임계값 설정 (depth 값이 높을수록 가까움)
DISTANCE_THRESHOLD = 0.7  # 정규화된 depth 값 기준 (0~1)
WARNING_PIXEL_RATIO = 0.15  # 전체 픽셀의 15% 이상이 임계값 이상이면 경고

# Depth 모델 선택 (vits: 빠름, vitb: 중간, vitl: 느리지만 정확)
DEPTH_ENCODER = 'vits'
DEPTH_CHECKPOINT_PATH = 'Depth-Anything-V2/checkpoints/depth_anything_v2_{}.pth'.format(DEPTH_ENCODER)

# 성능 최적화 설정
DEPTH_INPUT_SIZE = 256  # 추론 해상도 (518 → 256으로 낮춤, 속도 4배 향상)
SAVE_DEPTH_TO_FILE = False  # 파일 저장 비활성화 (I/O 병목 제거)
USE_LOW_RES_INPUT = True  # 입력 이미지 해상도 낮추기

print("=" * 60)
print("Depth Anything V2 통합 시각장애인 보조 시스템 초기화 중...")
print("=" * 60)

# Depth 추론 시간 측정을 위한 변수
DEPTH_INFERENCE_TIME = 100  # 기본값 (ms)

# Depth Anything V2 모델 로드
try:
    # CUDA 디바이스 설정
    if torch.cuda.is_available():
        DEVICE = 'cuda:0'
        torch.cuda.set_device(0)
    else:
        DEVICE = 'cpu'
    print(f"디바이스: {DEVICE}")
    
    depth_model = DepthAnythingV2(**DEPTH_MODEL_CONFIGS[DEPTH_ENCODER])
    
    checkpoint_path = os.path.join(os.path.dirname(__file__), DEPTH_CHECKPOINT_PATH)
    if os.path.exists(checkpoint_path):
        depth_model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        print(f"✓ Depth Anything V2 ({DEPTH_ENCODER}) 모델 로드 완료")
    else:
        print(f"⚠ 체크포인트 파일이 없습니다: {checkpoint_path}")
        print(f"다운로드 링크: https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_{DEPTH_ENCODER}.pth")
        depth_model = None
    
    if depth_model:
        depth_model = depth_model.to(DEVICE).eval()
        
        # 속도 측정
        print("\n" + "=" * 60)
        print("Depth 추론 속도 측정 중...")
        print("=" * 60)
        
        import time
        
        # 테스트 이미지 생성 (랜덤)
        test_img = np.random.randint(0, 255, (360, 480, 3), dtype=np.uint8)
        
        # 워밍업 (1회)
        _ = depth_model.infer_image(test_img, input_size=DEPTH_INPUT_SIZE)
        print("워밍업 완료")
        
        # 10회 측정
        times = []
        for i in range(10):
            start_time = time.time()
            _ = depth_model.infer_image(test_img, input_size=DEPTH_INPUT_SIZE)
            elapsed = (time.time() - start_time) * 1000  # ms
            times.append(elapsed)
            print(f"  측정 {i+1}/10: {elapsed:.1f}ms")
        
        # 가장 느린 시간 기준
        DEPTH_INFERENCE_TIME = int(max(times))
        avg_time = sum(times) / len(times)
        
        print(f"\n측정 결과:")
        print(f"  - 평균: {avg_time:.1f}ms")
        print(f"  - 최소: {min(times):.1f}ms")
        print(f"  - 최대: {max(times):.1f}ms")
        print(f"  ✓ 권장 캡처 간격: {DEPTH_INFERENCE_TIME}ms (가장 느린 속도 기준)")
        print("=" * 60)
        
except Exception as e:
    print(f"✗ Depth 모델 로드 실패: {e}")
    depth_model = None

# Surveillance 모델 로드 (GPU 1에 로드 - Depth와 분리)
try:
    print("\n" + "=" * 60)
    print("Surveillance 모델 로드 중 (GPU 1)...")
    print("=" * 60)
    
    surveillance_model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-30B-A3B-Instruct",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda:1",  # GPU 1 사용 (Depth는 GPU 0)
    ).eval()
    
    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-30B-A3B-Instruct")
    print("✓ Surveillance 모델 로드 완료 (GPU 1)")
    print("=" * 60)
except Exception as e:
    print(f"✗ Surveillance 모델 로드 실패: {e}")
    surveillance_model = None
    processor = None

print("=" * 60)
print("시스템 초기화 완료! 서버 시작...")
print("=" * 60)


def play_warning_sound():
    """경고음 재생 (별도 스레드에서 실행)"""
    try:
        # Linux 환경에서 beep 사운드
        # 여러 번 반복하여 명확한 경고음 생성
        for _ in range(3):
            subprocess.run(['beep', '-f', '1000', '-l', '200'], 
                         stdout=subprocess.DEVNULL, 
                         stderr=subprocess.DEVNULL)
    except:
        # beep 명령이 없을 경우 시스템 벨 사용
        try:
            print('\a' * 3)  # 시스템 벨 3번
        except:
            pass


def analyze_depth(depth_map):
    """
    Depth map 분석하여 가까운 물체 감지
    
    Args:
        depth_map: numpy array, 정규화된 depth 값 (높을수록 가까움)
        
    Returns:
        dict: {
            'warning': bool,
            'close_ratio': float,
            'min_depth': float,
            'mean_depth': float
        }
    """
    # Depth 값 정규화 (0~1 범위로)
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    
    # 임계값 이상의 픽셀 (가까운 물체) 비율 계산
    close_pixels = depth_normalized > DISTANCE_THRESHOLD
    close_ratio = close_pixels.sum() / depth_normalized.size
    
    # 경고 판단
    warning = close_ratio > WARNING_PIXEL_RATIO
    
    return {
        'warning': warning,
        'close_ratio': float(close_ratio),
        'min_depth': float(depth_normalized.min()),
        'mean_depth': float(depth_normalized.mean()),
        'max_depth': float(depth_normalized.max())
    }


def save_depth_visualization(depth_map, output_path=None, return_base64=False):
    """Depth map을 컬러맵으로 시각화하여 저장 또는 base64로 반환"""
    # 정규화
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    depth_normalized = (depth_normalized * 255).astype(np.uint8)
    
    # 컬러맵 적용 (가까운 물체는 빨강, 먼 물체는 파랑)
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
    
    if return_base64:
        # base64로 인코딩하여 반환 (파일 저장 없이)
        # JPEG 품질을 낮춰서 크기 줄임 (85 → 60, 더 작게)
        _, buffer = cv2.imencode('.jpg', depth_colored, [cv2.IMWRITE_JPEG_QUALITY, 60])
        depth_b64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{depth_b64}"
    
    if output_path:
        # 파일로 저장
        cv2.imwrite(output_path, depth_colored)
    
    return depth_colored


@app.route("/camera")
def camera():
    return render_template("camera.html")


@app.route("/get_depth_timing")
def get_depth_timing():
    """클라이언트에 권장 캡처 간격 전달"""
    return jsonify({
        "depth_inference_time_ms": DEPTH_INFERENCE_TIME,
        "recommended_interval_ms": DEPTH_INFERENCE_TIME
    })


@app.route("/captures/<path:filename>")
def serve_capture(filename):
    """캡처된 이미지 제공"""
    return send_from_directory('captures', filename)


@app.route("/depth_analysis/<path:filename>")
def serve_depth(filename):
    """Depth 분석 이미지 제공"""
    return send_from_directory('depth_analysis', filename)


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
    
    # Depth 분석 수행
    depth_result = None
    if depth_model is not None:
        try:
            # 이미지 읽기
            img = cv2.imdecode(np.frombuffer(binary, np.uint8), cv2.IMREAD_COLOR)
            
            # 입력 이미지 해상도 낮추기 (속도 향상)
            if USE_LOW_RES_INPUT:
                h, w = img.shape[:2]
                if w > 320:
                    scale = 320 / w
                    new_w, new_h = 320, int(h * scale)
                    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Depth 추론 (입력 해상도 낮춤)
            depth_map = depth_model.infer_image(img, input_size=DEPTH_INPUT_SIZE)
            
            # Depth 분석
            depth_result = analyze_depth(depth_map)
            
            # Depth 시각화
            if SAVE_DEPTH_TO_FILE:
                depth_fname = fname.replace('.jpg', '_depth.jpg')
                save_depth_visualization(depth_map, output_path=depth_fname)
                depth_result['depth_image'] = depth_fname
            else:
                depth_b64 = save_depth_visualization(depth_map, return_base64=True)
                depth_result['depth_image_base64'] = depth_b64
            
            # 경고가 필요한 경우 소리 재생
            if depth_result['warning']:
                Thread(target=play_warning_sound, daemon=True).start()
                print(f"⚠ 경고! 가까운 물체 감지: {depth_result['close_ratio']*100:.1f}%")
            
        except Exception as e:
            print(f"Depth 분석 오류: {e}")
            depth_result = {'error': str(e)}
    
    response_data = {
        "ok": True, 
        "message": f"{fname} 저장 완료", 
        "file": fname
    }
    
    # depth_result를 JSON serializable하게 변환
    if depth_result:
        depth_serializable = {
            'warning': bool(depth_result.get('warning', False)),
            'close_ratio': float(depth_result.get('close_ratio', 0)),
            'min_depth': float(depth_result.get('min_depth', 0)),
            'mean_depth': float(depth_result.get('mean_depth', 0)),
            'max_depth': float(depth_result.get('max_depth', 0))
        }
        if 'depth_image' in depth_result:
            depth_serializable['depth_image'] = depth_result['depth_image']
        if 'depth_image_base64' in depth_result:
            depth_serializable['depth_image_base64'] = depth_result['depth_image_base64']
        if 'error' in depth_result:
            depth_serializable['error'] = depth_result['error']
        response_data['depth'] = depth_serializable
    
    return jsonify(response_data)


@app.route("/analyze_depth", methods=["POST"])
def analyze_depth_only():
    """Depth만 빠르게 분석 (21ms)"""
    data = request.json or {}
    img_b64 = data.get("image_base64", "")
    
    if not img_b64:
        return jsonify({"ok": False, "message": "이미지가 없습니다"}), 400
    
    # Depth 분석만 수행
    depth_result = None
    if depth_model is not None:
        try:
            # base64를 이미지로 변환
            header, b64data = img_b64.split(",", 1)
            binary = base64.b64decode(b64data)
            img = cv2.imdecode(np.frombuffer(binary, np.uint8), cv2.IMREAD_COLOR)
            
            # 입력 이미지 해상도 낮추기 (속도 향상)
            if USE_LOW_RES_INPUT:
                h, w = img.shape[:2]
                if w > 320:
                    scale = 320 / w
                    new_w, new_h = 320, int(h * scale)
                    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Depth 추론 (입력 해상도 낮춤)
            depth_map = depth_model.infer_image(img, input_size=DEPTH_INPUT_SIZE)
            
            # Depth 분석
            depth_result = analyze_depth(depth_map)
            
            # Depth 시각화 (base64로 직접 전송)
            depth_b64 = save_depth_visualization(depth_map, return_base64=True)
            depth_result['depth_image_base64'] = depth_b64
            
            # 경고가 필요한 경우 소리 재생
            if depth_result['warning']:
                Thread(target=play_warning_sound, daemon=True).start()
            
        except Exception as e:
            print(f"Depth 분석 오류: {e}")
            depth_result = {'error': str(e)}
    
    response_data = {"ok": True}
    
    # depth_result를 JSON serializable하게 변환
    if depth_result:
        depth_serializable = {
            'warning': bool(depth_result.get('warning', False)),
            'close_ratio': float(depth_result.get('close_ratio', 0)),
            'min_depth': float(depth_result.get('min_depth', 0)),
            'mean_depth': float(depth_result.get('mean_depth', 0)),
            'max_depth': float(depth_result.get('max_depth', 0))
        }
        if 'depth_image_base64' in depth_result:
            depth_serializable['depth_image_base64'] = depth_result['depth_image_base64']
        if 'error' in depth_result:
            depth_serializable['error'] = depth_result['error']
        response_data['depth'] = depth_serializable
    
    return jsonify(response_data)


@app.route("/analyze", methods=["POST"])
def analyze():
    """Depth + Qwen 통합 분석 (두 GPU 병렬 처리)"""
    data = request.json or {}
    img_b64 = data.get("image_base64", "")
    
    if not img_b64:
        return jsonify({"ok": False, "message": "이미지가 없습니다"}), 400
    
    # Depth 분석 (GPU 0에서 빠르게)
    depth_result = None
    if depth_model is not None:
        try:
            header, b64data = img_b64.split(",", 1)
            binary = base64.b64decode(b64data)
            img = cv2.imdecode(np.frombuffer(binary, np.uint8), cv2.IMREAD_COLOR)
            
            if USE_LOW_RES_INPUT:
                h, w = img.shape[:2]
                if w > 320:
                    scale = 320 / w
                    new_w, new_h = 320, int(h * scale)
                    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            depth_map = depth_model.infer_image(img, input_size=DEPTH_INPUT_SIZE)
            depth_result = analyze_depth(depth_map)
            depth_b64 = save_depth_visualization(depth_map, return_base64=True)
            depth_result['depth_image_base64'] = depth_b64
            
            if depth_result['warning']:
                Thread(target=play_warning_sound, daemon=True).start()
        except Exception as e:
            print(f"Depth 분석 오류: {e}")
            depth_result = {'error': str(e)}
    
    # Qwen 분석 (GPU 1에서 병렬로)
    output_text = "분석 중..."
    
    if not FAST_MODE and surveillance_model is not None and processor is not None:
        try:
            # base64 이미지를 임시로 저장하거나 직접 전달
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": img_b64,
                        },
                        {"type": "text", "text": (
                            "너는 시각장애인을 위한 시각-언어 에이전트야, 시각장애인이 위험에 처하지 않도록 상황묘사를 해 줘. "
                            "실제 시각장애인이 위험에 빠질 수 있는 모든 요소와 장면을 아주 간단한 한 문장으로 설명해줘 대답은 한글로 해줘"
                        )},
                    ]
                }
            ]

            # Preparation for inference (GPU 1로 전송)
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            ).to("cuda:1")  # Surveillance 모델이 GPU 1에 있음

            # Inference: Generation of the output
            generated_ids = surveillance_model.generate(**inputs, max_new_tokens=64)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            # 리스트의 첫 번째 요소만 가져오기
            output_text = output_text[0] if isinstance(output_text, list) else output_text
            print(output_text)
        except Exception as e:
            print(f"Surveillance 모델 추론 오류: {e}")
            output_text = f"분석 중 오류 발생: {str(e)}"
    
    response_data = {
        "ok": True, 
        "message": output_text
    }
    
    # depth_result를 JSON serializable하게 변환
    if depth_result:
        depth_serializable = {
            'warning': bool(depth_result.get('warning', False)),
            'close_ratio': float(depth_result.get('close_ratio', 0)),
            'min_depth': float(depth_result.get('min_depth', 0)),
            'mean_depth': float(depth_result.get('mean_depth', 0)),
            'max_depth': float(depth_result.get('max_depth', 0))
        }
        if 'depth_image' in depth_result:
            depth_serializable['depth_image'] = depth_result['depth_image']
        if 'depth_image_base64' in depth_result:
            depth_serializable['depth_image_base64'] = depth_result['depth_image_base64']
        if 'error' in depth_result:
            depth_serializable['error'] = depth_result['error']
        response_data['depth'] = depth_serializable
    
    return jsonify(response_data)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
