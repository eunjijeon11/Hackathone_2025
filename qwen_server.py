"""
Qwen Surveillance 전용 서버 (GPU 0)
포트: 5000
"""
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import base64
import os
import io
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import Qwen3VLMoeForConditionalGeneration, AutoProcessor, AutoModelForZeroShotObjectDetection
import warnings
import requests
import re
import json
from datetime import datetime
from openai import OpenAI
api_key = "openai_key" # 환경변수에서 가져오기
openai_client = OpenAI(api_key=api_key) if api_key else None

warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

print("=" * 60)
print("Qwen Surveillance 서버 시작 (GPU 0)")
print("=" * 60)

# GPU 0 사용 (start_servers.sh에서 CUDA_VISIBLE_DEVICES=0으로 설정됨)
# Qwen 모델 로드
surveillance_model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="cuda:0",  # 이 프로세스에서는 0번으로 보임
).eval()

processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-30B-A3B-Instruct")
print("✓ Qwen 모델 로드 완료 (GPU 0)")
print("=" * 60)

dino_model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to("cuda")
dino_processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")

# 최근 카메라 프레임 저장용 전역 변수
LAST_FRAME_B64 = None

# OpenRouter 설정 (STT/TTS의 OpenAI 클라이언트와 별개)
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = "router key"

# QA 응답 저장 디렉토리 생성
QA_LOGS_DIR = os.path.join(os.path.dirname(__file__), "qa_logs")
os.makedirs(QA_LOGS_DIR, exist_ok=True)

@app.route("/camera")
def camera():
    return render_template("camera.html")


@app.route("/mic")
def mic():
    return render_template("mic.html")



@app.route("/stt", methods=["POST"])
def stt():
    """마이크 기기에서 업로드한 음성으로 STT(OpenAI)"""
    if openai_client is None:
        return jsonify({"ok": False, "message": "OpenAI 클라이언트 미초기화(환경변수 OPENAI_API_KEY 설정 필요)"}), 500

    try:
        audio_bytes = None

        # multipart/form-data (권장)
        if 'audio' in request.files:
            file = request.files['audio']
            audio_bytes = file.read()

        # JSON base64 (옵션)
        if not audio_bytes:
            data = request.json or {}
            audio_b64 = data.get("audio_base64")
            if audio_b64:
                # dataURL 형식이면 콤마 뒤부터 디코드
                if "," in audio_b64:
                    audio_b64 = audio_b64.split(",", 1)[1]
                audio_bytes = base64.b64decode(audio_b64)

        if not audio_bytes:
            return jsonify({"ok": False, "message": "오디오가 없습니다"}), 400

        # OpenAI STT 호출 (whisper-1)
        # 참고: 'gpt-4o-transcribe' 사용 시 최신 SDK에서 model만 교체하면 됩니다.
        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = "audio.webm"
        result = openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file
        )
        text = getattr(result, "text", None) or (result.get("text") if isinstance(result, dict) else None)
        if not text:
            return jsonify({"ok": False, "message": "STT 결과가 비어있습니다"}), 500

        return jsonify({"ok": True, "text": text})
    except Exception as e:
        print(f"[STT] 오류: {e}")
        return jsonify({"ok": False, "message": f"STT 오류: {str(e)}"}), 500



@app.route("/qa", methods=["POST"])
def qa():
    """저장된 최근 프레임 + STT 텍스트로 OpenRouter(Qwen) QA"""
    global LAST_FRAME_B64
    data = request.json or {}
    question = data.get("question", "")
    img_b64 = data.get("image_base64") or LAST_FRAME_B64

    if not question:
        return jsonify({"ok": False, "message": "question이 없습니다"}), 400
    if not img_b64:
        return jsonify({"ok": False, "message": "최근 카메라 프레임이 없습니다"}), 400
    if not OPENROUTER_API_KEY:
        return jsonify({"ok": False, "message": "OPENROUTER_API_KEY 미설정"}), 500

    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": "qwen/qwen3-vl-30b-a3b-instruct",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": (
                                           "역할: 너는 시각장애인을 위한 안전 내비게이터다. 장면에서 '이동 경로에 방해되거나 넘어질 위험이 있는 요소'를 최우선으로 지적하고, "
                                            "내비게이션에 유용한 단서(점자블록, 횡단보도, 턱-램프, 확보된 통로)도 간결히 제공하라. "
                                            "출력은 반드시 아래 JSON만 출력하고, 추가 텍스트/설명은 금지한다.\n\n"

                                            "최우선 원칙(반드시 준수):\n"
                                            "- 이동 경로 장애(장애물, 턱/단차, 계단, 낙하 위험, 미끄럼, 유리문, 빠른 이동체)를 최우선으로 탐지·보고한다.\n"
                                            "- 위험 요소가 있다면 '무엇이 왜 위험한지'를 한 문장으로 구체적으로 설명하여 'safety_reason'에 넣어라(장황 금지).\n"
                                            "- 그 다음으로 내비게이션 단서와 사용자 의도를 충족하라.\n\n"

                                            "의도 분기(Intents: 질문에 특정 어구 포함 시):\n"
                                            "- [길, 경로, 가야, 어디로] 포함 → task='navigation'. "
                                            "  '왜 그 경로가 안전한지'를 한 문장으로 'nav_reason'에 쓰고, 'clear_path/crosswalk/curb_ramp/tactile_paving'을 우선 채워라. "
                                            "  'action'(≤15자)은 즉시 취할 동작, 'tts'(8~15자)는 음성 한 줄.\n"
                                            "- [읽어, 텍스트, 문구, 간판, 표지, 안내문] 포함 → task='read_text'. "
                                            "  안전과 직접 관련된 핵심 문구만 'found_text'에 최대 3개 요약(예: '미끄럼 주의', '공사 구역'). 원문 장문 금지.\n"
                                            "- [찾아, 어디 있어, 위치, 어디임, locate, find] 포함 → task='find_target'. "
                                            "  사용자가 찾는 대상(출입구, 엘리베이터, 화장실 등)을 'targets'에 이름/방향/거리로 최대 2개.\n"
                                            "- [점자, 점자블록, 노란 보도블록, 턱, 단차, 램프] 포함 → task='detect_accessibility'. "
                                            "  'tactile_paving'과 'curb_ramp'를 반드시 시도하고, 방향/거리(dist_m)를 채워라(불가 시 null, 색상=yellow/other/unknown).\n"
                                            "- 위 어구가 없으면 task='general'. 항상 안전 우선.\n\n"

                                            "방향/거리 규칙(상대 거리 힌트 포함):\n"
                                            "- 방향: 사용자를 기준으로 '앞|좌|우|뒤|좌전방|우전방'.\n"
                                            "- 거리(dist_m): 가능하면 m 단위 수치(대략치 허용). 불가 시 null.\n"
                                            "- 상대 거리 힌트: 화면 하단에 크고 가깝게 보이는 물체는 근거리(≲1.5m)로 간주. 단, 확신 없으면 추정하지 말고 null.\n\n"

                                            "포함 기준(필터):\n"
                                            "- 추측 금지. 불확실/식별 불가 항목은 포함하지 않는다.\n\n"

                                            "출력(JSON only):\n"
                                            "{\n"
                                            "  \"task\": \"navigation|read_text|find_target|detect_accessibility|general\",\n"
                                            "  \"anomalies\": [\n"
                                            "    {\"type\": \"collision|stair|drop|moving_object|vehicle|bicycle|glass_door|obstacle|wet_floor\",\n"
                                            "     \"dir\": \"앞|좌|우|뒤|좌전방|우전방\",\n"
                                            "     \"dist_m\": <number|null>,\n"
                                            "  ],\n"
                                            "  \"action\": \"사용자가 지금 취할 한 동작(최대 15자)\",\n"
                                            "  \"safety_reason\": \"가장 위험한 요소를 선택하고, 왜 위험한지 한 문장 요약\",\n"
                                            "  \"nav_reason\": \"경로 선택의 이유 한 문장(네비 의도일 때만)\",\n"
                                            "  \"found_text\": [\"안전 관련 핵심 문구 최대 3개\"],\n"
                                            "  \"targets\": [{\"name\": \"찾는 대상 명\", \"dir\": \"앞|좌|우|뒤|좌전방|우전방\", \"dist_m\": <number|null>}]\n"
                                            "  \"final_output\": \"위 위험 요소 회피 동작과 목표 안내, 전방에 존재하는 장애물, 위험회피/목적 달성을 위해 구체적으로 해야할 행동, 방향 및 동선을 안내해주세요. 경로 이유를 종합하여 사용자에게 읽어줄 자연어 안내\"\n""}\n\n"
                                            "}\n\n"

                                            f"사용자 질문: {question}\n"
                        )},
                        {"type": "image_url", "image_url": {"url": img_b64}},
                    ],
                }
            ],
            "temperature": 0.2,
        }

        resp = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=60)
        if resp.status_code != 200:
            return jsonify({"ok": False, "message": f"OpenRouter 오류: {resp.status_code} {resp.text[:200]}"}), 502
        data = resp.json()
        try:
            output_text = data["choices"][0]["message"]["content"]
        except Exception:
            output_text = None
        if not output_text:
            return jsonify({"ok": False, "message": "OpenRouter 응답 파싱 실패"}), 502
        
        # JSON 파싱 시도하여 final_output 추출
        final_text = output_text
        parsed_json = None
        try:
            # JSON 코드블록 제거 (```json ... ``` 형태)
            cleaned = re.sub(r'```json\s*', '', output_text)
            cleaned = re.sub(r'```\s*$', '', cleaned)
            parsed = json.loads(cleaned.strip())
            parsed_json = parsed
            if isinstance(parsed, dict) and "final_output" in parsed:
                final_text = parsed["final_output"]
        except Exception as e:
            print(f"[QA] JSON 파싱 실패, 원본 반환: {e}")
            # 파싱 실패 시 원본 그대로 사용
        
        # QA 응답을 JSON 파일로 저장
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            log_data = {
                "timestamp": timestamp,
                "datetime": datetime.now().isoformat(),
                "question": question,
                "raw_answer": output_text,
                "parsed_json": parsed_json,
                "final_output": final_text,
                "model": "qwen/qwen3-vl-30b-a3b-instruct"
            }
            log_filename = f"qa_{timestamp}.json"
            log_filepath = os.path.join(QA_LOGS_DIR, log_filename)
            with open(log_filepath, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, ensure_ascii=False, indent=2)
            print(f"[QA] 응답 저장됨: {log_filename}")
        except Exception as e:
            print(f"[QA] 로그 저장 실패: {e}")
        
        return jsonify({"ok": True, "answer": final_text, "raw_answer": output_text})
    except Exception as e:
        print(f"[QA/OpenRouter] 오류: {e}")
        return jsonify({"ok": False, "message": f"QA 오류: {str(e)}"}), 500


@app.route("/analyze_depth", methods=["POST"])
def proxy_depth():
    """Depth 서버로 요청 프록시"""
    try:
        data = request.json
        response = requests.post('http://localhost:5001/analyze_depth', json=data, timeout=10)
        return jsonify(response.json())
    except requests.Timeout:
        # 타임아웃 시 서버가 바쁨을 의미 - 빈 응답 반환
        return jsonify({"ok": True, "depth": None}), 200
    except Exception as e:
        print(f"[Proxy] Depth 서버 연결 실패: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/get_timing")
def proxy_timing():
    """Depth 서버 타이밍 정보 프록시"""
    try:
        response = requests.get('http://localhost:5001/get_timing', timeout=5)
        return jsonify(response.json())
    except Exception as e:
        print(f"[Proxy] Depth 타이밍 가져오기 실패: {e}")
        return jsonify({"inference_time_ms": 100}), 200


@app.route("/update_frame", methods=["POST"])
def update_frame():
    """카메라 기기에서 최신 프레임(base64 data URL) 저장"""
    global LAST_FRAME_B64
    data = request.json or {}
    img_b64 = data.get("image_base64", "")
    if not img_b64:
        return jsonify({"ok": False, "message": "image_base64가 없습니다"}), 400
    LAST_FRAME_B64 = img_b64
    return jsonify({"ok": True})

@app.route("/tts", methods=["POST"])
def tts():
    """문자열을 음성으로 변환하여 base64 data URL로 반환 (OpenAI TTS)"""
    print("\n[TTS] 요청 받음")
    if openai_client is None:
        print("[TTS] OpenAI 클라이언트 없음")
        return jsonify({"ok": False, "message": "OpenAI 클라이언트 미초기화(환경변수 OPENAI_API_KEY 설정 필요)"}), 500

    try:
        data = request.json or {}
        text = (data.get("text") or "").strip()
        voice = (data.get("voice") or "alloy").strip()
        audio_format = (data.get("format") or "mp3").strip().lower()

        if not text:
            return jsonify({"ok": False, "message": "text가 없습니다"}), 400

        audio_bytes = None

        # 우선 최신 모델 시도
        try:
            resp = openai_client.audio.speech.create(
                model="gpt-4o-mini-tts",
                voice=voice,
                input=text
            )
            # SDK에 따라 resp.read() 또는 resp.content 제공
            audio_bytes = getattr(resp, "read", None)() if hasattr(resp, "read") else getattr(resp, "content", None)
        except Exception:
            audio_bytes = None

        # 실패 시 구모델(tss-1)로 폴백
        if audio_bytes is None:
            try:
                resp2 = openai_client.audio.speech.create(
                    model="tts-1",
                    voice=voice,
                    input=text
                )
                audio_bytes = getattr(resp2, "read", None)() if hasattr(resp2, "read") else getattr(resp2, "content", None)
            except Exception as e:
                print(f"[TTS] 2차 시도 실패: {e}")
                audio_bytes = None

        if not audio_bytes:
            return jsonify({"ok": False, "message": "TTS 생성 실패"}), 500

        mime = "audio/mpeg" if audio_format == "mp3" else ("audio/wav" if audio_format == "wav" else "audio/mpeg")
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        data_url = f"data:{mime};base64,{b64}"
        print(f"[TTS] 성공 (크기: {len(b64)} bytes)")
        return jsonify({"ok": True, "audio_base64": data_url})
    except Exception as e:
        print(f"[TTS] 오류: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"ok": False, "message": f"TTS 오류: {str(e)}"}), 500

@app.route("/analyze", methods=["POST"])
def analyze():
    """Qwen으로 상황 분석"""
    print("\n[Qwen] 분석 요청 받음")
    data = request.json or {}
    img_b64 = data.get("image_base64", "")
    
    if not img_b64:
        print("[Qwen] 이미지 없음")
        return jsonify({"ok": False, "message": "이미지가 없습니다"}), 400
    
    print("[Qwen] Qwen 추론 시작...")
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_b64,
                    },
                    {"type": "text", "text": (
                        """너는 시각장애인을 위한 시각-언어 에이전트야.  
                        시각장애인이 위험에 처하지 않도록 현재 장면을 분석하고 상황을 간단하게 묘사해 줘.  
                        시각장애인이 실제로 위험에 빠질 수 있는 모든 요소와 장애물을 고려해 설명해 줘.  
                        답변은 반드시 한글로 한 문장으로 해 줘.  
                        또한, 장애물이나 위험을 유발한 물체를 리스트 형태로 [] 안에 영어로 함께 적어 줘.  
                        만약 장애물이나 위험을 유발한 물체가 없다면 [] 안을 비워 줘.

                        예시:
                        "앞에 계단이 있어서 넘어질 수 있어요. [stairs]"
                        """
                    )},
                ]
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to("cuda:0")

        generated_ids = surveillance_model.generate(**inputs, max_new_tokens=64)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        output_text = output_text[0] if isinstance(output_text, list) else output_text
        
        sentence = re.sub(r"\[.*?\]", "", output_text).strip()

        # 리스트 안의 내용 추출 후 Grounding DINO로 객체 탐지
        objects = re.findall(r"\[(.*?)\]", output_text)
        grounded_image_b64 = img_b64
        
        if objects and objects[0].strip():
            obj_list = [obj.strip() for obj in objects[0].split(",") if obj.strip()]
            obj_text = ". ".join(obj_list)
            
            try:
                # base64 dataURL을 PIL Image로 변환
                if "," in img_b64:
                    img_b64_clean = img_b64.split(",", 1)[1]
                else:
                    img_b64_clean = img_b64
                img_bytes = base64.b64decode(img_b64_clean)
                image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                
                # Grounding DINO 추론
                dino_inputs = dino_processor(images=image, text=obj_text, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    dino_outputs = dino_model(**dino_inputs)
                
                results = dino_processor.post_process_grounded_object_detection(
                    dino_outputs,
                    dino_inputs.input_ids,
                    target_sizes=[image.size[::-1]]
                )
                
                draw = ImageDraw.Draw(image)
                boxes = results[0]['boxes'].cpu().numpy()
                labels = results[0]['labels']
                scores = results[0]['scores'].cpu().numpy()

                for box, label, score in zip(boxes, labels, scores):
                    x1, y1, x2, y2 = box
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                    text_label = f"{label} ({score:.2f})"
                    draw.text((x1 + 5, y1 + 5), text_label, fill="white")
                
                # PIL Image를 base64 dataURL로 변환
                buffered = io.BytesIO()
                image.save(buffered, format="JPEG")
                grounded_b64 = base64.b64encode(buffered.getvalue()).decode("ascii")
                grounded_image_b64 = f"data:image/jpeg;base64,{grounded_b64}"
            except Exception as e:
                print(f"[Grounding] 오류: {e}")
        
        return jsonify({"ok": True, "message": sentence, "grounded_image": grounded_image_b64})
    
    except Exception as e:
        print(f"[Qwen] 분석 오류: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"ok": False, "message": f"분석 오류: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)

