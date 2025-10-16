# qwen_hq_qa.py
import argparse
import base64
import json
import mimetypes
import os
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq

try:
    # 가급적 Qwen3 전용 클래스를 우선 사용
    from transformers import Qwen3VLMoeForConditionalGeneration  # type: ignore
except Exception:
    Qwen3VLMoeForConditionalGeneration = None  # 폴백 사용

# ============================================================
# API 설정 (여기서 직접 지정 가능)
# ============================================================
QWEN_API_KEY = "your_api_key_here"  # 여기에 API 키 직접 입력
QWEN_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen-vl-max"  # 또는 "qwen-vl-plus"
# ============================================================

SEVERITY_ORDER = {"high": 2, "med": 1, "low": 0}

def build_hq_json_prompt(question: str) -> str:
    return (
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
        "- 'anomalies'에는 severity가 'med' 또는 'high'인 항목만 포함('low' 제외), 최대 1~2개.\n"
        "- 추측 금지. 불확실/식별 불가 항목은 포함하지 않는다.\n\n"

        "출력(JSON only):\n"
        "{\n"
        "  \"task\": \"navigation|read_text|find_target|detect_accessibility|general\",\n"
        "  \"anomalies\": [\n"
        "    {\"type\": \"collision|stair|drop|moving_object|vehicle|bicycle|glass_door|obstacle|wet_floor\",\n"
        "     \"dir\": \"앞|좌|우|뒤|좌전방|우전방\",\n"
        "     \"dist_m\": <number|null>,\n"
        "     \"severity\": \"med|high\"}\n"
        "  ],\n"
        "  \"nav_cues\": {\n"
        "    \"tactile_paving\": {\"present\": true|false|null, \"dir\": \"앞|좌|우|뒤|좌전방|우전방\", \"dist_m\": <number|null>, \"color\": \"yellow|other|unknown\", \"confidence\": <0.0-1.0>},\n"
        "    \"crosswalk\": {\"present\": true|false|null, \"dir\": \"앞|좌|우|뒤|좌전방|우전방\", \"dist_m\": <number|null>, \"state\": \"walk|dont_walk|unknown\"},\n"
        "    \"curb_ramp\": {\"present\": true|false|null, \"dir\": \"앞|좌|우|뒤|좌전방|우전방\", \"dist_m\": <number|null>},\n"
        "    \"clear_path\": {\"dir\": \"앞|좌|우|뒤|좌전방|우전방\", \"width_m\": <number|null>, \"length_m\": <number|null>}\n"
        "  },\n"
        "  \"action\": \"사용자가 지금 취할 한 동작(최대 15자)\",\n"
        "  \"tts\": \"음성으로 즉시 말할 8~15자\",\n"
        "  \"safety_reason\": \"가장 위험한 요소를 선택하고, 왜 위험한지 한 문장 요약\",\n"
        "  \"nav_reason\": \"경로 선택의 이유 한 문장(네비 의도일 때만)\",\n"
        "  \"found_text\": [\"안전 관련 핵심 문구 최대 3개\"],\n"
        "  \"targets\": [{\"name\": \"찾는 대상명\", \"dir\": \"앞|좌|우|뒤|좌전방|우전방\", \"dist_m\": <number|null>}]\n"
        "}\n\n"
        f"사용자 질문: {question}\n"
    )

def extract_json_only(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1 and e > s:
        cand = text[s:e+1]
        try:
            return json.loads(cand)
        except Exception:
            pass
    return {"anomalies": [], "action": "특이사항 없음", "tts": "특이사항 없음"}

def post_filter(payload: Dict[str, Any]) -> Dict[str, Any]:
    anomalies: List[Dict[str, Any]] = payload.get("anomalies", [])
    filtered: List[Dict[str, Any]] = []
    for a in anomalies:
        sev = str(a.get("severity", "")).lower()
        if sev in ("med", "high"):
            filtered.append(a)

    def _key(a: Dict[str, Any]):
        sev = str(a.get("severity", "")).lower()
        sev_score = SEVERITY_ORDER.get(sev, 0)
        dist = a.get("dist_m", None)
        dist_score = float(dist) if isinstance(dist, (int, float)) else 1e9
        return (-sev_score, dist_score)

    filtered.sort(key=_key)
    payload["anomalies"] = filtered[:2]
    if not payload["anomalies"]:
        payload["action"] = "특이사항 없음"
        payload["tts"] = "특이사항 없음"
    else:
        payload.setdefault("action", "")
        payload.setdefault("tts", "")
    return payload

def file_to_data_url(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    if mime is None:
        mime = "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def ensure_data_url(image_input: str) -> str:
    if image_input.startswith("data:image"):
        return image_input
    # 헤더 없는 base64로 들어온 경우
    return f"data:image/jpeg;base64,{image_input}"

class QwenHQQA:
    def __init__(
        self,
        api_key: str = None,
        api_base: str = None,
        model: str = None,
    ):
        # 우선순위: 1) 인자로 받은 값, 2) 파일 상단 설정, 3) 환경변수
        self.api_key = api_key or QWEN_API_KEY or os.getenv("QWEN_API_KEY", "")
        self.api_base = api_base or QWEN_API_BASE
        self.model = model or QWEN_MODEL

    @torch.inference_mode()
    def qa(self, image_base64_or_data_url: str, question: str, max_new_tokens: int = 256) -> Dict[str, Any]:
        prompt = build_hq_json_prompt(question)
        data_url = ensure_data_url(image_base64_or_data_url)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": data_url},
                {"type": "text", "text": prompt},
            ],
        }]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, outputs)]
        text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        text = text[0] if isinstance(text, list) else text

        payload = extract_json_only(text)
        payload = post_filter(payload)
        return payload

def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="이미지 파일 경로")
    src.add_argument("--image-base64", help="data URL 또는 base64 문자열")
    parser.add_argument("--question", required=True, help="질문 텍스트")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--attn", default="flash_attention_2", choices=["flash_attention_2", "eager"])
    args = parser.parse_args()

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    qaer = QwenHQQA(model_id=args.model_id, device=args.device, dtype=dtype_map[args.dtype], attn_impl=args.attn)

    if args.image:
        data_url = file_to_data_url(args.image)
    else:
        data_url = ensure_data_url(args.image_base64)

    result = qaer.qa(data_url, args.question)
    print(json.dumps(result, ensure_ascii=False))

if __name__ == "__main__":
    main()