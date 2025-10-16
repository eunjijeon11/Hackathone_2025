# 🏗️ 최종 3서버 아키텍처

## 📊 시스템 구조

```
브라우저 (localhost:5000/camera)
    ↓
Qwen Server (포트 5000, GPU 0)
    ├─ /camera → HTML 제공
    ├─ /analyze → Qwen 직접 처리 (3-5초)
    ├─ /analyze_depth → Depth 서버로 프록시
    ├─ /llava → LLaVA 서버로 프록시
    └─ /get_timing → Depth 서버로 프록시

Depth Server (포트 5001, GPU 1)
    └─ /analyze_depth → Depth 분석 (21ms)

LLaVA Server (포트 5002, GPU 1, Depth와 공유)
    └─ /llava → LLaVA 분석 (1-2초)
```

## 🎯 GPU 할당

```
GPU 0: Qwen Surveillance (30B 모델, 무거움)
GPU 1: Depth + LLaVA (공유, 가벼움)
```

**이유:**
- Qwen이 제일 무거워서 GPU 독점 필요
- Depth와 LLaVA는 가벼워서 공유 가능

## 📂 파일 구조

```
/home/jovyan/VAD/Methods/Hack/
├── qwen_server.py         # Qwen (GPU 0, 포트 5000) - 메인
├── depth_server.py        # Depth (GPU 1, 포트 5001)
├── llava_server.py        # LLaVA (GPU 1, 포트 5002)
├── start_all_servers.sh   # 3개 서버 동시 실행
├── static/js/app.js       # 클라이언트 코드
└── templates/camera.html
```

## 🚀 실행 방법

### 자동 실행 (권장)
```bash
cd /home/jovyan/VAD/Methods/Hack
./start_all_servers.sh
```

### 수동 실행 (디버깅용)

**터미널 1 - Qwen:**
```bash
CUDA_VISIBLE_DEVICES=0 python qwen_server.py
```

**터미널 2 - Depth:**
```bash
CUDA_VISIBLE_DEVICES=1 python depth_server.py
```

**터미널 3 - LLaVA:**
```bash
CUDA_VISIBLE_DEVICES=1 python llava_server.py
```

## 📊 각 서버 역할

### Qwen Server (포트 5000)
- **역할**: 메인 서버 + 프록시
- **GPU**: 0
- **응답 속도**: 3-5초
- **기능**:
  - 웹 페이지 제공 (`/camera`)
  - 상황 설명 생성
  - Depth/LLaVA 요청 프록시

### Depth Server (포트 5001)
- **역할**: Depth map 생성
- **GPU**: 1
- **응답 속도**: 21ms
- **기능**:
  - 실시간 depth 분석
  - 거리 감지 및 경고

### LLaVA Server (포트 5002)
- **역할**: 이미지 설명 생성
- **GPU**: 1 (Depth와 공유)
- **응답 속도**: 1-2초
- **기능**:
  - 시각적 질의응답
  - 상황 분석

## 🌐 클라이언트 동작

```javascript
// Depth: 100ms마다 빠르게
depthAnalyzeLoop()
  → /analyze_depth (5000)
  → proxy to 5001
  → Depth 처리
  → 즉시 응답

// LLaVA: 응답 올 때마다
llavaAnalyzeLoop()
  → /llava (5000)
  → proxy to 5002
  → LLaVA 처리
  → 1-2초 후 응답
```

## ✅ 장점

1. **모듈 분리**: 각 모델이 독립적
2. **안정성**: 한 서버 오류가 다른 서버에 영향 없음
3. **유연성**: 각 서버 독립적으로 재시작 가능
4. **성능**: GPU 2개 병렬 처리
5. **확장성**: 새 모델 추가 용이

## 📈 성능

- **Depth**: ~10 FPS (100ms 간격)
- **LLaVA**: 응답마다 업데이트 (~1 Hz)
- **Qwen**: 백그라운드 실행
- **병목 없음**: 각 GPU 독립 실행

## 🔧 문제 해결

### 포트 충돌
```bash
lsof -i :5000 -i :5001 -i :5002
kill <PID>
```

### 서버 중지
```bash
pkill -f "python.*server.py"
```

### 특정 서버만 재시작
```bash
# Depth만
pkill -f "depth_server"
CUDA_VISIBLE_DEVICES=1 python depth_server.py &
```

---

**생성 시간**: 2025-10-10 21:20 KST

