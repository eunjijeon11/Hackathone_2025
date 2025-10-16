# 🔍 Depth Map 표시 안 됨 디버깅 가이드

## 문제 상황
- 서버 로그에는 depth 분석이 표시됨 ✅
- 웹 화면에는 depth map이 안 보임 ❌

---

## 🚀 해결 방법 (순서대로 시도)

### 1. 강력 새로고침 (가장 먼저!)
브라우저가 오래된 JavaScript 캐시를 사용하고 있을 수 있습니다.

**Windows/Linux:**
```
Ctrl + Shift + R
또는
Ctrl + F5
```

**Mac:**
```
Cmd + Shift + R
```

---

### 2. 브라우저 개발자 도구 확인

**F12 키를 눌러서 개발자 도구 열기**

#### 2.1 Console 탭 확인
다음과 같은 로그가 보여야 합니다:
```
Processing response: {ok: true, message: "...", depth: {...}}
Depth data: {warning: false, close_ratio: 0.3, ...}
Has depth_image_base64: true
Setting depth image from base64
```

**만약 로그가 안 보이면:**
- 페이지를 강력 새로고침 (Ctrl+Shift+R)
- 서버가 실행 중인지 확인

**만약 "Has depth_image_base64: false"라고 나오면:**
- 서버 로그 확인 (depth base64 생성 완료 메시지가 있는지)
- test.py의 SAVE_DEPTH_TO_FILE 설정 확인

#### 2.2 Network 탭 확인
1. Network 탭 클릭
2. `/analyze` 요청 찾기
3. 응답(Response) 탭 클릭
4. `depth.depth_image_base64` 필드가 있는지 확인

**정상 응답 예시:**
```json
{
  "ok": true,
  "message": "...",
  "depth": {
    "warning": false,
    "close_ratio": 0.3,
    "depth_image_base64": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
  }
}
```

---

### 3. 서버 재시작

혹시 서버가 오래된 코드를 사용하고 있을 수 있습니다.

```bash
# 서버 중지 (Ctrl+C)
# 그리고 다시 시작
cd /home/jovyan/VAD/Methods/Hack
CUDA_VISIBLE_DEVICES=0 python test.py
```

---

### 4. 설정 확인

`test.py` 파일 상단의 설정을 확인하세요:

```python
SAVE_DEPTH_TO_FILE = False  # 이 값이 False여야 base64 전송됨
```

**만약 True로 되어 있다면:**
```python
SAVE_DEPTH_TO_FILE = False  # 이렇게 수정
```

---

### 5. HTML 요소 확인

브라우저에서 F12 → Elements 탭에서 다음 요소가 있는지 확인:

```html
<img id="depthImage" ...>
<div id="depthPlaceholder" ...>
```

**확인 방법:**
1. F12 개발자 도구
2. Elements 탭
3. Ctrl+F로 "depthImage" 검색

---

## 🔧 추가 디버깅 명령어

### 브라우저 콘솔에서 실행

```javascript
// Depth Image 요소가 있는지 확인
console.log(document.getElementById('depthImage'));

// Placeholder 요소가 있는지 확인
console.log(document.getElementById('depthPlaceholder'));

// 응답 큐 길이 확인
console.log('Queue length:', responseQueue.length);

// 큐 내용 확인
console.log('Queue:', responseQueue);
```

---

## 📊 정상 동작 시 보여야 할 것들

### 브라우저 콘솔
```
Processing response: {...}
Depth data: {...}
Has depth_image_base64: true
Setting depth image from base64
```

### 서버 로그
```
✓ Depth base64 생성 완료 (길이: 45678 bytes)
⚠ 경고! 가까운 물체 감지: 46.6%
```

### 화면
- Depth Map 영역에 컬러맵 이미지가 표시됨
- "Depth 분석 대기 중..." 텍스트가 사라짐
- 통계 정보 표시 ("가까운 물체: XX%")

---

## 🐛 일반적인 문제들

### 문제 1: 브라우저 캐시
**증상**: 코드 수정했는데 안 바뀜
**해결**: Ctrl+Shift+R (강력 새로고침)

### 문제 2: 서버가 오래된 코드 실행
**증상**: test.py 수정했는데 로그가 안 바뀜
**해결**: 서버 재시작 (Ctrl+C 후 다시 실행)

### 문제 3: base64 너무 큼
**증상**: 네트워크 에러, 타임아웃
**해결**: DEPTH_INPUT_SIZE를 더 낮춤 (256 → 192)

### 문제 4: JavaScript 에러
**증상**: 콘솔에 빨간 에러 메시지
**해결**: 에러 메시지 복사해서 확인

---

## 💡 빠른 체크리스트

- [ ] 서버가 실행 중인가? (터미널에 로그 뜨는지 확인)
- [ ] 브라우저를 강력 새로고침했는가? (Ctrl+Shift+R)
- [ ] 개발자 도구 콘솔에 에러가 있는가?
- [ ] 네트워크 탭에서 /analyze 응답이 오는가?
- [ ] 응답에 depth_image_base64가 포함되어 있는가?
- [ ] test.py에서 SAVE_DEPTH_TO_FILE = False인가?

---

## 📞 여전히 안 되면?

**다음 정보를 알려주세요:**

1. **브라우저 콘솔 로그** (전체 복사)
2. **네트워크 탭 응답** (depth 부분만)
3. **서버 로그** (depth base64 생성 완료 메시지 있는지)
4. **test.py의 설정값들** (SAVE_DEPTH_TO_FILE 등)

---

**생성 시간**: 2025-10-10 17:30 KST


