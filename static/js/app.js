const video = document.getElementById('video');
const statusText = document.getElementById('statusText');
const statusAlert = document.getElementById('statusAlert');
const statusPlain = document.getElementById('statusPlain');
const ALERT_SUFFIX = ' 시야내에 가까운 장애물이 있으니 주의해주세요!';

let baseStatusMessage = '현재는 아무런 문제가 없어요!';
let depthWarningActive = false;

function renderStatus() {
  const displayMsg = (baseStatusMessage || '현재는 아무런 문제가 없어요!') + (depthWarningActive ? ALERT_SUFFIX : '');
  if (statusText) statusText.textContent = displayMsg;
  if (statusPlain) statusPlain.textContent = displayMsg;
  const isDanger = depthWarningActive || (displayMsg && (displayMsg.includes('위험') || displayMsg.includes('주의')));
  if (isDanger) {
    if (statusAlert) { statusAlert.classList.add('alert-danger'); statusAlert.style.display = 'flex'; }
    if (statusPlain) statusPlain.style.display = 'none';
  } else {
    if (statusAlert) { statusAlert.classList.remove('alert-danger'); statusAlert.style.display = 'none'; }
    if (statusPlain) statusPlain.style.display = 'block';
  }
}
const toggleBtn = document.getElementById('toggleAnalysis');
const switchBtn = document.getElementById('switchCamera');
const depthImage = document.getElementById('depthImage');
const depthPlaceholder = document.getElementById('depthPlaceholder');
const depthWarning = document.getElementById('depthWarning');
const depthStats = document.getElementById('depthStats');
const depthPercentLabel = document.getElementById('depthPercent');
const groundingImage = document.getElementById('groundingImage');
const groundingPlaceholder = document.getElementById('groundingPlaceholder');

let currentStream = null;
let useBack = true;
let analysisInterval = null;
let isAnalysisActive = true;
const canvas = document.createElement('canvas');
let analysisTimeout = null;
let captureIntervalMs = 500;  // 기본값, 서버에서 자동 설정됨

// 최신 프레임을 약 1초 간격으로 서버에 전달
let _lastFramePush = 0;
function maybePushFrame(dataUrl) {
  const now = Date.now();
  if (now - _lastFramePush < 1500) return;
  _lastFramePush = now;
  fetch('/update_frame', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ image_base64: dataUrl })
  }).catch(()=>{});
}

async function start() {
  try {
    currentStream?.getTracks()?.forEach(t=>t.stop());
    const stream = await navigator.mediaDevices.getUserMedia({
      audio:false,
      video:{
        facingMode: useBack ? {ideal:'environment'} : {ideal:'user'},
        width:{ideal:1280}, height:{ideal:720}
      }
    });
    currentStream = stream;
    video.srcObject = stream;
    // 상태 저장
    try {
      localStorage.setItem('camera_useBack', JSON.stringify(useBack));
      localStorage.setItem('analysis_active', JSON.stringify(isAnalysisActive));
    } catch {}
    
    // 서버로부터 권장 캡처 간격 가져오기
    await fetchDepthTiming();
    
    startAutoAnalysis();
  } catch (e){
    if(statusText) statusText.textContent = '카메라 권한이 필요합니다: ' + (e.message||e.name);
  }
}

// Depth 서버로부터 추론 시간 가져오기 (프록시 통해서)
async function fetchDepthTiming() {
  try {
    const response = await fetch('/get_timing');
    const data = await response.json();
    captureIntervalMs = data.inference_time_ms;
    console.log(`✓ 자동 조정: Depth 캡처 간격 ${captureIntervalMs}ms`);
  } catch (e) {
    console.warn('타이밍 정보 가져오기 실패, 기본값 사용:', e);
    captureIntervalMs = 100;  // fallback
  }
}

// Depth 분석 (프록시 통해서 Depth 서버로)
async function analyzeDepth(dataUrl) {
  try {
    const resp = await fetch('/analyze_depth', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ image_base64: dataUrl })
    });
    
    // JSON 파싱 전에 응답 상태 확인
    if (!resp.ok) {
      console.error('Depth 서버 에러:', resp.status);
      return;
    }
    
    // Content-Type 확인
    const contentType = resp.headers.get('content-type');
    if (!contentType || !contentType.includes('application/json')) {
      console.error('Depth 응답이 JSON이 아님:', contentType);
      return;
    }
    
    const response = await resp.json();

    if (response.depth) {
      const depth = response.depth;
      
      // Depth 이미지 표시
      if (depth.depth_image_base64) {
        depthImage.src = depth.depth_image_base64;
        depthImage.style.display = 'block';
        depthPlaceholder.style.display = 'none';
      }
      
      // 경고 표시 + 강화(UI) + 룰베이스 문구 연결
      if (depth.warning) {
        depthWarning.classList.add('active');
        depthWarningActive = true;
        amplifyWarning();
      } else {
        depthWarning.classList.remove('active');
        depthWarningActive = false;
      }

      // 상태 문구 재렌더 (Qwen 메시지 + 경고 suffix)
      renderStatus();

      // 근접도 기반 초음파 비프(가까울수록 빠르게)
      setProximityBeep(depth);
      
      // 통계 정보
      if (depthStats) {
        const closePercent = (depth.close_ratio * 100).toFixed(1);
        const meanDepth = (depth.mean_depth * 100).toFixed(1);
        depthStats.innerHTML = `
          가까운 물체: <strong style="color: ${depth.warning ? '#ff6464' : '#4ade80'}">${closePercent}%</strong> | 
          평균 거리: <strong>${meanDepth}%</strong>
        `;
      }

      // 모바일 타이틀 우측에 근접 비율 표시
      if (depthPercentLabel) {
        const closePercent = (depth.close_ratio * 100).toFixed(0);
        depthPercentLabel.textContent = `${closePercent}%`;
        depthPercentLabel.style.color = depth.warning ? '#ff8080' : '#9aa3af';
      }
    }
  } catch (e) {
    console.error('Depth 분석 오류:', e);
  }
}

// Qwen 분석 (같은 서버의 /analyze 엔드포인트)
async function analyzeQwen(dataUrl) {
  try {
    const resp = await fetch('/analyze', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ image_base64: dataUrl })
    });
    
    // JSON 파싱 전에 응답 상태 확인
    if (!resp.ok) {
      console.error('Qwen 서버 에러:', resp.status);
      return;
    }
    
    // Content-Type 확인
    const contentType = resp.headers.get('content-type');
    if (!contentType || !contentType.includes('application/json')) {
      console.error('Qwen 응답이 JSON이 아님:', contentType);
      const text = await resp.text();
      console.error('응답 내용:', text.substring(0, 200));
      return;
    }
    
    const response = await resp.json();

    if ((statusText || statusPlain) && response.message) {
      const msg = Array.isArray(response.message) ? response.message[0] : response.message;
      baseStatusMessage = msg || '현재는 아무런 문제가 없어요!';
      renderStatus();
    }
    
    // Grounding 이미지 표시
    if (response.grounded_image && groundingImage && groundingPlaceholder) {
      groundingImage.src = response.grounded_image;
      groundingImage.style.display = 'block';
      groundingPlaceholder.style.display = 'none';
    }
  } catch (e) {
    console.error('Qwen 분석 오류:', e);
  }
}

// 프레임 캡처 및 분석 (두 서버에 동시 요청)
async function captureAndAnalyze() {
  try {
    if (!currentStream) return;
    const track = currentStream.getVideoTracks()[0];
    if (!track) return;

    const targetW = 480;
    const targetH = 360;

    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, targetW, targetH);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.9);

  // 최신 프레임 서버에 전달 (약 1초 간격)
  maybePushFrame(dataUrl);

    // Depth 분석 (빠름, 항상 실행)
    analyzeDepth(dataUrl);  // 응답 대기 안함
    
  } catch (e) {
    console.error('캡처 오류:', e);
  }
}

let qwenTimeout = null;
let isQwenProcessing = false;
async function qwenAnalyzeLoop() {
  if (!isAnalysisActive) return;
  if (isQwenProcessing) {
    // 이미 처리 중이면 1초 후 다시 시도
    qwenTimeout = setTimeout(qwenAnalyzeLoop, 1000);
    return;
  }
  
  isQwenProcessing = true;
  try {
    if (!currentStream) return;
    const track = currentStream.getVideoTracks()[0];
    if (!track) return;

    canvas.width = 480;
    canvas.height = 360;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, 480, 360);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.9);

    await analyzeQwen(dataUrl);  // 응답 기다림
  } catch (e) {
    console.error('Qwen 루프 오류:', e);
  } finally {
    isQwenProcessing = false;
    
    // 무조건 다음 루프 예약 (에러가 나도 계속)
    if (isAnalysisActive) {
      qwenTimeout = setTimeout(qwenAnalyzeLoop, 100);  // 응답 후 0.1초 대기
    }
  }
}

// Depth 분석 루프 (빠르게) - 절대 멈추지 않도록 강화
let isDepthProcessing = false;
async function depthAnalyzeLoop() {
  if (!isAnalysisActive) return;
  
  // 이전 요청이 아직 처리 중이면 스킵
  if (!isDepthProcessing) {
    isDepthProcessing = true;
    try {
      await captureAndAnalyze();
    } catch (e) {
      console.error('Depth 루프 에러:', e);
    } finally {
      isDepthProcessing = false;
    }
  }
  
  // 무조건 다음 루프 예약 (에러가 나도 계속 실행)
  if (isAnalysisActive) {
    analysisTimeout = setTimeout(depthAnalyzeLoop, 100);  // 100ms마다
  }
}

// 자동 분석 시작 (두 루프 동시 실행)
function startAutoAnalysis() {
  if (analysisInterval) { clearInterval(analysisInterval); analysisInterval = null; }
  if (analysisTimeout) { clearTimeout(analysisTimeout); analysisTimeout = null; }
  if (qwenTimeout) { clearTimeout(qwenTimeout); qwenTimeout = null; }
  
  if (isAnalysisActive) {
    depthAnalyzeLoop();  // Depth: 빠르게 (100ms마다)
    qwenAnalyzeLoop();   // Qwen: 병렬로 실행
  }
}

// 자동 분석 중지
function stopAutoAnalysis() {
  if (analysisInterval) { clearInterval(analysisInterval); analysisInterval = null; }
  if (analysisTimeout) { clearTimeout(analysisTimeout); analysisTimeout = null; }
  if (qwenTimeout) { clearTimeout(qwenTimeout); qwenTimeout = null; }
}

// 토글 버튼 이벤트
toggleBtn?.addEventListener('click', () => {
  isAnalysisActive = !isAnalysisActive;
  
  // 오디오 잠금 해제 시도 (사용자 제스처 시점)
  unlockAudioOnce();

  if (isAnalysisActive) {
    toggleBtn.classList.add('active');
    toggleBtn.textContent = '자동 분석 ON';
    startAutoAnalysis();
  } else {
    toggleBtn.classList.remove('active');
    toggleBtn.textContent = '자동 분석 OFF';
    stopAutoAnalysis();
  }
  try { localStorage.setItem('analysis_active', JSON.stringify(isAnalysisActive)); } catch {}
});

// 카메라 전환 버튼
switchBtn?.addEventListener('click', async () => {
  useBack = !useBack;
  unlockAudioOnce();
  try { localStorage.setItem('camera_useBack', JSON.stringify(useBack)); } catch {}
  await start();
});

// 경고 강화: 시각 강조
let audioCtx = null;
function beep(durationMs = 180, freq = 880, vol = 0.05) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const oscillator = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    oscillator.type = 'sine';
    oscillator.frequency.value = freq;
    gain.gain.value = vol;
    oscillator.connect(gain);
    gain.connect(audioCtx.destination);
    oscillator.start();
    setTimeout(() => { try { oscillator.stop(); } catch {} }, durationMs);
  } catch {}
}

// 모바일(iOS/안드로이드) 자동재생 정책 대응: 최초 사용자 제스처로 오디오 컨텍스트 해제
let audioUnlocked = false;
async function unlockAudioOnce() {
  try {
    if (audioUnlocked) return;
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
    if (audioCtx.state === 'suspended') {
      await audioCtx.resume().catch(()=>{});
    }
    // 무음 비프 한 번 호출해 오디오 권한 해제 유도
    beep(1, 440, 0.0);
    audioUnlocked = true;
  } catch {}
}

function amplifyWarning() {
  // 텍스트 강조
  if (statusText) {
    // 경고 알림도 표시
    if (statusAlert) {
      statusAlert.classList.add('alert-danger');
      statusAlert.style.display = 'flex';
    }
    if (statusPlain) statusPlain.style.display = 'none';
  }
}

// 근접도 기반 초음파 비프 스케줄러
let proximityTimer = null;
let proximityActive = false;
let currentBeepCfg = { interval: 600, duration: 120, freq: 900 };

function stopProximityBeep() {
  proximityActive = false;
  if (proximityTimer) { clearTimeout(proximityTimer); proximityTimer = null; }
}

function startProximityBeep() {
  if (!proximityActive) return;
  beep(currentBeepCfg.duration, currentBeepCfg.freq, 0.06);
  proximityTimer = setTimeout(startProximityBeep, currentBeepCfg.interval);
}

function setProximityBeep(depth) {
  try {
    const closeRatio = typeof depth.close_ratio === 'number' ? depth.close_ratio : 0;
    const meanDepth = typeof depth.mean_depth === 'number' ? depth.mean_depth : 1; // 0=가까움, 1=멀음 가정
    const nearScore = Math.max(closeRatio, 1 - meanDepth); // 가까울수록 1에 근접

    if (nearScore >= 0.5) { // 매우 가까움: 매우 빠른 비프 "삐삐삐삐"
      currentBeepCfg = { interval: 120, duration: 90, freq: 1200 };
      if (!proximityActive) { proximityActive = true; startProximityBeep(); }
    } else if (nearScore >= 0.3) { // 조금 가까움: "삐-삐-삐"
      currentBeepCfg = { interval: 500, duration: 140, freq: 950 };
      if (!proximityActive) { proximityActive = true; startProximityBeep(); }
    } else if (nearScore >= 0.15) { // 약간 가까움: 느린 비프
      currentBeepCfg = { interval: 900, duration: 160, freq: 820 };
      if (!proximityActive) { proximityActive = true; startProximityBeep(); }
    } else {
      stopProximityBeep();
    }
  } catch {
    // 파싱 실패 시 안전하게 중지
    stopProximityBeep();
  }
}

// 상태 복원 후 자동 시작
try {
  const savedUseBack = JSON.parse(localStorage.getItem('camera_useBack')||'true');
  if (typeof savedUseBack === 'boolean') useBack = savedUseBack;
  const savedActive = JSON.parse(localStorage.getItem('analysis_active')||'true');
  if (typeof savedActive === 'boolean') {
    isAnalysisActive = savedActive;
    if (!isAnalysisActive && toggleBtn) {
      toggleBtn.classList.remove('active');
      toggleBtn.textContent = '자동 분석 OFF';
    }
  }
} catch {}
start();
