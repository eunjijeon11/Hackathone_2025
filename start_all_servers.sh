#!/bin/bash

echo "============================================================"
echo "두 개의 서버를 동시에 시작합니다"
echo "============================================================"
echo ""
echo "포트 5000: Qwen Surveillance (GPU 0)"
echo "포트 5001: Depth Analysis (GPU 1)"
echo ""
echo "============================================================"
echo ""

# Qwen 서버 먼저 시작 (GPU 0, 백그라운드)
echo "Starting Qwen Server (GPU 0, Port 5000)..."
CUDA_VISIBLE_DEVICES=0 python qwen_server.py &
QWEN_PID=$!

# 2초 대기
sleep 2

# Depth 서버 시작 (GPU 1, 백그라운드)
echo "Starting Depth Server (GPU 1, Port 5001)..."
CUDA_VISIBLE_DEVICES=1 python depth_server.py &
DEPTH_PID=$!

echo ""
echo "============================================================"
echo "서버 시작 완료!"
echo "============================================================"
echo ""
echo "Qwen Server PID: $QWEN_PID (포트 5000)"
echo "Depth Server PID: $DEPTH_PID (포트 5001)"
echo ""
echo "브라우저에서 접속: http://localhost:5000/camera"
echo ""
echo "서버 중지: Ctrl+C 또는 kill $QWEN_PID $DEPTH_PID"
echo "============================================================"

# 모든 프로세스가 종료될 때까지 대기
wait
