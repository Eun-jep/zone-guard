"""웹캠 연결 + 사람 탐지 테스트. 종료: q 키."""
import time

import cv2
from ultralytics import YOLO

CAMERA_INDEX = 0  # 웹캠이 안 잡히면 1, 2로 바꿔 보기
model = YOLO("yolov8n.pt")  # 가장 작은 모델 (처음 실행 시 자동 다운로드, 약 6MB)

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise SystemExit("웹캠을 열 수 없습니다. CAMERA_INDEX를 바꾸거나 카메라 앱이 켜져 있는지 확인하세요.")

prev = time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    result = model(frame, classes=[0], verbose=False)[0]  # class 0 = person
    annotated = result.plot()

    now = time.time()
    fps = 1.0 / max(now - prev, 1e-6)
    prev = now
    cv2.putText(annotated, f"FPS {fps:.1f}  persons {len(result.boxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("zone-guard webcam test", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
