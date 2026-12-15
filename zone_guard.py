"""zone-guard: 웹캠(또는 영상 파일)에서 사람을 추적하고, 위험구역에 3초 이상 머물면 경보.

실행:
  웹캠      .venv\\Scripts\\python.exe zone_guard.py
  영상 파일  .venv\\Scripts\\python.exe zone_guard.py --source videos\\test.mp4

조작:
  구역 그리기: 마우스 왼쪽 클릭으로 꼭짓점 찍기 → Enter(구역 확정, 최소 3점)
              r = 찍은 점 지우기,  z = 저장된 구역 다시 그리기
  q = 종료
"""
import argparse
import csv
import json
import threading
import time
import winsound
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

from zone_logic import ZoneMonitor

ROOT = Path(__file__).parent
ZONE_FILE = ROOT / "zone.json"
EVENT_DIR = ROOT / "events"
LOG_FILE = EVENT_DIR / "log.csv"

PRE_SEC, POST_SEC = 5.0, 5.0  # 경보 전후로 저장할 영상 길이


def beep():
    threading.Thread(target=lambda: winsound.Beep(1200, 400), daemon=True).start()


def draw_zone_interactively(cap, window, source_is_file):
    """화면을 보면서 마우스로 위험구역 꼭짓점을 찍는다. 확정된 점 목록을 반환(취소 시 None)."""
    points = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.setMouseCallback(window, on_mouse)
    frame = None
    while True:
        ok, new = cap.read()
        if ok:
            frame = new
        elif source_is_file:  # 영상 파일이면 첫 장면에서 멈춰서 그리기
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if frame is None:
            continue
        view = frame.copy()
        for p in points:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
        if len(points) >= 2:
            cv2.polylines(view, [__import__("numpy").array(points)], len(points) >= 3, (0, 0, 255), 2)
        cv2.putText(view, "Click points -> Enter to confirm / r reset / q quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key == 13 and len(points) >= 3:  # Enter
            if source_is_file:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return points
        elif key == ord("q"):
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호(0,1,..) 또는 영상 파일 경로")
    ap.add_argument("--dwell", type=float, default=3.0, help="경보까지 필요한 체류 시간(초)")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--redraw", action="store_true", help="저장된 구역을 무시하고 다시 그리기")
    args = ap.parse_args()

    is_file = not args.source.isdigit()
    cap = cv2.VideoCapture(args.source if is_file else int(args.source))
    if not cap.isOpened():
        raise SystemExit(f"소스를 열 수 없습니다: {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    fps_guess = src_fps if 1 < src_fps < 120 else 15.0

    window = "zone-guard"
    cv2.namedWindow(window)

    if ZONE_FILE.exists() and not args.redraw:
        polygon = [tuple(p) for p in json.loads(ZONE_FILE.read_text())]
    else:
        polygon = draw_zone_interactively(cap, window, is_file)
        if polygon is None:
            return
        ZONE_FILE.write_text(json.dumps(polygon))

    import numpy as np
    poly_np = np.array(polygon, dtype=np.int32)

    model = YOLO(args.model)
    monitor = ZoneMonitor(polygon, dwell_sec=args.dwell)

    EVENT_DIR.mkdir(exist_ok=True)
    if not LOG_FILE.exists():
        LOG_FILE.write_text("time,track_id,dwell_sec,snapshot,clip\n", encoding="utf-8")

    buffer = deque()      # (시각, 프레임) 경보 직전 영상 보관
    pending = []          # 경보 후 5초 더 모으는 중인 클립들
    alarm_until = 0.0
    prev = time.time()
    video_clock = 0.0     # 영상 파일은 처리 속도와 무관하게 영상 시간 기준으로 판정

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        wall = time.time()
        if is_file:
            video_clock += 1.0 / fps_guess
            now = video_clock
        else:
            now = wall

        result = model.track(frame, classes=[0], persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        positions, boxes = {}, {}
        if result.boxes.id is not None:
            for box, tid in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist()):
                x1, y1, x2, y2 = box
                positions[tid] = ((x1 + x2) / 2, y2)  # 발 위치(박스 아래 중앙)
                boxes[tid] = (int(x1), int(y1), int(x2), int(y2))

        alarms, status = monitor.update(now, positions)

        # 화면 그리기
        view = frame.copy()
        danger = any(inside and dwell >= args.dwell for inside, dwell in status.values())
        cv2.polylines(view, [poly_np], True, (0, 0, 255) if danger else (0, 200, 255), 2)
        for tid, (x1, y1, x2, y2) in boxes.items():
            inside, dwell = status[tid]
            color = (0, 0, 255) if inside and dwell >= args.dwell else (0, 165, 255) if inside else (0, 255, 0)
            label = f"ID {tid}" + (f"  {dwell:.1f}s" if inside else "")
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            cv2.putText(view, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.circle(view, (int((x1 + x2) / 2), y2), 4, color, -1)

        # 경보 처리: 소리, 스냅샷, 로그, 클립 예약
        for tid, dwell in alarms:
            beep()
            alarm_until = wall + 2.0
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap_path = EVENT_DIR / f"{stamp}_id{tid}.jpg"
            clip_path = EVENT_DIR / f"{stamp}_id{tid}.mp4"
            cv2.imwrite(str(snap_path), view)
            with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), tid,
                                        f"{dwell:.1f}", snap_path.name, clip_path.name])
            pending.append({"path": clip_path, "frames": [fr for _, fr in buffer],
                            "end": wall + POST_SEC})
            print(f"[경보] ID {tid}가 위험구역에 {dwell:.1f}초 머묾 → {snap_path.name}")

        if wall < alarm_until:
            cv2.putText(view, "!! DANGER ZONE !!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # 클립용 프레임 모으기 / 저장
        buffer.append((wall, view))
        while buffer and wall - buffer[0][0] > PRE_SEC:
            buffer.popleft()
        for clip in pending[:]:
            clip["frames"].append(view)
            if wall >= clip["end"]:
                h, w = view.shape[:2]
                real_fps = max(len(clip["frames"]) / (PRE_SEC + POST_SEC), 1.0)
                out = cv2.VideoWriter(str(clip["path"]), cv2.VideoWriter_fourcc(*"mp4v"), real_fps, (w, h))
                for fr in clip["frames"]:
                    out.write(fr)
                out.release()
                pending.remove(clip)

        fps = 1.0 / max(wall - prev, 1e-6)
        prev = wall
        cv2.putText(view, f"FPS {fps:.1f}  persons {len(boxes)}", (10, view.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(window, view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
