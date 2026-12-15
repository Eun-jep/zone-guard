"""평가용 영상 녹화 도구. 웹캠 화면을 videos\\clipNN.mp4 로 저장한다.

실행:  .venv\\Scripts\\python.exe record_clip.py
조작:  스페이스바 = 녹화 시작 / 정지,  q = 종료
화면에는 저장된 위험구역(zone.json)이 노란 선으로 보이지만, 저장되는 영상에는 선이 들어가지 않는다.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
VIDEO_DIR = ROOT / "videos"
ZONE_FILE = ROOT / "zone.json"
REC_FPS = 15.0       # 저장 속도 (평가 때 이 값으로 시간을 계산)
MAX_SEC = 30.0       # 너무 길어지지 않게 자동 정지


def next_clip_path() -> Path:
    n = 1
    while (VIDEO_DIR / f"clip{n:02d}.mp4").exists():
        n += 1
    return VIDEO_DIR / f"clip{n:02d}.mp4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=int, default=0, help="웹캠 번호")
    args = ap.parse_args()

    VIDEO_DIR.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit("웹캠을 열 수 없습니다. 다른 프로그램이 카메라를 쓰고 있지 않은지 확인하세요.")

    poly = None
    if ZONE_FILE.exists():
        poly = np.array(json.loads(ZONE_FILE.read_text()), dtype=np.int32)

    writer, out_path, started, last_write = None, None, 0.0, 0.0
    window = "record (space=start/stop, q=quit)"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()

        if writer is not None and now - last_write >= 1.0 / REC_FPS:
            writer.write(frame)  # 선을 그리기 전의 원본 프레임 저장
            last_write = now
        if writer is not None and now - started >= MAX_SEC:
            writer.release()
            print(f"자동 정지(최대 {MAX_SEC:.0f}초): {out_path.name}")
            writer = None

        view = frame.copy()
        if poly is not None:
            cv2.polylines(view, [poly], True, (0, 200, 255), 2)
        if writer is not None:
            cv2.putText(view, f"REC {now - started:4.1f}s  {out_path.name}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(view, "READY - press SPACE to record", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(window, view)

        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # space
            if writer is None:
                h, w = frame.shape[:2]
                out_path = next_clip_path()
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (w, h))
                started = last_write = now
                print(f"녹화 시작: {out_path.name}")
            else:
                writer.release()
                print(f"녹화 저장: {out_path.name} ({now - started:.1f}초)")
                writer = None
        elif key == ord("q"):
            break

    if writer is not None:
        writer.release()
        print(f"저장: {out_path.name}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
