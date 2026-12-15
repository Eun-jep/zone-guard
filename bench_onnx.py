"""PyTorch(.pt) 와 ONNX(.onnx) 속도·결과 비교. 같은 영상 12개로 FPS를 재고, 경보 결과가 같은지도 확인한다.

실행:  .venv\\Scripts\\python.exe bench_onnx.py
결과:  results\\onnx_compare.md
"""
import csv
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from evaluate import LABELS, MAIN_DWELL, VIDEO_DIR, ZONE_FILE, count_alarms, RESULT_DIR

WARMUP = 5  # 처음 몇 프레임은 준비 시간이 섞여서 속도 계산에서 뺀다


def run(weights, path):
    model = YOLO(weights, task="detect")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 120 else 15.0
    frames, times = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        r = model.track(frame, classes=[0], persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        times.append(time.time() - t0)
        pos = {}
        if r.boxes.id is not None:
            for box, tid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
                pos[tid] = ((box[0] + box[2]) / 2, box[3])
        frames.append(pos)
    cap.release()
    timed = times[WARMUP:] or times
    return frames, fps, len(timed) / sum(timed)


def main():
    polygon = [tuple(p) for p in json.loads(ZONE_FILE.read_text())]
    with LABELS.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("expected_alarms") or "").strip() != ""]

    out = []
    for row in rows:
        path = VIDEO_DIR / row["video"].strip()
        if not path.exists():
            continue
        print(f"처리 중: {path.name}")
        res = {}
        for name in ("yolov8n.pt", "yolov8n.onnx"):
            frames, fps, speed = run(name, path)
            res[name] = (count_alarms(frames, fps, polygon, MAIN_DWELL), speed)
        out.append((path.name, int(row["expected_alarms"]), res))

    pt_fps = sum(o[2]["yolov8n.pt"][1] for o in out) / len(out)
    ox_fps = sum(o[2]["yolov8n.onnx"][1] for o in out) / len(out)
    same = sum(1 for o in out if o[2]["yolov8n.pt"][0] == o[2]["yolov8n.onnx"][0])

    lines = ["# PyTorch vs ONNX 비교", "",
             f"영상 {len(out)}개, CPU, 입력 크기 640, 체류 시간 {MAIN_DWELL:.0f}초", "",
             "| 영상 | 울려야 함 | PyTorch 울림 | ONNX 울림 | PyTorch FPS | ONNX FPS |",
             "|---|---|---|---|---|---|"]
    for name, exp, res in out:
        p, o = res["yolov8n.pt"], res["yolov8n.onnx"]
        lines.append(f"| {name} | {exp} | {p[0]} | {o[0]} | {p[1]:.1f} | {o[1]:.1f} |")
    lines += ["", "## 요약", "",
              f"- 평균 FPS: PyTorch {pt_fps:.1f} → ONNX {ox_fps:.1f} (ONNX가 {ox_fps / pt_fps:.2f}배)",
              f"- 경보 결과가 같은 영상: {same}/{len(out)}개",
              "- FPS는 탐지+추적 시간만 잰 값(영상 읽기·화면 그리기 제외), 처음 5프레임 제외"]
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / "onnx_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
