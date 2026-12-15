"""평가: videos\\ 안의 영상을 돌려서 경보 정확도, 오탐/미탐, FPS, 체류 시간 기준별 변화를 표로 만든다.

정답은 labels.csv 에 적는다:  video,expected_alarms,note   (expected_alarms = 사람이 직접 센 "울려야 하는 횟수")

실행:  .venv\\Scripts\\python.exe evaluate.py
결과:  results\\evaluation.md (표),  results\\evaluation.csv
"""
import csv
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from zone_logic import ZoneMonitor

ROOT = Path(__file__).parent
VIDEO_DIR = ROOT / "videos"
RESULT_DIR = ROOT / "results"
LABELS = ROOT / "labels.csv"
ZONE_FILE = ROOT / "zone.json"
MAIN_DWELL = 3.0
SWEEP_DWELLS = [1.0, 2.0, 3.0, 5.0]


def track_video(path: Path):
    """영상 한 개를 추적해서 프레임별 발 위치와 처리 속도(FPS)를 돌려준다."""
    model = YOLO("yolov8n.pt")  # 영상마다 새로 불러와서 추적 번호가 이어지지 않게 함
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 120 else 15.0
    frames, infer_time = [], 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        r = model.track(frame, classes=[0], persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        infer_time += time.time() - t0
        pos = {}
        if r.boxes.id is not None:
            for box, tid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
                x1, y1, x2, y2 = box
                pos[tid] = ((x1 + x2) / 2, y2)
        frames.append(pos)
    cap.release()
    speed = len(frames) / infer_time if infer_time > 0 else 0.0
    return frames, fps, speed


def count_alarms(frames, fps, polygon, dwell):
    """저장해 둔 위치로 판정만 다시 돌려 경보 횟수를 센다 (앱과 같은 시간 계산)."""
    monitor = ZoneMonitor(polygon, dwell_sec=dwell)
    total = 0
    for i, pos in enumerate(frames):
        alarms, _ = monitor.update((i + 1) / fps, pos)
        total += len(alarms)
    return total


def score(expected, detected):
    tp = min(expected, detected)
    return tp, max(detected - expected, 0), max(expected - detected, 0)  # 맞음, 오탐, 미탐


def main():
    if not ZONE_FILE.exists():
        raise SystemExit("zone.json 이 없습니다. 먼저 zone_guard.py 로 구역을 그리세요.")
    polygon = [tuple(p) for p in json.loads(ZONE_FILE.read_text())]
    if not LABELS.exists():
        raise SystemExit("labels.csv 가 없습니다.")

    with LABELS.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("expected_alarms") or "").strip() != ""]
    if not rows:
        raise SystemExit("labels.csv 에 정답(expected_alarms)이 적힌 줄이 없습니다.")

    results = []
    for row in rows:
        path = VIDEO_DIR / row["video"].strip()
        if not path.exists():
            print(f"[건너뜀] 영상이 없음: {path.name}")
            continue
        print(f"처리 중: {path.name} ...")
        frames, fps, speed = track_video(path)
        expected = int(row["expected_alarms"])
        by_dwell = {d: count_alarms(frames, fps, polygon, d) for d in SWEEP_DWELLS}
        results.append({"video": path.name, "note": row.get("note", ""), "expected": expected,
                        "speed": speed, "by_dwell": by_dwell})

    if not results:
        raise SystemExit("평가할 영상이 없습니다.")

    RESULT_DIR.mkdir(exist_ok=True)
    lines = ["# 평가 결과", "", f"영상 {len(results)}개, 체류 시간 기준 {MAIN_DWELL:.0f}초", "",
             "## 영상별 결과", "",
             "| 영상 | 상황 | 울려야 함 | 실제 울림 | 맞음 | 오탐 | 미탐 | FPS |",
             "|---|---|---|---|---|---|---|---|"]
    tot = {"exp": 0, "det": 0, "tp": 0, "fp": 0, "fn": 0}
    csv_rows = []
    for r in results:
        det = r["by_dwell"][MAIN_DWELL]
        tp, fp, fn = score(r["expected"], det)
        tot["exp"] += r["expected"]; tot["det"] += det
        tot["tp"] += tp; tot["fp"] += fp; tot["fn"] += fn
        lines.append(f"| {r['video']} | {r['note']} | {r['expected']} | {det} | {tp} | {fp} | {fn} | {r['speed']:.1f} |")
        csv_rows.append([r["video"], r["note"], r["expected"], det, tp, fp, fn, f"{r['speed']:.1f}"])

    precision = tot["tp"] / tot["det"] * 100 if tot["det"] else 100.0
    recall = tot["tp"] / tot["exp"] * 100 if tot["exp"] else 100.0
    avg_fps = sum(r["speed"] for r in results) / len(results)
    lines += ["", "## 요약", "",
              f"- 울려야 하는 경보: {tot['exp']}회 / 실제 울린 경보: {tot['det']}회",
              f"- 맞게 울림: {tot['tp']}회, 오탐(잘못 울림): {tot['fp']}회, 미탐(못 울림): {tot['fn']}회",
              f"- 경보 정확도(맞게 울린 비율, precision): {precision:.1f}%",
              f"- 경보 재현율(울려야 할 때 울린 비율, recall): {recall:.1f}%",
              f"- 평균 처리 속도(추론+추적, CPU): {avg_fps:.1f} FPS",
              "", "## 체류 시간 기준을 바꿨을 때", "",
              "| 기준(초) | 실제 울림 | 맞음 | 오탐 | 미탐 |", "|---|---|---|---|---|"]
    for d in SWEEP_DWELLS:
        s = [score(r["expected"], r["by_dwell"][d]) for r in results]
        det = sum(r["by_dwell"][d] for r in results)
        lines.append(f"| {d:.0f} | {det} | {sum(x[0] for x in s)} | {sum(x[1] for x in s)} | {sum(x[2] for x in s)} |")

    (RESULT_DIR / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (RESULT_DIR / "evaluation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "note", "expected", "detected", "tp", "fp", "fn", "fps"])
        w.writerows(csv_rows)
    print("\n" + "\n".join(lines))
    print(f"\n저장됨: {RESULT_DIR / 'evaluation.md'}")


if __name__ == "__main__":
    main()
