"""위험구역 판정 로직 (카메라·YOLO와 분리해서 단독으로 테스트할 수 있게 만듦)."""
from dataclasses import dataclass, field

import cv2
import numpy as np


def point_in_polygon(point, polygon) -> bool:
    """점이 다각형 안(경계 포함)에 있으면 True."""
    contour = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


@dataclass
class _Track:
    entered_at: float | None = None  # 구역에 들어온 시각 (밖이면 None)
    last_seen: float = 0.0
    alarmed: bool = False  # 이번 진입에서 이미 경보를 냈는가


@dataclass
class ZoneMonitor:
    polygon: list
    dwell_sec: float = 3.0  # 이 시간 이상 머물러야 경보
    lost_sec: float = 1.0  # 이 시간 동안 안 보이면 추적 종료로 보고 기록 삭제
    tracks: dict = field(default_factory=dict)

    def update(self, now: float, positions: dict):
        """positions: {track_id: (x, y)} (사람 발 위치).

        반환: (alarms, status)
          alarms = 이번 프레임에 새로 경보가 난 [(track_id, 체류시간)]
          status = {track_id: (구역 안 여부, 체류시간 초)}  (화면 표시용)
        """
        alarms, status = [], {}
        for tid, pos in positions.items():
            tr = self.tracks.setdefault(tid, _Track())
            tr.last_seen = now
            if point_in_polygon(pos, self.polygon):
                if tr.entered_at is None:
                    tr.entered_at = now
                dwell = now - tr.entered_at
                if dwell >= self.dwell_sec and not tr.alarmed:
                    tr.alarmed = True
                    alarms.append((tid, dwell))
                status[tid] = (True, dwell)
            else:
                tr.entered_at, tr.alarmed = None, False  # 나가면 초기화 → 다시 들어오면 새 경보 가능
                status[tid] = (False, 0.0)

        for tid in [t for t, tr in self.tracks.items() if now - tr.last_seen > self.lost_sec]:
            del self.tracks[tid]
        return alarms, status
