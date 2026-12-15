"""zone_logic 단독 테스트. 실행: .venv\\Scripts\\python.exe test_zone_logic.py"""
from zone_logic import ZoneMonitor, point_in_polygon

SQUARE = [(100, 100), (300, 100), (300, 300), (100, 300)]


def test_point_in_polygon():
    assert point_in_polygon((200, 200), SQUARE)
    assert not point_in_polygon((50, 50), SQUARE)
    assert not point_in_polygon((400, 200), SQUARE)


def test_alarm_after_dwell():
    m = ZoneMonitor(SQUARE, dwell_sec=3.0)
    assert m.update(0.0, {1: (200, 200)})[0] == []      # 막 들어옴
    assert m.update(2.9, {1: (200, 200)})[0] == []      # 아직 3초 안 됨
    alarms, _ = m.update(3.0, {1: (200, 200)})
    assert [a[0] for a in alarms] == [1]                  # 3초 → 경보
    assert m.update(4.0, {1: (200, 200)})[0] == []      # 같은 진입에서는 한 번만


def test_pass_through_no_alarm():
    m = ZoneMonitor(SQUARE, dwell_sec=3.0)
    m.update(0.0, {1: (200, 200)})
    m.update(1.0, {1: (200, 200)})
    m.update(1.5, {1: (50, 50)})                          # 2초 만에 나감
    assert m.update(5.0, {1: (50, 50)})[0] == []


def test_reentry_can_alarm_again():
    m = ZoneMonitor(SQUARE, dwell_sec=1.0)
    m.update(0.0, {1: (200, 200)})
    assert len(m.update(1.0, {1: (200, 200)})[0]) == 1
    m.update(1.5, {1: (50, 50)})                          # 나감
    m.update(2.0, {1: (200, 200)})                        # 다시 들어옴
    assert len(m.update(3.0, {1: (200, 200)})[0]) == 1


def test_two_people_independent():
    m = ZoneMonitor(SQUARE, dwell_sec=2.0)
    m.update(0.0, {1: (200, 200), 2: (50, 50)})
    alarms, status = m.update(2.0, {1: (200, 200), 2: (50, 50)})
    assert [a[0] for a in alarms] == [1]
    assert status[2] == (False, 0.0)


def test_lost_track_removed():
    m = ZoneMonitor(SQUARE, dwell_sec=3.0, lost_sec=1.0)
    m.update(0.0, {1: (200, 200)})
    m.update(5.0, {})                                     # 5초간 안 보임 → 기록 삭제
    assert 1 not in m.tracks


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("통과:", name)
