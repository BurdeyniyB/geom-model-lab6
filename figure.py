"""Контур №27: два дзвоники на стрічці та дві зірочки. Ціль анімації — сніговик із точних кіл.

Кожен замкнений контур — масив P = [A0, C0, A1, C1, …] (вузли A й реперні точки C по черзі),
масив f — інженерний дискримінант кожного сегмента, і масив smooth — тип кожного вузла
(вузлова точка з гладкістю 1-го порядку чи точка зламу, лаб. 4).
"""
from dataclasses import dataclass
import numpy as np
import conic as K
import smooth as S
import transforms2d as T

Q = K.F_CIRCLE_90  # чверть кола / еліпса

# Дзвоник у локальних координатах: (вузол A, керуюча точка C, f); сегмент іде від A до наступного A.
BELL = [
    ((-26, -22), (-17, -26), 0.5),    # обідок ліворуч
    ((-7, -26), (-7, -33), Q),        # язичок — півколо з двох чвертей
    ((0, -33), (7, -33), Q),
    ((7, -26), (17, -26), 0.5),       # обідок праворуч
    ((26, -22), (17, -17), 0.5),      # розтруб (увігнута дуга)
    ((17, -6), (17, 8), 0.5),         # бік
    ((12, 18), (7.25, 27.5), 0.45),   # купол
    ((4, 27.5), (4, 36), Q),          # вушко — половина еліпса
    ((0, 36), (-4, 36), Q),
    ((-4, 27.5), (-7.25, 27.5), 0.45),
    ((-12, 18), (-17, 8), 0.5),
    ((-17, -6), (-17, -17), 0.5),
]

# Осьова лінія стрічки: точка, напрям руху (°), півширина. Між сусідніми точками стрічка
# повертає лише в один бік — інакше дугу другого порядку не побудувати (у неї немає перегину).
RIBBON = [
    ((-2, 50), 182, 2.5),
    ((-38, 42), 210, 4),
    ((-54, 22), 270, 5),
    ((-42, 2), 325, 5),
    ((-16, -5), 360, 4.5),
    ((6, -16), 295, 4),
    ((9, -38), 265, 2),
]


@dataclass
class Contour:
    P: np.ndarray       # (2n, 2): A0, C0, A1, C1, …
    f: np.ndarray       # (n,)
    smooth: np.ndarray  # (n,) bool: True — вузлова точка (гладкість 1-го порядку), False — точка зламу

    def copy(self):
        return Contour(self.P.copy(), self.f.copy(), self.smooth.copy())


def from_table(rows, M=np.eye(3)):
    """Тип вузлів визначаємо за формою: там, де C_{k−1}, A_k, C_k на одній прямій, — вузлова точка."""
    P = T.apply(np.array([p for a, c, _ in rows for p in (a, c)], float), M)
    return Contour(P, np.array([f for *_, f in rows], float), S.detect(P))


def ribbon(spine, notch=1.6):
    """Стрічка: права кромка вперед, «ластівчин хвіст» на кінці, ліва кромка назад, хвіст на початку.
    Кромки — зсунуті на ± півширину копії осьової лінії; C — перетин їхніх дотичних."""
    pts, rows = [], []
    for (x, y), a, h in spine:
        n = np.array([-np.sin(np.radians(a)), np.cos(np.radians(a))])  # ліва нормаль
        pts.append((np.array([x, y]) - h * n, np.array([x, y]) + h * n))
    t = lambda a: np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    line = lambda A, B: (A, (A + B) / 2, 0.5)  # C посередині AB — сегмент вироджується у відрізок
    k = len(spine) - 1
    for i in range(k):  # права кромка
        (R0, _), (R1, _) = pts[i], pts[i + 1]
        rows.append((R0, K.tangent_cross(R0, spine[i][1], R1, spine[i + 1][1]), 0.5))
    tail = np.array(spine[k][0]) - notch * spine[k][2] * t(spine[k][1])
    rows += [line(pts[k][0], tail), line(tail, pts[k][1])]
    for i in range(k, 0, -1):  # ліва кромка у зворотному напрямі
        (_, L0), (_, L1) = pts[i], pts[i - 1]
        rows.append((L0, K.tangent_cross(L0, spine[i][1] + 180, L1, spine[i - 1][1] + 180), 0.5))
    head = np.array(spine[0][0]) + notch * spine[0][2] * t(spine[0][1])
    rows += [line(pts[0][1], head), line(head, pts[0][0])]
    return from_table(rows)


def star(cx, cy, R, r, deg, pull=0.15):
    """П'ятикутна зірка: вузли по черзі на колах R і r, C — середина ребра, зсунута до центру (увігнуті ребра)."""
    ang = np.radians(deg + 36 * np.arange(10))
    A = np.c_[np.cos(ang), np.sin(ang)] * np.where(np.arange(10) % 2, r, R)[:, None]
    C = (A + np.roll(A, -1, axis=0)) / 2 * (1 - pull)
    return from_table([(a + [cx, cy], c + [cx, cy], 0.5) for a, c in zip(A, C)])


def initial():
    bell1 = from_table(BELL, T.scale(0.8) @ T.rot0(-18) @ T.shift(24, 72))
    bell2 = from_table(BELL, T.scale(0.75) @ T.rot0(32) @ T.shift(30, -62))
    return [bell1, ribbon(RIBBON), bell2, star(70, -18, 13, 5.5, 90), star(64, -92, 9, 4, 70)]


# Ціль анімації: сніговик. Кожен контур переходить у коло (центр, радіус) з тією ж кількістю дуг.
SNOWMAN = [((0, 62), 20), ((0, 10), 32), ((0, -66), 44), ((-7, 66), 3), ((7, 66), 3)]


def target(contours):
    """Коло для кожного контуру: перший вузол — у тому ж напрямку від центру, що й у вихідному контурі."""
    res = []
    for c, (ctr, R) in zip(contours, SNOWMAN):
        A = c.P[0::2]
        d = A[0] - A.mean(axis=0)
        P, f = K.circle(np.array(ctr, float), R, len(A), np.arctan2(d[1], d[0]))
        res.append(Contour(P, f, np.ones(len(f), bool)))  # у колі всі вузли гладкі
    return res


def blend(src, dst, t):
    """Кадр анімації: лінійна інтерполяція точок багатокутника та f із плавним стартом і зупинкою.
    Лінійна інтерполяція ламає гладкість у вузлових точках, тож кадр виправляє S.repair (лаб. 4)."""
    s = 3 * t * t - 2 * t ** 3
    return [Contour(S.repair((1 - s) * a.P + s * b.P, a.smooth), (1 - s) * a.f + s * b.f, a.smooth)
            for a, b in zip(src, dst)]


def signed_area(P):
    x, y = P[0::2].T
    return (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


if __name__ == "__main__":
    cs = initial()
    for c in cs:
        assert len(c.P) == 2 * len(c.f) and signed_area(c.P) > 0  # усі контури обходяться проти годинникової
    ts = target(cs)
    for t, (ctr, R) in zip(ts, SNOWMAN):
        pts = K.points(*K.split(t.P), t.f, 30)
        assert np.allclose(np.linalg.norm(pts - ctr, axis=2), R)
    assert all(np.allclose(b.P, a.P) for a, b in zip(cs, blend(cs, ts, 0)))
    assert all(np.allclose(b.P, a.P) and np.allclose(b.f, a.f) for a, b in zip(ts, blend(cs, ts, 1)))
    print('контурів:', len(cs), 'сегментів:', sum(len(c.f) for c in cs), "ok")
