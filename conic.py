"""Криві другого порядку в інженерному вигляді (метод 3, варіант 4).

Сегмент задано характеристичним трикутником A, C, B (A, B — кінці дуги, C — точка перетину
дотичних у A та B) та інженерним дискримінантом f ∈ (0; 1):

            (1−f)(1−t)²·A + 2f·t(1−t)·C + (1−f)·t²·B
    P(t) = ──────────────────────────────────────────,   t ∈ [0; 1]
            (1−f)(1−t)²   + 2f·t(1−t)   + (1−f)·t²

Точка «плеча» S = P(½) лежить на медіані MC (M — середина AB) і MS : MC = f.
f < ½ — дуга еліпса, f = ½ — парабола, f > ½ — гіпербола.
"""
import numpy as np

F_CIRCLE_90 = np.cos(np.pi / 4) / (1 + np.cos(np.pi / 4))  # чверть кола: f = cos α / (1 + cos α), α = 45°


def split(P):
    """Контур зберігається як A0, C0, A1, C1, …; кінець сегмента i — це початок наступного (контур замкнений)."""
    A, C = P[0::2], P[1::2]
    return A, C, np.roll(A, -1, axis=0)


def points(A, C, B, f, n=24):
    """Точки всіх сегментів одразу: A, C, B — (m, 2), f — (m,). Результат — (m, n+1, 2)."""
    t = np.linspace(0, 1, n + 1)[None, :, None]
    f = np.asarray(f, float)[:, None, None]
    a, c, b = (1 - f) * (1 - t) ** 2, 2 * f * t * (1 - t), (1 - f) * t ** 2  # вагові функції
    return (a * A[:, None] + c * C[:, None] + b * B[:, None]) / (a + c + b)


def shoulder(A, C, B, f):
    """Точка плеча S = P(½) = M + f·(C − M)."""
    M = (A + B) / 2
    return M + np.asarray(f, float)[..., None] * (C - M)


def kind(f):
    return 'еліпс' if f < 0.5 - 1e-9 else 'гіпербола' if f > 0.5 + 1e-9 else 'парабола'


def weight(f):
    """Та сама крива як раціональна крива Безьє: вага середньої точки w = f / (1 − f)."""
    return f / (1 - f)


def tangent_cross(A, a_deg, B, b_deg):
    """C — перетин дотичної в A (напрям a_deg) з дотичною в B (напрям b_deg)."""
    da = np.array([np.cos(np.radians(a_deg)), np.sin(np.radians(a_deg))])
    db = np.array([np.cos(np.radians(b_deg)), np.sin(np.radians(b_deg))])
    s, u = np.linalg.solve(np.c_[da, -db], np.subtract(B, A))  # A + s·da = B + u·db
    assert s > 0 and u < 0, 'дуга другого порядку не має точки перегину: C має лежати між дотичними'
    return np.asarray(A, float) + s * da


def circle(center, R, n, a0=0.0, sign=1):
    """Точне коло з n дуг: вузли на колі, C — на відстані R / cos α, f = cos α / (1 + cos α), α = π/n."""
    al = np.pi / n
    ang = a0 + sign * 2 * al * np.arange(n)
    A = np.c_[np.cos(ang), np.sin(ang)] * R
    C = np.c_[np.cos(ang + sign * al), np.sin(ang + sign * al)] * R / np.cos(al)
    P = np.empty((2 * n, 2))
    P[0::2], P[1::2] = A, C
    return P + center, np.full(n, np.cos(al) / (1 + np.cos(al)))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    A, C, B = rng.normal(size=(3, 5, 2)) * 10
    f = rng.uniform(0.05, 0.95, 5)
    pts = points(A, C, B, f, 40)
    assert np.allclose(pts[:, 0], A) and np.allclose(pts[:, -1], B)        # проходить через кінці
    assert np.allclose(pts[:, 20], shoulder(A, C, B, f))                     # P(½) = S
    n = 10 ** 5  # P'(0) = 2w·(C − A): дотична в A напрямлена до C
    fine = points(A, C, B, f, n)
    assert np.allclose((fine[:, 1] - fine[:, 0]) * n, 2 * weight(f)[:, None] * (C - A), rtol=1e-3)
    t = np.linspace(0, 1, 41)[:, None]  # f = ½ — звичайна квадратична крива Безьє (парабола)
    bez = (1 - t) ** 2 * A[0] + 2 * t * (1 - t) * C[0] + t ** 2 * B[0]
    assert np.allclose(points(A[:1], C[:1], B[:1], [0.5], 40)[0], bez)
    P, fc = circle([3, -2], 7, 6)  # точне коло: усі точки на відстані R від центру
    assert np.allclose(np.linalg.norm(points(*split(P), fc, 50) - [3, -2], axis=2), 7)
    a90 = points(np.array([[1., 0]]), np.array([[1., 1]]), np.array([[0., 1]]), [F_CIRCLE_90], 30)[0]
    assert np.allclose(np.linalg.norm(a90, axis=1), 1)                        # чверть кола
    M = np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [5, -3, 1]])                # поворот + зсув
    h = lambda p: (np.c_[p, np.ones(len(p))] @ M)[:, :2]
    moved = points(h(A), h(C), h(B), f, 40)  # перетворити точки багатокутника = перетворити криву
    assert np.allclose(moved, h(pts.reshape(-1, 2)).reshape(moved.shape))
    assert np.allclose(tangent_cross([0, 0], 0, [2, 2], 90), [2, 0])
    print("ok")
