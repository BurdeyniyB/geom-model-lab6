"""Перетворення в однорядкових однорідних координатах 3D: P' = P · M, де P = [x, y, z, 1].

Матриці множаться в порядку застосування: спершу M1, потім M2 → P · M1 · M2 = P · (M1 @ M2).
"""
import numpy as np

ISO_PHI = -135.0                                   # φ — поворот навколо Z (дивимось з октанта +X, +Y, +Z)
ISO_THETA = np.degrees(np.arcsin(1 / np.sqrt(3)))  # θ — поворот навколо X: sin²θ = 1/3 → 35.264°


def apply(pts, M):
    """Множення вектора точки на матрицю перетворення: [x', y', z', w'] = [x, y, z, 1] · M.

    Кожен рядок pts — точка; дописуємо одиницю (однорідна координата), множимо рядок на матрицю 4×4
    і ділимо на w' (для паралельної проекції w' = 1, ділення нічого не змінює)."""
    p = np.c_[pts, np.ones(len(pts))] @ M
    return p[:, :3] / p[:, 3:]


def shift(dx, dy, dz):
    return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [dx, dy, dz, 1]], float)


def rot_x(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]])


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]])


def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, s, 0, 0], [-s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def rotate_about(c, ax, ay, az):
    """Обертання навколо власної точки фігури C: перенести C у початок, обернути X → Y → Z, повернути назад."""
    c = np.asarray(c, float)
    return shift(*-c) @ rot_x(ax) @ rot_y(ay) @ rot_z(az) @ shift(*c)


def project_y(p):
    """Ортогональне проекціювання на площину y = p: x і z лишаються, y стає p."""
    return np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, p, 0, 1]], float)


def iso_y(phi, theta, p):
    """Матриця проекції варіанта 4 — ізометрія на площину y = p.

    M = Rz(φ) · Rx(θ) · Py(p): поворот навколо Z на φ, навколо X на θ, потім проекціювання вздовж Y.
    Ізометрія — коли всі три осі скорочуються однаково: |cos φ| = |sin φ| (φ = ±45°, ±135°)
    і sin²θ = 1/3 (θ = ±35.264°); тоді kx = ky = kz = √(2/3) ≈ 0.816.
    За інших кутів та сама матриця дає диметрію чи триметрію."""
    cf, sf = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    ct, st = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    return np.array([[cf,  0, sf * st, 0],
                     [-sf, 0, cf * st, 0],
                     [0,   0, ct,      0],
                     [0,   p, 0,       1]])


def distortion(M):
    """Коефіцієнти спотворення: довжини зображень одиничних векторів X, Y, Z на площині (x', z')."""
    return np.linalg.norm(M[:3][:, [0, 2]], axis=1)


def kind(kx, ky, kz, eps=1e-3):
    if min(kx, ky, kz) < eps:
        return 'ортогональний вид'  # одна з осей дивиться прямо на нас і стискається в точку
    eq = [abs(kx - ky) < eps, abs(ky - kz) < eps, abs(kx - kz) < eps]
    return 'ізометрія' if all(eq) else 'диметрія' if any(eq) else 'триметрія'


if __name__ == "__main__":
    for f in (45, -45, 135, -135):  # чотири ізометричні точки зору
        M = iso_y(f, ISO_THETA, 7)
        assert np.allclose(distortion(M), np.sqrt(2 / 3)) and kind(*distortion(M)) == 'ізометрія'
        assert np.allclose(apply([[1, 2, 3], [-5, 9, 4]], M)[:, 1], 7)  # усі точки лягають на площину y = p
    assert np.allclose(iso_y(30, 20, 5), rot_z(30) @ rot_x(20) @ project_y(5))  # явна формула = добуток матриць
    assert kind(*distortion(iso_y(0, 0, 0))) == 'ортогональний вид'
    assert kind(*distortion(iso_y(-45, 20, 0))) == 'диметрія'
    assert kind(*distortion(iso_y(-30, 20, 0))) == 'триметрія'
    assert np.allclose(apply([[1, 0, 0]], rot_z(90)), [[0, 1, 0]])  # X → Y
    assert np.allclose(apply([[0, 1, 0]], rot_x(90)), [[0, 0, 1]])  # Y → Z
    assert np.allclose(apply([[0, 0, 1]], rot_y(90)), [[1, 0, 0]])  # Z → X
    c = np.array([3.0, -2, 10])
    assert np.allclose(apply([c], rotate_about(c, 30, 40, 50)), [c])  # власна точка лишається на місці
    pts = np.random.default_rng(1).random((5, 3)) * 100
    assert np.allclose(apply(pts, rotate_about(c, 360, -360, 720)), pts)
    assert np.allclose(apply(pts, shift(1, 2, 3)), pts + [1, 2, 3])
    print("ok")
