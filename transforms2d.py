"""Евклідові перетворення в однорідних координатах (як у лаб. 1): рядок точки P = [x, y, 1], P' = P · M."""
import numpy as np


def apply(pts, M):
    return (np.c_[pts, np.ones(len(pts))] @ M)[:, :2]


def shift(dx, dy):
    """x' = x + dx,  y' = y + dy."""
    return np.array([[1, 0, 0], [0, 1, 0], [dx, dy, 1]], float)


def rot0(deg):
    """Поворот навколо початку координат: x' = x·cos φ − y·sin φ,  y' = x·sin φ + y·cos φ."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def rotate(cx, cy, deg):
    """Обертання навколо довільної точки C: T(−C) · R(φ) · T(C)."""
    return shift(-cx, -cy) @ rot0(deg) @ shift(cx, cy)


def mirror(cx, cy, deg):
    """Симетрія відносно прямої через C під кутом φ до Ox: T(−C) · R(−φ) · S_x · R(φ) · T(C), S_x: y' = −y."""
    return shift(-cx, -cy) @ rot0(-deg) @ np.diag([1.0, -1, 1]) @ rot0(deg) @ shift(cx, cy)


def scale(s):
    """Рівномірне масштабування (лише для розміщення шаблонів фігури, не для користувача)."""
    return np.diag([s, s, 1.0])


if __name__ == "__main__":
    p = np.array([[10.0, 5.0], [-3, 7]])
    assert np.allclose(apply(p, rotate(70, 70, 360)), p)
    assert np.allclose(apply(p, rotate(2, 3, 90) @ rotate(2, 3, -90)), p)
    assert np.allclose(apply([[1, 0]], rotate(0, 0, 90)), [[0, 1]])
    assert np.allclose(apply(p, mirror(0, 0, 0)), p * [1, -1])            # відносно Ox
    assert np.allclose(apply(p, mirror(0, 0, 90)), p * [-1, 1])           # відносно Oy
    assert np.allclose(apply(p, mirror(4, 4, 45)), p[:, ::-1])           # відносно y = x
    assert np.allclose(apply(apply(p, mirror(1, 2, 30)), mirror(1, 2, 30)), p)  # S² = E
    for M in (shift(3, 4), rotate(5, -2, 37), mirror(1, 2, 30)):           # евклідові: відстані зберігаються
        q = apply(p, M)
        assert np.isclose(np.linalg.norm(q[0] - q[1]), np.linalg.norm(p[0] - p[1]))
    print("ok")
