"""Варіант 4: гіперболічний конус у векторно-параметричній формі та контур лаб. 3 на його UV-сітці.

    r(u, v) = ( a·u·ch v,   b·u·sh v,   h·u ),     u ∈ [u0; u1],  v ∈ [−V; V]

За зразком параболічного конуса з example (x = a·v·u, y = b·v²·u, z = h·u): напрямна — гіпербола
x²/a² − y²/b² = 1 у площині z = h (це u = 1), твірні — прямі з вершини O (u = 0) через точки напрямної.
Неявне рівняння: x²/a² − y²/b² = z²/h², тобто переріз площиною z = c — гіпербола (звідси назва).
Друга гілка гіперболи (x < 0) — та сама формула з −ch v.
"""
from dataclasses import dataclass
import numpy as np
import conic as K
import figure as F
import transforms2d as T2


@dataclass
class HyperbolicCone:
    a: float = 50       # піввісь гіперболи-напрямної вздовж X
    b: float = 50       # уявна піввісь вздовж Y
    h: float = 160      # висота напрямної (u = 1 → z = h)
    u0: float = 0.0     # u від … до … (u = 0 — вершина конуса)
    u1: float = 1.0
    V: float = 1.2      # v від −V до V
    nu: int = 12        # кількість кроків сітки за u
    nv: int = 24        # кількість кроків сітки за v
    both: bool = True   # будувати й другу гілку (x < 0)

    def problem(self):
        """Чому з такими параметрами поверхню не побудувати (None — усе гаразд)."""
        if self.a <= 0 or self.b <= 0 or self.h == 0:
            return 'Потрібно a > 0, b > 0, h ≠ 0'
        if self.u0 >= self.u1:
            return 'Потрібно u від < u до'
        if not 0 < self.V <= 4:
            return 'V — від 0 до 4 (ch 4 ≈ 27, далі поверхня занадто велика)'
        if not (1 <= int(self.nu) <= 80 and 2 <= int(self.nv) <= 120):
            return 'Кроків сітки: за u від 1 до 80, за v від 2 до 120'
        return None

    def point(self, u, v, sign=1):
        """Векторно-параметричне рівняння: точка поверхні для параметрів (u, v); u, v — числа або масиви."""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        return np.stack([sign * self.a * u * np.cosh(v), self.b * u * np.sinh(v), self.h * u], axis=-1)

    def signs(self):
        return (1, -1) if self.both else (1,)

    def grid(self):
        """Вузли UV-сітки: (гілки, nu+1, nv+1, 3). Рядок G[i] — лінія u = const (дуга гіперболи),
        стовпець G[:, j] — лінія v = const (твірна, пряма через вершину)."""
        u = np.linspace(self.u0, self.u1, int(self.nu) + 1)
        v = np.linspace(-self.V, self.V, int(self.nv) + 1)
        U, Vv = np.meshgrid(u, v, indexing='ij')
        return np.stack([self.point(U, Vv, s) for s in self.signs()])

    def lines(self):
        """Ламані сітки для малювання: усі рядки й усі стовпці кожної гілки."""
        out = []
        for G in self.grid():
            out += list(G) + list(G.transpose(1, 0, 2))
        return out

    def pivot(self):
        """Власна точка поверхні для обертання: на її осі (Oz), посередині висоти."""
        return np.array([0, 0, self.h * (self.u0 + self.u1) / 2])

    def axis(self):
        """Власна вісь поверхні: відрізок осі Oz від вершини до рівня напрямної."""
        return np.array([[0, 0, self.h * min(0, self.u0)], [0, 0, self.h * self.u1]])

    def uv(self, pq):
        """Частки сітки (p, q) ∈ [0; 1]² → параметри: v = −V + 2V·p,  u = u0 + (u1 − u0)·q."""
        pq = np.asarray(pq, float)
        return self.u0 + (self.u1 - self.u0) * pq[..., 1], -self.V + 2 * self.V * pq[..., 0]

    def inside(self, u, v, eps=1e-9):
        return (u >= self.u0 - eps) & (u <= self.u1 + eps) & (np.abs(v) <= self.V + eps)


def contour_source(n=12):
    """Контур №27 з лаб. 3/4 (два дзвоники на стрічці та дві зірочки): замкнені ламані, по одній на контур."""
    return [K.points(*K.split(c.P), c.f, n).reshape(-1, 2) for c in F.initial()]


def normalize(polys):
    """Центр рамки контуру → (0, 0), більша сторона рамки → 1; пропорції контуру зберігаються."""
    allp = np.vstack(polys)
    lo, hi = allp.min(0), allp.max(0)
    c, D = (lo + hi) / 2, (hi - lo).max()
    return [(p - c) / D for p in polys]


def placement(cone, du, dv, deg, k):
    """Матриця 3×3 розміщення контуру на UV-сітці (у частках сітки p, q), рядкова конвенція лаб. 3.

    Масштаб k, зсув pivot-point з (0, 0) у точку (pc, qc) — це u = (u0+u1)/2 + Δu, v = Δv,
    потім обертання навколо pivot: T(−C) · R(φ) · T(C)."""
    pc = (dv + cone.V) / (2 * cone.V)
    qc = ((cone.u0 + cone.u1) / 2 + du - cone.u0) / (cone.u1 - cone.u0)
    return T2.scale(k) @ T2.shift(pc, qc) @ T2.rotate(pc, qc, deg), np.array([pc, qc])


def contour_uv(cone, polys, M):
    """Контур на сітці: кожна ламана → масиви (u, v) її точок."""
    return [cone.uv(T2.apply(p, M)) for p in polys]


def contour_3d(cone, uv):
    """Нанесення на поверхню: кожна точка контуру (u, v) підставляється в рівняння поверхні r(u, v)."""
    return [cone.point(u, v) for u, v in uv]


if __name__ == "__main__":
    import transforms3d as T3
    rng = np.random.default_rng(2)
    for cone in (HyperbolicCone(), HyperbolicCone(a=90, b=40, h=-120, u0=-1, u1=1.2, V=2, nu=7, nv=9)):
        assert cone.problem() is None
        G = cone.grid()
        x, y, z = G[..., 0], G[..., 1], G[..., 2]
        assert np.allclose(x ** 2 / cone.a ** 2 - y ** 2 / cone.b ** 2, z ** 2 / cone.h ** 2)  # неявне рівняння
        assert G.shape == (len(cone.signs()), cone.nu + 1, cone.nv + 1, 3)
        assert np.allclose(G[0, :, :, 2], cone.h * np.linspace(cone.u0, cone.u1, cone.nu + 1)[:, None])  # z = h·u
        gen = G[0, :, 3]  # твірна v = const: усі точки на прямій через вершину O
        assert np.allclose(np.cross(gen, gen[-1]), 0)
        assert np.allclose(cone.point(1, 0), [cone.a, 0, cone.h])  # вершина гіперболи-напрямної
    assert HyperbolicCone(u0=1, u1=0.5).problem() and HyperbolicCone(a=0).problem()
    assert len(HyperbolicCone(both=False).lines()) == 12 + 1 + 24 + 1

    cone = HyperbolicCone()
    polys = normalize(contour_source())
    allp = np.vstack(polys)
    assert np.allclose((allp.min(0) + allp.max(0)) / 2, 0) and np.isclose((allp.max(0) - allp.min(0)).max(), 1)
    M, C = placement(cone, 0.1, -0.3, 0, 0.5)
    assert np.allclose(T2.apply([[0, 0]], M), [C])  # pivot контуру → точка (pc, qc)
    u, v = cone.uv(C)
    assert np.isclose(u, 0.6) and np.isclose(v, -0.3)
    M2, C2 = placement(cone, 0.1, -0.3, 73, 0.5)
    assert np.allclose(C2, C) and np.allclose(T2.apply([[0, 0]], M2), [C])  # обертання не зсуває pivot
    M3, _ = placement(cone, 0.1, -0.3, 360, 0.5)
    assert np.allclose(T2.apply(allp, M3), T2.apply(allp, M))  # оберт на 360° — той самий контур
    for P in contour_3d(cone, contour_uv(cone, polys, M2)):  # нанесений контур лежить на поверхні
        x, y, z = P.T
        assert np.allclose(x ** 2 / cone.a ** 2 - y ** 2 / cone.b ** 2, z ** 2 / cone.h ** 2)
    # Евклідове перетворення поверхні: та сама матриця для сітки й контуру → контур лишається на поверхні
    W = T3.rotate_about(cone.pivot(), 25, -40, 70) @ T3.shift(30, -20, 15)
    P = T3.apply(contour_3d(cone, contour_uv(cone, polys, M2))[0], W)
    back = T3.apply(P, np.linalg.inv(W))
    x, y, z = back.T
    assert np.allclose(x ** 2 / cone.a ** 2 - y ** 2 / cone.b ** 2, z ** 2 / cone.h ** 2)
    assert np.allclose(T3.apply([cone.pivot()], T3.rotate_about(cone.pivot(), 25, -40, 70)), [cone.pivot()])
    print('контурів:', len(polys), 'точок контуру:', len(allp), 'ok')
