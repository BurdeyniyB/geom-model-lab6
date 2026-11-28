"""Гладкість 1-го порядку у вузлах контуру з кривих 2-го порядку (нове в лаб. 4).

Контур — P = [A0, C0, A1, C1, …]: вузли A (парні індекси) і реперні точки C (непарні).
Сегмент k — дуга з характеристичним трикутником A_k, C_k, A_{k+1}. За будь-якого f дотична
до дуги в A_k напрямлена до C_k, а в A_{k+1} — від C_k:  P'(0) = 2w·(C − A),  P'(1) = 2w·(B − C).

Отже у вузлі A_k стикуються дотичні C_{k−1}→A_k і A_k→C_k. Гладкість 1-го порядку:
C_{k−1}, A_k, C_k лежать на одній прямій і A_k — між ними (кут C_{k−1} A_k C_k = 180°).

smooth[k] = True  — вузлова точка: гладкість підтримується за будь-якого редагування;
smooth[k] = False — точка зламу: дотичні ліворуч і праворуч незалежні.

У кривої 2-го порядку одна реперна точка на сегмент, тож C_k — крайня реперна точка
одночасно для обох кінців сегмента, A_k і A_{k+1}.
"""
import numpy as np

EPS = 1e-9
FAR = 50  # реперна точка не далі за FAR хорд від вузла — інакше дуга «вилітає» за межі екрана


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > EPS else None


def angle(P, k):
    """Кут C_{k−1} A_k C_k у градусах; 180° — вузол гладкий."""
    a = 2 * k
    u, v = unit(P[a - 1] - P[a]), unit(P[(a + 1) % len(P)] - P[a])
    if u is None or v is None:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def speeds(P, f, k):
    """|P'| ліворуч і праворуч від вузла A_k: 2w_{k−1}·|A_k − C_{k−1}| та 2w_k·|C_k − A_k|.
    Їхня рівність була б уже параметричною гладкістю C1 — для форми кривої її не потрібно."""
    a, w = 2 * k, np.asarray(f) / (1 - np.asarray(f))
    return (2 * w[k - 1] * np.linalg.norm(P[a] - P[a - 1]),
            2 * w[k] * np.linalg.norm(P[(a + 1) % len(P)] - P[a]))


def detect(P, tol=0.5):
    """Початкові позначки: вузол гладкий, якщо кут між дотичними відрізняється від 180° менш ніж на tol."""
    return np.array([angle(P, k) > 180 - tol for k in range(len(P) // 2)])


def cross(A, e, B, d):
    """Перетин променів A + s·e та B + u·d (s, u > 0); None — промені не перетинаються."""
    M = np.c_[e, -d]
    if abs(np.linalg.det(M)) < EPS:  # дотичні паралельні
        return None
    s, u = np.linalg.solve(M, B - A)
    return A + s * e if s > EPS and u > EPS else None


def place(P, smooth, a, o, e, r):
    """Нове положення реперної точки o (сусідньої з вузлом a) на промені з a у напрямку e.

    b — другий кінець сегмента точки o. Якщо b — точка зламу, точка o просто повертається
    навколо a, зберігаючи відстань r. Якщо b — теж вузлова точка, її дотичну змінювати не можна
    (інакше злам з'явився б уже в b), тож o стає перетином дотичних в a та b — саме так
    означена реперна точка кривої 2-го порядку. None — перетину немає, такої дуги не існує."""
    b = (2 * o - a) % len(P)
    if not smooth[b // 2]:
        return P[a] + r * e
    d = unit(P[o] - P[b])
    X = None if d is None else cross(P[a], e, P[b], d)
    if X is None or np.linalg.norm(X - P[a]) > FAR * np.linalg.norm(P[b] - P[a]):
        return None
    return X


def drag(P, smooth, j, q):
    """Перемістити точку j у положення q, зберігаючи гладкість у всіх вузлових точках.
    Повертає нові точки або None, якщо гладкість не зберегти (тоді точка залишається на місці)."""
    P, n2, q = P.copy(), len(P), np.asarray(q, float)
    if j % 2 == 0:
        # Вузол: обидві сусідні C рухаються разом із ним — напрямки дотичних у самому вузлі не змінюються.
        moves = [(j, o, unit(P[o] - P[j]), np.linalg.norm(P[o] - P[j])) for o in ((j - 1) % n2, (j + 1) % n2)]
        P[j] = q
    else:
        # Реперна точка C_j: у кожному гладкому кінці сегмента протилежна реперна точка
        # переходить на продовження прямої C_j → A, по інший бік від вузла.
        P[j] = q
        moves = [(a, o, unit(P[a] - q), np.linalg.norm(P[o] - P[a]))
                 for a in ((j - 1) % n2, (j + 1) % n2) if smooth[a // 2]
                 for o in [(2 * a - j) % n2]]
    for a, o, e, r in moves:
        X = None if e is None else place(P, smooth, a, o, e, r)
        if X is None:
            return None
        P[o] = X
    return P


def make_smooth(P, smooth, k):
    """Перетворити точку зламу A_k на вузлову. Спільна дотична — бісектриса вхідного й вихідного напрямків
    (кожна дотична повертається на половину кута зламу). Якщо з такою дотичною дуги 2-го порядку не існує,
    залишаємо вихідну дотичну й повертаємо лише вхідну (як r1 = r0 у прикладі), потім навпаки.
    Повертає нові точки або None."""
    n2, a = len(P), 2 * k
    i, o = (a - 1) % n2, (a + 1) % n2
    ui, uo = unit(P[a] - P[i]), unit(P[o] - P[a])
    if ui is None or uo is None:
        return None
    for e in (unit(ui + uo), uo, ui):
        if e is None:  # дотичні протилежні (вістря) — бісектриси немає
            continue
        Q = P.copy()
        for c, sign in ((o, 1), (i, -1)):
            X = place(Q, smooth, a, c, sign * e, np.linalg.norm(Q[c] - Q[a]))
            if X is None:
                break
            Q[c] = X
        else:
            return Q
    return None


def repair(P, smooth):
    """Відновити гладкість у вузлових точках кадру анімації: лінійна інтерполяція точок її не зберігає
    (C — спільна для двох вузлів). Вузли виправляємо по черзі тим самим make_smooth; уже виправлені
    вважаються вузловими (їхні дотичні далі не змінюються), решта — вільними. Де дуги немає — вузол лишається."""
    fixed = np.zeros(len(smooth), bool)
    for k in np.flatnonzero(smooth):
        Q = make_smooth(P, fixed, k)
        if Q is not None:
            P, fixed[k] = Q, True
    return P


if __name__ == "__main__":
    import figure as F
    cs = F.initial()
    bell = cs[0]
    assert bell.smooth[5] and not bell.smooth[4]  # A5 — на гладкому боці дзвоника, A4 — злам на обідку

    def ok(c, P):  # усі вузлові точки гладкі
        return all(angle(P, k) > 179.99 for k in np.flatnonzero(c.smooth))

    # Вимога 1: тягнемо C5 (вузли A5, A6 гладкі) — протилежні C4 і C6 повертаються слідом
    P = drag(bell.P, bell.smooth, 11, bell.P[11] + [3, -2])
    assert P is not None and ok(bell, P) and not np.allclose(P[9], bell.P[9])
    # Вимога 2: A4 — точка зламу; тягнемо C4 → C3 по той бік A4 не рухається (а C5 за гладким A5 — рухається)
    P = drag(bell.P, bell.smooth, 9, bell.P[9] + [-2, 3])
    assert np.allclose(P[7], bell.P[7]) and not np.allclose(P[11], bell.P[11]) and ok(bell, P)
    # Якщо дальній вузол — точка зламу, протилежна C повертається, зберігаючи відстань до вузла
    br = bell.copy()
    br.smooth[:] = False
    br.smooth[5] = True  # гладкий лише A5 (індекс 10)
    P = drag(br.P, br.smooth, 11, br.P[11] + [3, -2])
    assert np.isclose(np.linalg.norm(P[9] - P[10]), np.linalg.norm(br.P[9] - br.P[10])) and angle(P, 5) > 179.99
    # Тягнемо вузол: сусідні C за точками зламу зсуваються на той самий вектор
    br.smooth[:] = False
    P = drag(br.P, br.smooth, 10, br.P[10] + [4, 1])
    assert np.allclose(P[9:12] - br.P[9:12], [4, 1]) and np.allclose(P[:9], br.P[:9])
    # make_smooth: кожен злам стає вузловою точкою, решта вузлових точок не ламається
    for c in cs:
        for k in np.flatnonzero(~c.smooth):
            P = make_smooth(c.P, c.smooth, k)
            if P is not None:
                s = c.smooth.copy()
                s[k] = True
                assert all(angle(P, m) > 179.99 for m in np.flatnonzero(s))
    # Вістря обідка A4: бісектриса вертикальна й паралельна дотичній у гладкому A5 (дуги немає),
    # тож вихідна дотична A4→C4 лишається, а C3 повертається навколо A4 (за ним A3 — точка зламу)
    P = make_smooth(bell.P, bell.smooth, 4)
    assert P is not None and np.allclose(P[9], bell.P[9]) and angle(P, 4) > 179.99
    assert np.isclose(np.linalg.norm(P[7] - P[8]), np.linalg.norm(bell.P[7] - bell.P[8]))
    # Вушко A7: обидва сусідні вузли гладкі, дотичні не перетинаються за жодного варіанта — відмова
    assert make_smooth(bell.P, bell.smooth, 7) is None
    # Випадкові перетягування: кожен прийнятий крок лишає всі вузлові точки гладкими
    rng = np.random.default_rng(4)
    accepted = 0
    for c in cs:
        c = c.copy()
        for _ in range(300):
            j = int(rng.integers(len(c.P)))
            P = drag(c.P, c.smooth, j, c.P[j] + rng.normal(size=2))
            if P is not None:
                c.P, accepted = P, accepted + 1
                assert ok(c, P)
    assert accepted > 1000
    # Коло для анімації (усі вузли гладкі за побудовою)
    t = F.target(cs)[1]
    assert all(angle(t.P, k) > 179.99 for k in range(len(t.f)))
    # Анімація: у кожному кадрі вузлові точки лишаються гладкими (без repair відхилення сягає 39°)
    ts = F.target(cs)
    for t in np.linspace(0, 1, 41):
        assert all(ok(c, c.P) for c in F.blend(cs, ts, t))
    print('вузлових:', sum(int(c.smooth.sum()) for c in cs), 'зламів:', sum(int((~c.smooth).sum()) for c in cs),
          'прийнято кроків:', accepted, 'ok')
