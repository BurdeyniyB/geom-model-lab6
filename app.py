import numpy as np
from nicegui import ui
import transforms3d as T
import surface as S

cone = S.HyperbolicCone()
POLYS = S.normalize(S.contour_source())  # контур №27 з лаб. 3, центр — (0, 0), більша сторона — 1
view = {'half': 170}  # видно ±half по горизонталі; конус стоїть над початком координат, тож вид піднято на 0.3·half
st = {'run': False, 'dir': 1}  # анімація: чи йде і куди зараз змінюється параметр (+1 / −1)
fields = []  # (поле, значення за замовчуванням) — для кнопки «Скинути все»
resetting = False
NS = 'vector-effect="non-scaling-stroke"'
AXES = (('X', '#e53935'), ('Y', '#2e9e3e'), ('Z', '#1e6fd9'))
PINK = '#d81b8c'
# параметр поверхні для анімації: підпис і діапазон за замовчуванням
ANIM = {'a': ('Параметр a', 25, 90), 'b': ('Параметр b', 20, 90), 'h': ('Висота h', 90, 230),
        'V': ('Межа v (V)', 0.5, 1.8), 'u1': ('u до', 0.5, 1.3)}
ISO = {-135: '+X +Y', 135: '−X +Y', 45: '−X −Y', -45: '+X −Y'}  # φ → октант, з якого дивимось (θ > 0 — згори)


def path(pts, close=False):
    return 'M' + ' L'.join(f'{x:.3f} {y:.3f}' for x, y in pts) + (' Z' if close else '')


def runs(pts, mask):
    """Розбити ламану на шматки, де mask однаковий: (точки, mask) — щоб малювати вихід за сітку інакше."""
    out, start = [], 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or mask[i] != mask[start]:
            out.append((pts[max(start - 1, 0):i], bool(mask[start])))
            start = i
    return out


def val(f):
    return float(f.value or 0)


def proj():
    """Матриця проекції з лаб. 5 (варіант 4): ізометрія на площину y = p."""
    return T.iso_y(val(phi), val(theta), val(p))


def model():
    """Положення поверхні: обертання навколо власних осей через точку C, потім зсув. Та сама матриця — для контуру."""
    return T.rotate_about(cone.pivot(), val(ax), val(ay), val(az)) @ T.shift(val(dx), val(dy), val(dz))


def contour():
    """Контур на UV-сітці: матриця розміщення (зсув, поворот навколо pivot, масштаб) → (u, v) кожної точки."""
    M, C = S.placement(cone, val(cdu), val(cdv), val(cang), val(ck))
    return S.contour_uv(cone, POLYS, M), C


def render(*_):
    if resetting:
        return
    h, P = view['half'], proj()
    on = lambda pts: T.apply(np.asarray(pts, float).reshape(-1, 3), P)[:, [0, 2]]  # 3D → площина (x', z')
    out, txt = [], []
    if show_grid.value:  # сітка на «підлозі» z = 0
        g = int(h * .75 // 20 * 20)
        segs = [s for u in range(-g, g + 1, 20) for s in ([[u, -g, 0], [u, g, 0]], [[-g, u, 0], [g, u, 0]])]
        out.append(f'<path d="{" ".join(path(on(s)) for s in segs)}" stroke="#e4e4e4" stroke-width="1" {NS}/>')
    L = h * .85
    for i, (name, col) in enumerate(AXES):  # осі проекціюються тією ж матрицею, що й поверхня
        e = np.eye(3)[i] * L
        a, b = on([[0, 0, 0], e]), on([[0, 0, 0], -e])
        out.append(f'<path d="{path(a)}" stroke="{col}" stroke-width="2" {NS}/>'
                   f'<path d="{path(b)}" stroke="{col}" stroke-width="1" stroke-dasharray="6 4" opacity=".45" {NS}/>')
        if np.linalg.norm(a[1]) > h * .05:
            x, y = a[1] * 1.05
            txt.append(f'<text x="{x:.1f}" y="{-y:.1f}" fill="{col}">{name}</text>')
    M = model()
    world = lambda pts: T.apply(np.asarray(pts, float).reshape(-1, 3), M)  # локальні координати → світові
    lines = cone.lines()
    main = len(lines) // len(cone.signs())  # перші — лінії основної гілки (x > 0), далі — другої
    for k0, k1, col in ((main, len(lines), '#9a9a9a'), (0, main, '#222')):
        d = ' '.join(path(on(world(l))) for l in lines[k0:k1])
        if d:
            out.append(f'<path d="{d}" stroke="{col}" stroke-width="1" stroke-linejoin="round" {NS}/>')
    ax_pts = on(world(cone.axis()))  # власна вісь поверхні
    out.append(f'<path d="{path(ax_pts)}" stroke="#ff8f00" stroke-width="1.5" stroke-dasharray="5 4" {NS}/>')
    uv, C = contour()
    if show_contour.value:
        solid, faded = [], []
        for u, v in uv:
            S2 = on(world(cone.point(u, v)))
            for seg, ins in runs(S2, cone.inside(u, v)):
                (solid if ins else faded).append(path(seg))
        out.append(f'<path d="{" ".join(faded)}" stroke="{PINK}" stroke-width="1.2" stroke-dasharray="3 3" '
                   f'opacity=".45" {NS}/>')
        out.append(f'<path d="{" ".join(solid)}" stroke="{PINK}" stroke-width="2.2" stroke-linejoin="round" {NS}/>')
        cu, cv = cone.uv(C)
        px, py = on(world(cone.point(cu, cv)))[0]
        out.append(f'<circle cx="{px:.3f}" cy="{py:.3f}" r="{h / 110}" fill="#7b1fa2"/>')
    Cw = world([cone.pivot()])[0]  # власна точка поверхні після перетворень
    d = h * .1
    for i, (_, col) in enumerate(AXES):  # власні осі поверхні через C — навколо них вона обертається
        out.append(f'<path d="{path(on([Cw - np.eye(3)[i] * d, Cw + np.eye(3)[i] * d]))}" stroke="{col}" '
                   f'stroke-width="1.5" {NS}/>')
    cx, cy = on([Cw])[0]
    out.append(f'<circle cx="{cx:.3f}" cy="{cy:.3f}" r="{h / 80}" fill="#f00"/>')
    canvas.set_content(f'<svg viewBox="{-h} {-1.3 * h} {2 * h} {2 * h}" style="width:100%;height:100vh;background:#fff">'
                       f'<g transform="scale(1,-1)" fill="none">{"".join(out)}</g>'
                       f'<g font-size="{h / 18}" font-family="Arial" font-weight="bold">{"".join(txt)}</g></svg>')
    uvbox.set_visibility(show_uv.value)
    if show_uv.value:
        uvsvg.set_content(uv_svg(uv, C))
    k = T.distortion(P)
    caption.text = (f'r(u, v) = (a·u·ch v, b·u·sh v, h·u),  a = {cone.a:g}, b = {cone.b:g}, h = {cone.h:g}  ·  '
                    f'{T.kind(*k)} на y = {val(p):g}')
    kind_lbl.text = f'kx = {k[0]:.3f}, ky = {k[1]:.3f}, kz = {k[2]:.3f} → {T.kind(*k)}'
    pivot_lbl.text = 'C = ({:.0f}, {:.0f}, {:.0f}) — червона точка'.format(*Cw)
    cu, cv = cone.uv(C)
    cpivot_lbl.text = f'pivot контуру: u = {cu:.2f}, v = {cv:.2f} — фіолетова точка'


def uv_svg(uv, C):
    """UV-сітка поверхні як прямокутник: v — по горизонталі, u — по вертикалі; контур і його pivot."""
    W, H = 300.0, 190.0
    sx = lambda v: (v + cone.V) / (2 * cone.V) * W
    sy = lambda u: (u - cone.u0) / (cone.u1 - cone.u0) * H
    grid = [path([(sx(v), 0), (sx(v), H)]) for v in np.linspace(-cone.V, cone.V, int(cone.nv) + 1)]
    grid += [path([(0, sy(u)), (W, sy(u))]) for u in np.linspace(cone.u0, cone.u1, int(cone.nu) + 1)]
    solid, faded = [], []
    for u, v in uv:
        pts = np.c_[sx(v), sy(u)]
        for seg, ins in runs(pts, cone.inside(u, v)):
            (solid if ins else faded).append(path(seg))
    cu, cv = cone.uv(C)
    m = 26
    return (f'<svg viewBox="{-m} {-m / 2} {W + m * 1.5} {H + m * 1.6}" style="width:300px;height:210px">'
            f'<g transform="translate(0,{H}) scale(1,-1)" fill="none">'
            f'<rect width="{W}" height="{H}" fill="#fafafa" stroke="#222" stroke-width="1" {NS}/>'
            f'<path d="{" ".join(grid)}" stroke="#ccc" stroke-width="1" {NS}/>'
            f'<path d="{" ".join(faded)}" stroke="{PINK}" stroke-width="1" stroke-dasharray="3 3" opacity=".5" {NS}/>'
            f'<path d="{" ".join(solid)}" stroke="{PINK}" stroke-width="1.6" {NS}/>'
            f'<circle cx="{sx(cv):.2f}" cy="{sy(cu):.2f}" r="3.5" fill="#7b1fa2"/></g>'
            f'<g font-size="12" font-family="Arial" fill="#555">'
            f'<text x="{W / 2 - 4}" y="{H + 16}">v</text><text x="-16" y="{H / 2}">u</text>'
            f'<text x="-4" y="{H + 16}">{-cone.V:g}</text><text x="{W - 10}" y="{H + 16}">{cone.V:g}</text>'
            f'<text x="-22" y="{H + 4}">{cone.u0:g}</text><text x="-22" y="8">{cone.u1:g}</text></g></svg>')


def on_surface(*_):
    """Нові параметри поверхні: будуємо її заново, якщо параметри допустимі. Контур перераховується в render."""
    global cone
    if resetting:
        return
    new = S.HyperbolicCone(**{k: val(f) for k, f in size.items()}, both=both.value)
    err = new.problem()
    if err:
        ui.notify(err, type='warning')
        if st['run']:
            toggle_anim()
        return
    cone = new
    render()


def set_view(f, t):
    global resetting
    resetting = True
    phi.value, theta.value = f, t
    resetting = False
    render()


def on_anim_key(e):
    if resetting:
        return
    _, lo, hi = ANIM[e.value]
    amin.value, amax.value = lo, hi


def toggle_anim():
    st['run'] = not st['run']
    anim_btn.text = 'Стоп анімації' if st['run'] else 'Старт анімації'


def tick():
    """Кадр анімації: параметр рівняння ходить між мінімумом і максимумом з кроком 2 % діапазону;
    за бажанням поверхня обертається навколо власної осі, а контур — навколо свого pivot на UV-сітці."""
    global resetting
    if not st['run']:
        return
    f, lo, hi = size[anim_key.value], val(amin), val(amax)
    if lo >= hi:
        return
    x = val(f) + (hi - lo) * .02 * st['dir']
    if x >= hi:
        x, st['dir'] = hi, -1
    elif x <= lo:
        x, st['dir'] = lo, 1
    resetting = True  # поля оновлюємо разом, а перемальовуємо один раз
    f.value = round(x, 4)
    az.value = round((val(az) + val(spin)) % 360, 4)
    cang.value = round((val(cang) + val(cspin)) % 360, 4)
    resetting = False
    on_surface()


def reset():
    global cone, resetting
    if st['run']:
        toggle_anim()
    st['dir'] = 1
    resetting = True
    for f, v in fields:
        f.value = v
    resetting = False
    cone = S.HyperbolicCone()
    render()


def num(label, value, **kw):
    f = ui.number(label, value=value, **kw).props('dense outlined hide-bottom-space').classes('w-full')
    fields.append((f, value))
    return f


def check(label, value, on=None):
    c = ui.checkbox(label, value=value, on_change=on or render)
    fields.append((c, value))
    return c


def group(title):
    c = ui.card().props('flat bordered').classes('w-full gap-2')
    with c:
        ui.label(title).classes('font-bold')
    return c


def fgrid(cols, *specs, on=None, **kw):
    with ui.grid(columns=cols).classes('w-full gap-2'):
        fs = [num(*s, **kw) for s in specs]
    for f in fs:
        if on:
            f.on_value_change(on)
    return fs


ui.query('.nicegui-content').classes('p-0 gap-0')
with ui.row().classes('w-full no-wrap gap-0'):
    with ui.element('div').classes('relative flex-grow min-w-0'):
        canvas = ui.html('', sanitize=False).classes('w-full')
        caption = ui.label('').classes('absolute left-4 top-3 text-sm text-grey-8')
        with ui.column().classes('absolute left-3 bottom-3 bg-white border rounded p-2 gap-0') as uvbox:
            ui.label('UV-сітка поверхні й контур на ній').classes('text-xs text-grey-8')
            uvsvg = ui.html('', sanitize=False)
    with ui.column().classes('w-[360px] shrink-0 h-screen overflow-auto p-3 gap-2 bg-grey-2'):
        ui.label('Варіант 4 · Гіперболічний конус').classes('font-bold')
        with group('Параметри поверхні r(u, v)'):
            ui.label('x = a·u·ch v,  y = b·u·sh v,  z = h·u').classes('font-mono text-xs')
            specs = [('a', 'Параметр a', 50, dict(min=1, step=5)),
                     ('b', 'Параметр b', 50, dict(min=1, step=5)),
                     ('h', 'Висота h', 160, dict(step=10)),
                     ('u0', 'u від', 0, dict(step=.1)),
                     ('u1', 'u до', 1, dict(step=.1)),
                     ('V', 'v від −V до V', 1.2, dict(min=.1, max=4, step=.1)),
                     ('nu', 'Кроків сітки за u', 12, dict(min=1, max=80, step=1, precision=0)),
                     ('nv', 'Кроків сітки за v', 24, dict(min=2, max=120, step=1, precision=0))]
            size = {}
            with ui.grid(columns=2).classes('w-full gap-x-2 items-center'):
                for key, lbl, v, kw in specs:
                    ui.label(lbl)
                    size[key] = num('', v, **kw)
                    size[key].on_value_change(on_surface)
            both = check('Друга гілка (x < 0)', True, on=on_surface)
        with group('Контур на поверхні (лаб. 3): перетворення на UV-сітці'):
            cdu, cdv = fgrid(2, ('Зсув по u (Δu)', 0.1), ('Зсув по v (Δv)', 0), on=render, step=.05, format='%g')
            cang, ck = fgrid(2, ('Поворот навколо pivot, °', 0), ('Масштаб', .6), on=render, step=5, format='%g')
            ck.props('step=0.05')
            cpivot_lbl = ui.label('').classes('text-xs')
            show_contour = check('Показувати контур', True)
        with group('Евклідові перетворення поверхні'):
            ui.label('Зсув').classes('font-bold')
            dx, dy, dz = fgrid(3, ('dx', 0), ('dy', 0), ('dz', 0), on=render, step=10)
            ui.label('Обертання навколо власних осей через C, °').classes('font-bold')
            ax, ay, az = fgrid(3, ('навколо X', 0), ('навколо Y', 0), ('власна вісь Z', 45), on=render, step=15)
            pivot_lbl = ui.label('').classes('text-xs')
        with group('Проекціювання (лаб. 5): ізометрія на y = p'):
            phi, theta, p = fgrid(3, ('φ° (вісь Z)', T.ISO_PHI), ('θ° (вісь X)', T.ISO_THETA), ('p', 100),
                                  on=render, step=5, format='%g')
            with ui.grid(columns=4).classes('w-full gap-1'):
                for f0, name in ISO.items():
                    ui.button(name, on_click=lambda f0=f0: set_view(f0, T.ISO_THETA)).props('dense no-caps size=sm')
            kind_lbl = ui.label('').classes('text-sm')
        with group('Анімація поверхні'):
            anim_key = ui.select({k: v[0] for k, v in ANIM.items()}, value='a', label='Параметр рівняння',
                                 on_change=on_anim_key).props('dense outlined').classes('w-full')
            fields.append((anim_key, 'a'))
            amin, amax = fgrid(2, ('Мінімум', ANIM['a'][1]), ('Максимум', ANIM['a'][2]), format='%g')
            spin, cspin = fgrid(2, ('Оберт навколо осі за кадр, °', 0), ('Поворот контуру за кадр, °', 0))
            anim_btn = ui.button('Старт анімації', on_click=toggle_anim).classes('w-full')
        ui.button('Скинути все', on_click=reset).classes('w-full')
        with group('Відображення'):
            show_grid = check('Сітка на площині XY (z = 0)', True)
            show_uv = check('UV-сітка з контуром', True)
            half = num('Вид ±', 170, min=20, step=10)
            half.on_value_change(lambda e: (view.update(half=e.value or 170), render()))

ui.timer(0.03, tick)
render()
ui.run(host='127.0.0.1', port=8086, show=False, reload=False, title='Lab6')
