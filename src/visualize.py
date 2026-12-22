"""Визуализация: наложение маски, сетка промежуточных этапов, «до/после», графики.

Подписи на кадрах — на английском: cv2.putText не умеет кириллицу.
Графики matplotlib подписаны по-русски.
"""
import cv2
import numpy as np

MASK_COLOR = (0, 255, 0)      # зелёный (BGR)
LINE_COLOR = (0, 0, 255)      # красный
ROI_COLOR = (255, 200, 0)     # голубой


def to_bgr(img):
    """Одноканальную маску переводит в 3 канала, чтобы склеивать с кадрами."""
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def overlay_mask(frame, mask, color=MASK_COLOR, alpha=0.55):
    """Полупрозрачно закрашивает пиксели маски поверх кадра."""
    colored = np.zeros_like(frame)
    colored[:] = color
    blended = cv2.addWeighted(frame, 1 - alpha, colored, alpha, 0)
    out = frame.copy()
    out[mask > 0] = blended[mask > 0]
    return out


def draw_lines(frame, lines, color=LINE_COLOR, thickness=2):
    out = frame.copy()
    for x1, y1, x2, y2 in lines:
        cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    return out


def draw_roi(frame, roi_pts, color=ROI_COLOR):
    out = frame.copy()
    cv2.polylines(out, [roi_pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
    return out


def put_label(img, text, org=(10, 28), scale=0.8):
    """Текст с тёмной подложкой, чтобы читался на любом фоне."""
    out = to_bgr(img).copy()
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(out, (x - 5, y - th - 6), (x + tw + 5, y + base + 2), (0, 0, 0), -1)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _fit(img, width):
    h, w = img.shape[:2]
    return cv2.resize(to_bgr(img), (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def _fit_cell(img, width, height):
    """Вписывает картинку в ячейку width x height с сохранением пропорций (поля чёрные)."""
    img = to_bgr(img)
    h, w = img.shape[:2]
    s = min(width / w, height / h)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    cell = np.zeros((height, width, 3), dtype=np.uint8)
    y0, x0 = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    cell[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return cell


def make_grid(items, cols=3, cell_width=480):
    """items — список (подпись, изображение). Склеивает в сетку cols столбцов.
    Высота ячейки — по пропорциям первой картинки, остальные вписываются с полями."""
    first = items[0][1]
    cell_h = int(round(first.shape[0] * cell_width / first.shape[1]))
    cells = [put_label(_fit_cell(img, cell_width, cell_h), title, scale=0.6) for title, img in items]
    h, w = cells[0].shape[:2]
    while len(cells) % cols:
        cells.append(np.zeros((h, w, 3), dtype=np.uint8))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


def before_after(before, after):
    """Сравнение «до/после» бок о бок."""
    return np.hstack([put_label(before, "Before"), put_label(after, "After")])


# ------------------------- полоса движения (РК2) -------------------------

LANE_FILL = (0, 200, 0)        # заливка полосы
LANE_LINE = (0, 255, 255)      # найденная линия (жёлтая)
LANE_INFERRED = (0, 140, 255)  # достроенная по ширине полосы (оранжевая)


def _curve_pts(line, h, n=30):
    ys = np.linspace(0, h - 1, n)
    return np.stack([line.x(ys), ys], axis=1)


def draw_lane(frame, lane, bev):
    """Полоса в исходном кадре: заливка между линиями, линии, центр полосы и машины.
    Кривые строятся в виде сверху и переносятся в кадр обратным преобразованием Minv."""
    out = frame.copy()
    if lane is None or lane.left is None:
        return out
    h = bev.out_h
    left = bev.to_frame(_curve_pts(lane.left, h))
    right = bev.to_frame(_curve_pts(lane.right, h))
    poly = np.vstack([left, right[::-1]]).astype(np.int32)
    fill = out.copy()
    cv2.fillPoly(fill, [poly], LANE_FILL if lane.reliable else (150, 150, 150))   # серый — не уверены
    out = cv2.addWeighted(fill, 0.3, out, 0.7, 0)
    for line, pts in ((lane.left, left), (lane.right, right)):
        color = LANE_INFERRED if line.inferred else LANE_LINE
        cv2.polylines(out, [pts.astype(np.int32)], False, color, 3, cv2.LINE_AA)
    # центр полосы (белый) и центр машины (пурпурный) у нижнего края вида сверху
    y = h - 1
    lane_c = bev.to_frame([[(lane.left.x(y) + lane.right.x(y)) / 2, y]])[0]
    car_c = bev.to_frame([[bev.vehicle_x, y]])[0]
    cv2.circle(out, tuple(int(v) for v in lane_c), 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(out, tuple(int(v) for v in car_c), 6, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.line(out, tuple(int(v) for v in lane_c), tuple(int(v) for v in car_c), (255, 0, 255), 2)
    return out


def lane_text(lane):
    """Подписи для кадра (латиницей: cv2.putText не умеет кириллицу)."""
    if lane is None or lane.offset_m is None:
        return ["Lane: not found"]
    side = "right" if lane.offset_m > 0 else "left"
    lines = [f"Offset: {abs(lane.offset_m):.2f} m {side}", f"Lane lines: {lane.status}"]
    lines.append(f"Confidence: {lane.confidence:.2f}" + ("" if lane.reliable else " LOW CONFIDENCE"))
    if lane.radius_m is not None:
        lines.append("Curve R: straight" if lane.radius_m > 2000 else f"Curve R: {lane.radius_m:.0f} m")
    return lines


def bev_view(lane, bev):
    """Вид сверху: маска, окна/отрезки поиска, сырые (серые) и сглаженные линии."""
    view = cv2.cvtColor(lane.warped, cv2.COLOR_GRAY2BGR) // 2
    for x1, y1, x2, y2 in lane.debug.get("windows", []):
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 1)
    for x1, y1, x2, y2 in lane.debug.get("segments", []):
        cv2.line(view, (x1, y1), (x2, y2), (255, 0, 0), 2)
    h = bev.out_h
    for line in lane.raw:
        if line is not None:
            cv2.polylines(view, [_curve_pts(line, h).astype(np.int32)], False, (160, 160, 160), 2)
    for line in (lane.left, lane.right):
        if line is not None:
            color = LANE_INFERRED if line.inferred else LANE_LINE
            cv2.polylines(view, [_curve_pts(line, h).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    x = int(round(bev.vehicle_x))
    cv2.line(view, (x, h - 40), (x, h - 1), (255, 0, 255), 3)
    return view


def add_inset(frame, inset, width_frac=0.22, margin=8):
    """Маленькая картинка (вид сверху) в правом верхнем углу кадра."""
    out = frame.copy()
    fw = out.shape[1]
    w = max(60, int(fw * width_frac))
    h = int(inset.shape[0] * w / inset.shape[1])
    h = min(h, out.shape[0] - 2 * margin)
    small = cv2.resize(to_bgr(inset), (w, h), interpolation=cv2.INTER_AREA)
    x0 = fw - w - margin
    out[margin:margin + h, x0:x0 + w] = small
    cv2.rectangle(out, (x0, margin), (x0 + w, margin + h), (255, 255, 255), 1)
    return out


# ---------------------------- графики ---------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_grouped_bars(labels, series, title, ylabel, out_path, ylim=(0, 1.12)):
    """series — словарь {название метрики: [значения по labels]}."""
    plt = _plt()
    x = np.arange(len(labels))
    n = len(series)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(labels) * n / 2), 4.5))
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_series(series, title, xlabel, ylabel, out_path):
    """series — {название: (x, y)}. Линейный график, например IoU по кадрам."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, (x, y) in series.items():
        ax.plot(x, y, label=name, linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
