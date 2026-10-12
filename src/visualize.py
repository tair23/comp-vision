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


def make_grid(items, cols=3, cell_width=480):
    """items — список (подпись, изображение). Склеивает в сетку cols столбцов."""
    cells = [put_label(_fit(img, cell_width), title, scale=0.6) for title, img in items]
    h, w = cells[0].shape[:2]
    while len(cells) % cols:
        cells.append(np.zeros((h, w, 3), dtype=np.uint8))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


def before_after(before, after):
    """Сравнение «до/после» бок о бок."""
    return np.hstack([put_label(before, "Before"), put_label(after, "After")])


# ---------------------------- графики ---------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_grouped_bars(labels, series, title, ylabel, out_path, ylim=(0, 1)):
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
