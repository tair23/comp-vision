"""Сегментация кандидатов в разметку тремя независимыми признаками:
1) яркость относительно окружения (морфологический top-hat) — белая разметка;
2) цвет в пространстве HLS — жёлтая разметка;
3) градиент (модуль Собеля) — наличие чёткого края.
Итоговая маска = области (белое ИЛИ жёлтое) внутри ROI, подтверждённые краями.
"""
import cv2
import numpy as np


def white_mask(lightness, roi_mask, kernel_size, min_thresh):
    """Белая разметка — узкая полоса, которая ярче асфальта вокруг.

    Top-hat = L - opening(L): opening квадратным ядром толще линии
    «стирает» узкие светлые структуры любой ориентации, и разность
    оставляет только их. Большие светлые области (небо, засветка,
    белая машина, сугроб) толще ядра, поэтому подавляются. Это работает
    и днём, и ночью, потому что сравнивается локальная разница яркости,
    а не абсолютное значение.

    Порог выбирается методом Оцу по пикселям ROI (адаптивно под кадр),
    но не ниже min_thresh, чтобы на тёмных кадрах не вылезал шум.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(lightness, cv2.MORPH_TOPHAT, kernel)

    roi_pixels = tophat[roi_mask > 0]
    if roi_pixels.size == 0:
        return np.zeros_like(lightness)
    otsu, _ = cv2.threshold(roi_pixels.reshape(-1, 1), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(otsu, min_thresh)
    return (tophat > thresh).astype(np.uint8) * 255


def yellow_mask(hls, h_range, s_min, l_min):
    """Жёлтая разметка по цвету. В HLS оттенок (H) отделён от яркости (L),
    поэтому жёлтый остаётся «жёлтым» и в тени, и на солнце —
    в RGB при смене освещения меняются все три канала сразу."""
    lower = np.array([h_range[0], l_min, s_min], dtype=np.uint8)
    upper = np.array([h_range[1], 255, 255], dtype=np.uint8)
    return cv2.inRange(hls, lower, upper)


def gradient_mask(gray, ksize, thresh):
    """Края по модулю градиента Собеля: sqrt(Gx^2 + Gy^2).

    Используются обе производные, потому что линия разметки в кадре
    может идти под любым углом: на повороте или при съёмке сбоку
    пунктир почти горизонтален, и одна производная по x его не видит.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    return (cv2.magnitude(gx, gy) >= thresh).astype(np.uint8) * 255


def confirm_by_edges(color, edges, tolerance, min_edge_fraction):
    """Оставляет только те связные области цветовой маски, у которых
    есть чёткие края (идея как у гистерезиса в Canny: слабый признак
    принимается целиком, если его подтверждает сильный).

    Градиент есть только на границах линии, поэтому сравнивать пиксель
    в пиксель нельзя — внутренность линии потерялась бы. Вместо этого
    для каждой области считаем долю пикселей, лежащих рядом с краем
    (в пределах tolerance px). Мягкие пятна без резкой границы
    (блики, отражения, засветка) эту проверку не проходят.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(color, connectivity=8)
    if n <= 1:
        return np.zeros_like(color)
    if tolerance > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tolerance, tolerance))
        edges = cv2.dilate(edges, kernel)
    edge_counts = np.bincount(labels[edges > 0], minlength=n)
    areas = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    keep = edge_counts / areas >= min_edge_fraction
    keep[0] = False  # метка 0 — фон
    return keep[labels].astype(np.uint8) * 255


def segment(equalized, roi_mask, cfg):
    """Строит все маски-кандидаты. Признаки считаются по всему кадру,
    а ROI применяется в конце: если обрезать кадр заранее, граница
    трапеции сама даст ложный сильный градиент."""
    s = cfg["segmentation"]
    hls = cv2.cvtColor(equalized, cv2.COLOR_BGR2HLS)
    lightness = hls[:, :, 1]

    white = white_mask(lightness, roi_mask, s["tophat_kernel_size"], s["tophat_min_thresh"])
    yellow = yellow_mask(hls, s["yellow_h_range"], s["yellow_s_min"], s["yellow_l_min"])
    edges = gradient_mask(lightness, s["sobel_ksize"], s["sobel_thresh"])

    white = cv2.bitwise_and(white, roi_mask)
    yellow = cv2.bitwise_and(yellow, roi_mask)
    edges = cv2.bitwise_and(edges, roi_mask)

    color = cv2.bitwise_or(white, yellow)
    combined = confirm_by_edges(color, edges, s["edge_tolerance"], s["min_edge_fraction"])

    return {
        "white": white,
        "yellow": yellow,
        "color": color,
        "gradient": edges,
        "combined": combined,
    }
