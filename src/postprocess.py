"""Постобработка маски: морфология, фильтрация контуров по форме,
временное сглаживание между кадрами и аппроксимация линий (Хаф)."""
import math

import cv2
import numpy as np


def _ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def morphology_clean(mask, open_k, close_k):
    """Opening (эрозия → дилатация) убирает точечный шум,
    closing (дилатация → эрозия) заклеивает разрывы внутри линий
    (трещины, блики, потёртая краска)."""
    if open_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(open_k))
    if close_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(close_k))
    return mask


def _long_side_angle(contour):
    """Угол длинной стороны минимального описанного прямоугольника
    относительно горизонтали, в градусах (0..90). Считаем по вершинам
    прямоугольника, а не по углу из minAreaRect, потому что его
    соглашение отличается между версиями OpenCV."""
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    e1, e2 = box[1] - box[0], box[2] - box[1]
    dx, dy = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    return math.degrees(math.atan2(abs(dy), abs(dx)))


def filter_contours(mask, min_area, min_aspect, min_angle_deg):
    """Оставляет только контуры, похожие на разметку:
    - площадь не меньше min_area (убирает шум);
    - вытянутые: длина / ширина >= min_aspect (убирает блики, пятна);
    - не горизонтальные: угол >= min_angle_deg (убирает тени, бамперы).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        w, h = cv2.minAreaRect(c)[1]
        long_side, short_side = max(w, h), max(min(w, h), 1.0)
        if long_side / short_side < min_aspect:
            continue
        if _long_side_angle(c) < min_angle_deg:
            continue
        kept.append(c)

    out = np.zeros_like(mask)
    cv2.drawContours(out, kept, -1, 255, thickness=cv2.FILLED)
    return out


def clean_mask(mask, pp_cfg):
    """Морфология + фильтрация контуров."""
    mask = morphology_clean(mask, pp_cfg["open_kernel"], pp_cfg["close_kernel"])
    return filter_contours(mask, pp_cfg["min_area"], pp_cfg["min_aspect_ratio"],
                           pp_cfg["min_angle_deg"])


class TemporalSmoother:
    """Экспоненциальное сглаживание масок между кадрами:
        S_t = alpha * M_t + (1 - alpha) * S_{t-1},  итог = S_t >= threshold.

    При threshold > alpha пиксель, появившийся лишь на одном кадре,
    в итог не попадает (подавление мерцания и случайных бликов),
    а пиксель, пропавший на один кадр, сохраняется (заполнение
    кратковременных пропусков). Использует то, что соседние кадры
    видео почти одинаковы — этого нет у обработки одиночных изображений.
    """

    def __init__(self, alpha, threshold):
        self.alpha = alpha
        self.threshold = threshold
        self.state = None

    def reset(self):
        self.state = None

    def update(self, mask):
        m = mask.astype(np.float32) / 255.0
        if self.state is None or self.state.shape != m.shape:
            self.state = m
        else:
            self.state = self.alpha * m + (1.0 - self.alpha) * self.state
        return (self.state >= self.threshold).astype(np.uint8) * 255


def detect_lines(mask, hough_cfg, min_angle_deg):
    """Вероятностное преобразование Хафа: аппроксимирует сегменты маски
    отрезками прямых. Используется для наглядной визуализации полос."""
    lines = cv2.HoughLinesP(
        mask,
        rho=hough_cfg["rho"],
        theta=np.deg2rad(hough_cfg["theta_deg"]),
        threshold=hough_cfg["threshold"],
        minLineLength=hough_cfg["min_line_length"],
        maxLineGap=hough_cfg["max_line_gap"],
    )
    if lines is None:
        return []
    result = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1)))
        if angle >= min_angle_deg:
            result.append((int(x1), int(y1), int(x2), int(y2)))
    return result
