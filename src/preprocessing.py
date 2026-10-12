"""Предобработка кадра: масштабирование, подавление шума, выравнивание освещения, ROI."""
import cv2
import numpy as np


def resize_frame(frame, width):
    """Уменьшает кадр до заданной ширины с сохранением пропорций.
    Близкий масштаб нужен, чтобы размеры ядер из конфига значили
    примерно одно и то же для разных видео. Маленькие кадры не
    увеличиваем: апскейл не добавляет деталей, только размывает."""
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    height = int(round(h * width / w))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def denoise(frame, ksize):
    """Гауссово размытие: подавляет шум матрицы и артефакты сжатия видео,
    иначе они дают ложные края на этапе градиентов."""
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def equalize_lighting(frame, clip_limit, tile_grid):
    """CLAHE по каналу яркости L пространства LAB.
    Контраст выравнивается локально (по тайлам), а не по всему кадру,
    поэтому разметка проявляется и в тени, и ночью. Цвет (каналы a, b)
    не трогаем, чтобы не испортить детекцию жёлтого."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def roi_points_px(shape, points):
    """Переводит точки ROI из долей (0..1) в пиксели."""
    h, w = shape[:2]
    return np.array([[int(x * w), int(y * h)] for x, y in points], dtype=np.int32)


def build_roi_mask(shape, points):
    """Трапециевидная маска области интереса: отсекает небо, обочины,
    встречные полосы и капот, где разметки нет или она нам не нужна."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [roi_points_px(shape, points)], 255)
    return mask


def preprocess(frame, cfg):
    """Возвращает (кадр после resize, кадр после размытия и CLAHE)."""
    p = cfg["preprocessing"]
    resized = resize_frame(frame, cfg["resize_width"])
    blurred = denoise(resized, p["blur_ksize"])
    equalized = equalize_lighting(blurred, p["clahe_clip_limit"], p["clahe_tile_grid"])
    return resized, equalized
