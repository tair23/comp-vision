"""РК2: поиск полосы движения в виде сверху, сглаживание между кадрами
и расчёт отклонения машины от центра полосы.

Два метода поиска линий (сравниваются в evaluate.py lanes):
  hough — вероятностное преобразование Хафа (cv2.HoughLinesP) на маске вида сверху.
          Отрезки почти вертикальны; их делим на левые и правые относительно
          центра машины и по каждой стороне строим прямую x = a*y + b
          (МНК по точкам отрезков с весом = длина). Прямая хорошо работает
          на прямых участках, но на повороте не может изогнуться.
  poly  — гистограмма нижней половины маски → начальные точки линий,
          скользящие окна вверх по кадру → полином 2-й степени x = A*y^2 + B*y + C.
          Полином повторяет изгиб дороги (пункт РК2 «работа на кривых участках»).
          Если на прошлом кадре линия была, пиксели ищутся в полосе вокруг неё
          (быстрее и устойчивее к шуму).

Три варианта сглаживания между кадрами (пункт РК2 № 3):
  none   — каждый кадр сам по себе;
  ma     — скользящее среднее последних N положений линии;
  kalman — фильтр Калмана (cv2.KalmanFilter) с моделью постоянной скорости:
           предсказывает положение линии и плавно корректирует его измерением.
У ma и kalman одинаковая защита от выбросов: измерение, которое слишком далеко
от текущей оценки, отбрасывается (кадр считается пропуском). При пропуске
линия удерживается до max_missing кадров.

Линия хранится как значения x на 4 фиксированных высотах вида сверху,
поэтому одно и то же сглаживание подходит и прямым (Хаф), и полиномам.

Отклонение от центра полосы:
  центр полосы = (x_лев + x_прав) / 2 у нижнего края вида сверху (ближе всего к машине);
  центр машины = куда в виде сверху попадает точка (vehicle_x, низ трапеции);
  метров на пиксель = ширина полосы в метрах / ширина полосы в пикселях.
Если видна только одна линия (частый случай: край дороги без разметки),
вторая достраивается на расстоянии «ширина полосы», которая запоминается
по кадрам, где были видны обе линии.
"""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from birdseye import BirdEye


@dataclass
class LaneLine:
    """Линия разметки в координатах вида сверху: x = polyval(coeffs, y)."""
    coeffs: np.ndarray
    n_points: int = 0
    y_range: tuple = (0, 0)
    inferred: bool = False          # достроена по ширине полосы, а не найдена

    def x(self, y):
        return np.polyval(self.coeffs, y)

    @property
    def degree(self):
        return len(self.coeffs) - 1


def _fit(ys, xs, degree, weights=None):
    """МНК-полином x(y). Если точек мало по высоте, степень понижается до 1."""
    if len(ys) < 2 or np.ptp(ys) < 5:
        return None
    if degree == 2 and len(ys) < 6:
        degree = 1
    return np.polyfit(ys, xs, degree, w=weights)


# ------------------------------ метод Хафа ------------------------------

def find_lines_hough(warped, vehicle_x, width_px, cfg):
    """Левая и правая прямые по отрезкам HoughLinesP. Возвращает (left, right, debug)."""
    h = warped.shape[0]
    segs = cv2.HoughLinesP(warped, rho=cfg["hough_rho"], theta=np.deg2rad(cfg["hough_theta_deg"]),
                           threshold=cfg["hough_threshold"], minLineLength=cfg["hough_min_length"],
                           maxLineGap=cfg["hough_max_gap"])
    debug = {"segments": [], "windows": []}
    if segs is None:
        return None, None, debug

    cand = []                                    # (x у нижнего края, длина, x1, y1, x2, y2)
    max_dev = np.deg2rad(cfg["max_angle_from_vertical"])
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        dy, dx = y2 - y1, x2 - x1
        if dy == 0 or abs(np.arctan2(abs(dx), abs(dy))) > max_dev:
            continue                             # в виде сверху разметка почти вертикальна
        x_bottom = x1 + (h - 1 - y1) * dx / dy
        cand.append((x_bottom, float(np.hypot(dx, dy)), x1, y1, x2, y2))
        debug["segments"].append((int(x1), int(y1), int(x2), int(y2)))

    def pick(side):
        lo, hi = ((vehicle_x - 1.3 * width_px, vehicle_x + 0.3 * width_px) if side == "left"
                  else (vehicle_x - 0.3 * width_px, vehicle_x + 1.3 * width_px))
        pts = sorted(c for c in cand if lo <= c[0] <= hi)
        if not pts:
            return None
        # кластеры отрезков по x у нижнего края; берём ближайший к машине достаточно длинный
        clusters, cur = [], [pts[0]]
        for c in pts[1:]:
            if c[0] - cur[-1][0] <= 0.25 * width_px:
                cur.append(c)
            else:
                clusters.append(cur)
                cur = [c]
        clusters.append(cur)
        clusters = [cl for cl in clusters if sum(c[1] for c in cl) >= cfg["hough_min_total_length"]]
        if not clusters:
            return None
        # тот же критерий, что у гистограммы: длина отрезков × близость к ожидаемой границе
        best = max(clusters, key=lambda cl: side_score(np.mean([c[0] for c in cl]),
                                                       sum(c[1] for c in cl), side, vehicle_x, width_px))
        ys, xs, ws = [], [], []
        for _, length, x1, y1, x2, y2 in best:
            n = max(2, int(length // 5))
            ys.extend(np.linspace(y1, y2, n))
            xs.extend(np.linspace(x1, x2, n))
            ws.extend([length] * n)
        coeffs = _fit(np.array(ys), np.array(xs), 1, np.sqrt(ws))
        if coeffs is None:
            return None
        return LaneLine(coeffs, len(ys), (int(min(ys)), int(max(ys))))

    return pick("left"), pick("right"), debug


# ------------------------ скользящие окна + полином ------------------------

def side_score(x, strength, side, vehicle_x, width_px):
    """Насколько кандидат похож на левую/правую границу полосы: сила (пиксели или длина
    отрезков) × гауссов вес близости к ожидаемому месту границы (центр машины ± полполосы).
    Так берётся не просто ближайший к машине мусор и не самая яркая линия соседней полосы."""
    expected = vehicle_x - width_px / 2 if side == "left" else vehicle_x + width_px / 2
    return strength * np.exp(-0.5 * ((x - expected) / (0.4 * width_px)) ** 2)


def _histogram_peaks(warped, vehicle_x, width_px, cfg):
    """Начальные x линий по гистограмме столбцов маски (вся высота, нижняя половина с весом 2:
    она ближе к машине, но пунктир часто попадает только в верхнюю)."""
    h = warped.shape[0]
    hist = (np.count_nonzero(warped[:h // 2, :], axis=0) +
            2 * np.count_nonzero(warped[h // 2:, :], axis=0)).astype(np.float32)
    k = max(3, int(width_px * 0.1) | 1)
    hist = np.convolve(hist, np.ones(k) / k, mode="same")
    peaks = [x for x in range(1, len(hist) - 1)
             if hist[x] >= cfg["min_peak"] and hist[x] >= hist[x - 1] and hist[x] > hist[x + 1]]
    left = [x for x in peaks if vehicle_x - 1.3 * width_px <= x < vehicle_x + 0.3 * width_px]
    right = [x for x in peaks if vehicle_x - 0.3 * width_px < x <= vehicle_x + 1.3 * width_px]

    def best(cands, side):
        return max(cands, key=lambda x: side_score(x, hist[x], side, vehicle_x, width_px), default=None)

    lx = best(left, "left")
    # один и тот же пик не может быть обеими линиями
    rx = best([x for x in right if lx is None or x - lx >= 0.5 * width_px], "right")
    return lx, rx


def _sliding_window(nz_y, nz_x, base_x, h, margin, cfg, windows):
    n_win = cfg["n_windows"]
    win_h = h // n_win
    x_cur = base_x
    idx = []
    for i in range(n_win):
        y_hi, y_lo = h - i * win_h, h - (i + 1) * win_h
        x_lo, x_hi = x_cur - margin, x_cur + margin
        windows.append((int(x_lo), int(y_lo), int(x_hi), int(y_hi)))
        good = np.flatnonzero((nz_y >= y_lo) & (nz_y < y_hi) & (nz_x >= x_lo) & (nz_x < x_hi))
        idx.append(good)
        if len(good) >= cfg["min_pix_recenter"]:
            x_cur = int(np.mean(nz_x[good]))
    return np.concatenate(idx) if idx else np.array([], int)


def _poly_from_pixels(ys, xs, width_px, cfg, h):
    if len(ys) < cfg["min_line_pixels"]:
        return None
    # если точки занимают меньше половины высоты, изгиб по ним не определить:
    # парабола, продолженная на весь вид сверху, загнётся «крючком» — берём прямую
    c2 = _fit(ys, xs, 2 if np.ptp(ys) >= 0.5 * h else 1)
    if c2 is None:
        return None
    # защита от «загиба» полинома по случайным точкам: если кривая сильно
    # расходится с прямой по тем же точкам, берём прямую
    c1 = _fit(ys, xs, 1)
    span = np.linspace(ys.min(), ys.max(), 10)
    if len(c2) == 3 and np.max(np.abs(np.polyval(c2, span) - np.polyval(c1, span))) > cfg["max_bend"] * width_px:
        c2 = c1
    return LaneLine(c2, len(ys), (int(ys.min()), int(ys.max())))


def find_lines_poly(warped, vehicle_x, width_px, cfg, prior=(None, None)):
    """Скользящие окна (или поиск вокруг прошлой линии) и полином 2-й степени."""
    h = warped.shape[0]
    nz_y, nz_x = np.nonzero(warped)
    margin = cfg["window_margin"] * width_px
    debug = {"segments": [], "windows": []}
    lx, rx = None, None
    result = []
    for side, prev in zip(("left", "right"), prior):
        idx = None
        if prev is not None and not prev.inferred:
            near = np.abs(nz_x - prev.x(nz_y)) < margin
            if np.count_nonzero(near) >= cfg["min_line_pixels"]:
                idx = np.flatnonzero(near)
        if idx is None:
            if lx is None and rx is None:
                lx, rx = _histogram_peaks(warped, vehicle_x, width_px, cfg)
            base = lx if side == "left" else rx
            if base is None:
                result.append(None)
                continue
            idx = _sliding_window(nz_y, nz_x, base, h, margin, cfg, debug["windows"])
        result.append(_poly_from_pixels(nz_y[idx].astype(np.float64), nz_x[idx].astype(np.float64),
                                        width_px, cfg, h))
    return result[0], result[1], debug


# ------------------------------- сглаживание -------------------------------

class LineSmoother:
    """Без сглаживания. Базовый класс: линия ↔ вектор x на фиксированных высотах."""

    def __init__(self, ys, degree, cfg, gate_px):
        self.ys = ys
        self.degree = degree
        self.max_missing = cfg["max_missing"]
        self.reacquire = cfg["reacquire"]
        self.gate_px = gate_px
        self.missing = 0
        self.rejected, self.last_rejected = 0, None

    def to_vec(self, line):
        return line.x(self.ys)

    def to_line(self, xs, src=None):
        coeffs = np.polyfit(self.ys, xs, self.degree)
        return LaneLine(coeffs, src.n_points if src else 0, src.y_range if src else (0, 0))

    def reset(self):
        self.missing = 0
        self.rejected, self.last_rejected = 0, None

    def check(self, vec, ref):
        """Защита от выбросов: 'accept' | 'reject' | 'reacquire'.
        Измерение дальше gate_px от текущей оценки отбрасывается. Но если такие «выбросы»
        повторяются reacquire кадров подряд в одном и том же месте, ошиблась сама оценка
        (зацепилась за край машины и т.п.) — сглаживание начинается заново с измерения."""
        if ref is None or abs(vec[0] - ref[0]) <= self.gate_px:
            self.rejected = 0
            return "accept"
        if self.last_rejected is not None and abs(vec[0] - self.last_rejected[0]) <= self.gate_px:
            self.rejected += 1
        else:
            self.rejected = 1
        self.last_rejected = vec
        if self.rejected >= self.reacquire:
            self.rejected = 0
            return "reacquire"
        return "reject"

    def update(self, line):
        return line


class MovingAverageSmoother(LineSmoother):
    """Скользящее среднее последних N положений линии."""

    def __init__(self, ys, degree, cfg, gate_px):
        super().__init__(ys, degree, cfg, gate_px)
        self.buf = deque(maxlen=cfg["ma_window"])

    def reset(self):
        super().reset()
        self.buf.clear()

    def update(self, line):
        vec = self.to_vec(line) if line is not None else None
        if vec is not None:
            verdict = self.check(vec, np.mean(self.buf, axis=0) if self.buf else None)
            if verdict == "reacquire":
                self.buf.clear()
            elif verdict == "reject":
                vec = None                               # выброс: далеко от текущей оценки
        if vec is None:
            self.missing += 1
            if self.missing > self.max_missing:
                self.buf.clear()
            return self.to_line(np.mean(self.buf, axis=0)) if self.buf else None
        self.missing = 0
        self.buf.append(vec)
        return self.to_line(np.mean(self.buf, axis=0), line)


class KalmanSmoother(LineSmoother):
    """Фильтр Калмана: состояние = x на 4 высотах + их скорости (модель постоянной скорости).
        предсказание:  x_t = x_{t-1} + v_{t-1},   v_t = v_{t-1}
        коррекция:     оценка сдвигается к измерению с весом K (коэффициент Калмана),
                       который зависит от отношения шума модели q и шума измерения r.
    Малое q / большое r — плавнее, но медленнее реагирует на поворот."""

    def __init__(self, ys, degree, cfg, gate_px):
        super().__init__(ys, degree, cfg, gate_px)
        n = len(ys)
        kf = cv2.KalmanFilter(2 * n, n)
        kf.transitionMatrix = np.block([[np.eye(n), np.eye(n)],
                                        [np.zeros((n, n)), np.eye(n)]]).astype(np.float32)
        kf.measurementMatrix = np.hstack([np.eye(n), np.zeros((n, n))]).astype(np.float32)
        q = np.diag([cfg["kalman_q"]] * n + [cfg["kalman_q"] * 0.1] * n)
        kf.processNoiseCov = q.astype(np.float32)
        kf.measurementNoiseCov = (np.eye(n) * cfg["kalman_r"]).astype(np.float32)
        self.kf = kf
        self.n = n
        self.initialized = False

    def reset(self):
        super().reset()
        self.initialized = False

    def _init(self, vec):
        self.kf.statePost = np.concatenate([vec, np.zeros(self.n)]).astype(np.float32).reshape(-1, 1)
        self.kf.errorCovPost = (np.eye(2 * self.n) * self.kf.measurementNoiseCov[0, 0]).astype(np.float32)
        self.initialized = True

    def update(self, line):
        vec = self.to_vec(line) if line is not None else None
        if not self.initialized:
            if vec is None:
                return None
            self._init(vec)
            self.missing = 0
            return self.to_line(vec, line)
        pred = self.kf.predict().ravel()[:self.n]
        if vec is not None:
            verdict = self.check(vec, pred)
            if verdict == "reacquire":
                self._init(vec)
                self.missing = 0
                return self.to_line(vec, line)
            if verdict == "reject":
                vec = None                               # выброс
        if vec is None:
            self.missing += 1
            if self.missing > self.max_missing:
                self.initialized = False
                return None
            # без коррекции оценка = предсказание; statePost обновляем вручную
            self.kf.statePost = self.kf.statePre.copy()
            self.kf.errorCovPost = self.kf.errorCovPre.copy()
            return self.to_line(pred)
        self.missing = 0
        est = self.kf.correct(vec.astype(np.float32).reshape(-1, 1)).ravel()[:self.n]
        return self.to_line(est, line)


SMOOTHERS = {"none": LineSmoother, "ma": MovingAverageSmoother, "kalman": KalmanSmoother}
METHODS = ("hough", "poly")


# --------------------------------- трекер ---------------------------------

@dataclass
class LaneResult:
    warped: np.ndarray
    raw: tuple                       # (left, right) до сглаживания
    left: LaneLine = None            # после сглаживания (+ достроенные)
    right: LaneLine = None
    offset_m: float = None           # >0 — машина правее центра полосы
    width_px: float = None
    radius_m: float = None
    status: str = "none"             # both | left | right | none
    confidence: float = 0.0          # 0..1, см. LaneTracker._confidence
    reliable: bool = True            # confidence >= conf_min
    debug: dict = field(default_factory=dict)


class LaneTracker:
    """Состояние полосы для одного видеопотока."""

    def __init__(self, cfg, frame_shape, method=None, smoothing=None):
        self.cfg = cfg["lanes"]
        self.bev = BirdEye(cfg["birdseye"], frame_shape)
        self.method = method or self.cfg["method"]
        self.smoothing = smoothing or self.cfg["smoothing"]
        h = self.bev.out_h
        self.ys = np.array([h - 1, 0.66 * h, 0.33 * h, 0.0])
        self.default_width = self.cfg["lane_width_frac"] * self.bev.out_w
        degree = 1 if self.method == "hough" else 2
        gate = self.cfg["gate"] * self.default_width
        cls = SMOOTHERS[self.smoothing]
        self.smoothers = (cls(self.ys, degree, self.cfg, gate), cls(self.ys, degree, self.cfg, gate))
        self.reset()

    def reset(self):
        self.width_px = self.default_width
        self.prev = (None, None)
        self.conf = 0.0
        for s in self.smoothers:
            s.reset()

    def _slope(self, line):
        """Наклон линии |dx/dy| у нижнего края вида сверху (0 — строго вертикально)."""
        return abs(np.polyval(np.polyder(line.coeffs), self.ys[0]))

    def _sanity(self, left, right):
        """Проверка найденных линий:
        - каждая линия в виде сверху почти вертикальна (|dx/dy| <= max_slope). Разметка лежит
          на асфальте и после warpPerspective идёт вдоль полосы, а края машин, бордюры
          и столбы — объёмные, в виде сверху они вытягиваются в наклонные полосы;
        - пара: правдоподобная ширина, линии не пересекаются и примерно параллельны.
        Если пара неправдоподобна — оставляем линию с большим числом точек."""
        max_slope = self.cfg["max_slope"]
        left = left if left is not None and self._slope(left) <= max_slope else None
        right = right if right is not None and self._slope(right) <= max_slope else None
        if left is None or right is None:
            return left, right
        w_bottom = right.x(self.ys[0]) - left.x(self.ys[0])
        w_top = right.x(self.ys[-1]) - left.x(self.ys[-1])
        lo, hi = self.cfg["min_width"] * self.width_px, self.cfg["max_width"] * self.width_px
        parallel = abs(np.polyval(np.polyder(left.coeffs), self.ys[0]) -
                       np.polyval(np.polyder(right.coeffs), self.ys[0])) <= self.cfg["max_slope_diff"]
        if lo <= w_bottom <= hi and w_top > 0.3 * self.width_px and parallel:
            return left, right
        return (left, None) if left.n_points >= right.n_points else (None, right)

    def _sanity_smoothed(self, left, right, raw):
        """Левая и правая линии сглаживаются независимо, поэтому после сглаживания
        пара тоже проверяется: если линии сошлись или разошлись неправдоподобно,
        оставляем ту, что измерена на этом кадре (или ту, что дольше без пропусков)."""
        if left is None or right is None:
            return left, right
        w = right.x(self.ys[0]) - left.x(self.ys[0])
        if 0.5 * self.width_px <= w <= 2.0 * self.width_px:
            return left, right
        if raw[0] is not None and raw[1] is None:
            keep_left = True
        elif raw[1] is not None and raw[0] is None:
            keep_left = False
        else:
            keep_left = self.smoothers[0].missing <= self.smoothers[1].missing
        if keep_left:
            self.smoothers[1].reset()
            return left, None
        self.smoothers[0].reset()
        return None, right

    def _confidence(self, warped, raw, left, right):
        """Уверенность в полосе (0..1), сглаженная по кадрам. На кадре это произведение:
        - опора: по каждой стороне — измерена ли линия на этом кадре (а не удержана
          сглаживанием и не достроена) и какую часть высоты занимают её точки;
        - чистота: какая доля пикселей маски лежит возле найденных линий. Если маска
          забита тенями, кустами или колеями, линии объясняют лишь малую её часть."""
        h = warped.shape[0]
        support = 0.0
        for line, sm, out in zip(raw, self.smoothers, (left, right)):
            if line is not None and out is not None and sm.missing == 0 and sm.rejected == 0:
                span = (line.y_range[1] - line.y_range[0]) / h
                support += 0.5 * min(1.0, span / self.cfg["conf_min_span"])
        nz_y, nz_x = np.nonzero(warped)
        lines = [ln for ln in (left, right) if ln is not None]
        clean = 0.0
        if len(nz_y) and lines:
            dist = np.min([np.abs(nz_x - ln.x(nz_y)) for ln in lines], axis=0)
            clean = float(np.mean(dist < 0.15 * self.width_px))
        a = self.cfg["conf_ema"]
        self.conf = (1 - a) * self.conf + a * support * clean
        return self.conf

    def update(self, mask):
        warped = self.bev.warp(mask)
        vx = self.bev.vehicle_x
        if self.method == "hough":
            left, right, debug = find_lines_hough(warped, vx, self.width_px, self.cfg)
        else:
            left, right, debug = find_lines_poly(warped, vx, self.width_px, self.cfg, self.prev)
        left, right = self._sanity(left, right)
        raw = (left, right)

        # ширина полосы запоминается только по кадрам с обеими найденными линиями
        if left is not None and right is not None:
            w = right.x(self.ys[0]) - left.x(self.ys[0])
            a = self.cfg["width_ema"]
            self.width_px = float(np.clip((1 - a) * self.width_px + a * w,
                                          0.6 * self.default_width, 1.6 * self.default_width))

        left = self.smoothers[0].update(left)
        right = self.smoothers[1].update(right)
        left, right = self._sanity_smoothed(left, right, raw)
        self.prev = (left, right)

        res = LaneResult(warped, raw, debug=debug,
                         confidence=self._confidence(warped, raw, left, right))
        res.reliable = res.confidence >= self.cfg["conf_min"]
        y = self.ys[0]
        if left is None and right is None:
            return res
        res.status = "both" if left is not None and right is not None else \
            ("left" if left is not None else "right")
        if right is None:            # достраиваем недостающую линию на ширину полосы
            right = LaneLine(left.coeffs + np.eye(len(left.coeffs))[-1] * self.width_px, inferred=True)
        elif left is None:
            left = LaneLine(right.coeffs - np.eye(len(right.coeffs))[-1] * self.width_px, inferred=True)
        res.left, res.right = left, right

        xl, xr = left.x(y), right.x(y)
        res.width_px = xr - xl
        # метров на пиксель — по запомненной ширине полосы, а не по ширине на этом кадре:
        # одна неточная линия иначе резко меняет масштаб и смещение «прыгает»
        mx = self.cfg["lane_width_m"] / self.width_px
        res.offset_m = float((vx - (xl + xr) / 2) * mx)
        res.radius_m = self._radius(left, right, mx)
        return res

    def _radius(self, left, right, mx):
        """Радиус кривизны R = (1 + (2Ay + B)^2)^1.5 / |2A| в метрах (для полиномов)."""
        my = self.cfg["view_length_m"] / self.bev.out_h             # метров на пиксель по y
        y = self.ys[0] * my
        radii = []
        for line in (left, right):
            if line.inferred or line.degree < 2:
                continue
            a = line.coeffs[0] * mx / my ** 2
            b = line.coeffs[1] * mx / my
            if abs(a) > 1e-9:
                radii.append((1 + (2 * a * y + b) ** 2) ** 1.5 / abs(2 * a))
        return float(np.mean(radii)) if radii else None


def lane_fit_residual(warped, line, margin):
    """Средний горизонтальный разброс пикселей маски вокруг линии (px):
    насколько хорошо модель (прямая или полином) повторяет форму разметки."""
    if line is None or line.inferred:
        return None
    nz_y, nz_x = np.nonzero(warped)
    if len(nz_y) == 0:
        return None
    d = np.abs(nz_x - line.x(nz_y))
    d = d[d < margin]
    return float(np.mean(d)) if len(d) >= 20 else None
