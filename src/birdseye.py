"""Вид сверху (bird's-eye view) через перспективное преобразование.

Камера смотрит на дорогу под углом, поэтому параллельные линии разметки
сходятся к точке схода. Если взять на дороге трапецию, которая в реальности
является прямоугольником (участок прямой полосы), и растянуть её в прямоугольник
(cv2.getPerspectiveTransform + cv2.warpPerspective), линии станут почти
вертикальными и параллельными. В таком виде:
  - левую и правую линии легко разделить по горизонтальной координате;
  - расстояние в пикселях пропорционально расстоянию в метрах
    (можно считать ширину полосы и смещение машины);
  - поворот выглядит как плавная кривая, которую можно аппроксимировать полиномом.

Калибровка под видео (подобрать трапецию src в configs/videos/<имя>.yaml):
  python src/birdseye.py --input data/shadow.mp4 --frame 115
  → results/shadow_birdseye.png: кадр с трапецией и вид сверху рядом.
Трапеция подобрана правильно, если на прямом участке линии в виде сверху
идут вертикально и параллельно.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


class BirdEye:
    """Прямое и обратное перспективное преобразование для кадров одного размера."""

    def __init__(self, cfg, frame_shape):
        h, w = frame_shape[:2]
        self.frame_size = (w, h)
        self.out_w, self.out_h = cfg["size"]
        margin = cfg["dst_margin"]

        # src: низ-лево, верх-лево, верх-право, низ-право (доли кадра, могут выходить за 0..1)
        self.src = np.float32([[x * w, y * h] for x, y in cfg["src"]])
        x0, x1 = margin * self.out_w, (1 - margin) * self.out_w
        self.dst = np.float32([[x0, self.out_h], [x0, 0], [x1, 0], [x1, self.out_h]])

        self.M = cv2.getPerspectiveTransform(self.src, self.dst)
        self.Minv = cv2.getPerspectiveTransform(self.dst, self.src)

        # где в виде сверху находится центр машины: точка кадра (vehicle_x, низ трапеции)
        bottom_y = (cfg["src"][0][1] + cfg["src"][3][1]) / 2 * h
        self.vehicle_x = float(self.to_bev(np.float32([[cfg["vehicle_x"] * w, bottom_y]]))[0, 0])

    def warp(self, img, interpolation=cv2.INTER_NEAREST):
        """Кадр или маска → вид сверху. Для масок INTER_NEAREST, чтобы не было полутонов."""
        return cv2.warpPerspective(img, self.M, (self.out_w, self.out_h), flags=interpolation)

    def to_bev(self, pts):
        """Точки кадра (N, 2) → координаты вида сверху."""
        return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), self.M).reshape(-1, 2)

    def to_frame(self, pts):
        """Точки вида сверху (N, 2) → координаты исходного кадра."""
        return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), self.Minv).reshape(-1, 2)


def calibration_view(frame, mask, bev):
    """Картинка для подбора трапеции: кадр с src, вид сверху кадра и маски."""
    import visualize as vis

    left = frame.copy()
    cv2.polylines(left, [bev.src.astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
    warped = bev.warp(frame, cv2.INTER_LINEAR)
    warped_mask = bev.warp(mask)
    for img in (warped,):
        x = int(round(bev.vehicle_x))
        cv2.line(img, (x, 0), (x, bev.out_h), (255, 0, 255), 1)
    h = left.shape[0]
    scale = h / bev.out_h
    side = [cv2.resize(vis.to_bgr(im), (int(bev.out_w * scale), h)) for im in (warped, warped_mask)]
    return np.hstack([vis.put_label(left, "Frame + src"), vis.put_label(side[0], "Bird's-eye", scale=0.6),
                      vis.put_label(side[1], "Mask (top view)", scale=0.6)])


def main():
    from pipeline import RESULTS_DIR, LaneSegmenter, load_config, open_video

    ap = argparse.ArgumentParser(description="Калибровка вида сверху для видео")
    ap.add_argument("--input", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    path = Path(args.input)
    cfg = load_config(args.config, path.stem)
    cap = open_video(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Кадр {args.frame} не найден")
    stages = LaneSegmenter(cfg, use_temporal=False).process(frame)
    bev = BirdEye(cfg["birdseye"], stages["input"].shape)
    out = RESULTS_DIR / f"{path.stem}_birdseye.png"
    RESULTS_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(out), calibration_view(stages["input"], stages["cleaned"], bev))
    print(f"Сохранено: {out}")


if __name__ == "__main__":
    main()
