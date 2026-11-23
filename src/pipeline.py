"""Сегментация дорожной разметки на видео с автомобильного регистратора.

РК2: дополнительно ищется полоса движения в виде сверху (warpPerspective),
линии аппроксимируются (Хаф или полином), сглаживаются между кадрами
(скользящее среднее или фильтр Калмана) и считается отклонение машины
от центра полосы в метрах (см. src/lanes.py).

Примеры запуска (из корня проекта):
  python src/pipeline.py --input data/shadow.mp4                # видео с полосой и смещением
  python src/pipeline.py --input data/night.mp4 --debug         # сетка всех этапов
  python src/pipeline.py --input data/shadow.mp4 --show         # смотреть вживую (q — выход)
  python src/pipeline.py --input data/shadow.mp4 --frame 150    # сохранить этапы одного кадра
  python src/pipeline.py --input data/shadow.mp4 --method poly --smoothing ma  # полином и скользящее среднее
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import visualize as vis
from lanes import LaneTracker
from postprocess import TemporalSmoother, clean_mask, detect_lines
from preprocessing import build_roi_mask, preprocess, roi_points_px
from segmentation import segment

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
RESULTS_DIR = ROOT / "results"


VIDEO_CONFIG_DIR = ROOT / "configs" / "videos"


def _deep_merge(base, override):
    """Рекурсивно накладывает override поверх base (вложенные словари сливаются)."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None, video_name=None):
    """Загружает общий конфиг и, если есть, накладывает configs/videos/<video_name>.yaml.
    Так у каждого видео может быть свой ROI и пороги без копирования всего конфига."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if video_name:
        override = VIDEO_CONFIG_DIR / f"{video_name}.yaml"
        if override.exists():
            with open(override, encoding="utf-8") as f:
                cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
            print(f"Настройки для видео: {override.relative_to(ROOT)}")
    return cfg


class LaneSegmenter:
    """Полный пайплайн для одного видеопотока. Хранит состояние между кадрами
    (временное сглаживание маски и трекер полосы), поэтому на каждое видео —
    свой экземпляр или reset()."""

    def __init__(self, cfg, use_temporal=None, method=None, smoothing=None, lanes=None):
        self.cfg = cfg
        t = cfg["temporal"]
        enabled = t["enabled"] if use_temporal is None else use_temporal
        self.smoother = TemporalSmoother(t["alpha"], t["threshold"]) if enabled else None
        self._roi_cache = {}
        self.lanes_enabled = cfg["lanes"]["enabled"] if lanes is None else lanes
        self.method, self.smoothing = method, smoothing
        self.tracker = None              # создаётся на первом кадре: нужен его размер

    def reset(self):
        if self.smoother:
            self.smoother.reset()
        if self.tracker:
            self.tracker.reset()

    def roi_mask(self, shape):
        key = shape[:2]
        if key not in self._roi_cache:
            self._roi_cache[key] = build_roi_mask(shape, self.cfg["roi"]["points"])
        return self._roi_cache[key]

    def process(self, frame):
        """Обрабатывает один кадр BGR и возвращает словарь всех промежуточных результатов."""
        resized, equalized = preprocess(frame, self.cfg)
        roi = self.roi_mask(resized.shape)
        masks = segment(equalized, roi, self.cfg)
        cleaned = clean_mask(masks["combined"], self.cfg["postprocess"])
        final = self.smoother.update(cleaned) if self.smoother else cleaned

        lines = []
        if self.cfg["hough"]["enabled"] and not self.lanes_enabled:
            lines = detect_lines(final, self.cfg["hough"], self.cfg["postprocess"]["min_angle_deg"])

        # РК2: полоса ищется по маске до сглаживания маски — сглаживаются уже
        # параметры линий (скользящее среднее / Калман), иначе сравнение нечестное
        lane, bev = None, None
        if self.lanes_enabled:
            if self.tracker is None:
                self.tracker = LaneTracker(self.cfg, resized.shape, self.method, self.smoothing)
            lane, bev = self.tracker.update(cleaned), self.tracker.bev

        return {"input": resized, "equalized": equalized, "roi": roi, **masks,
                "cleaned": cleaned, "final": final, "lines": lines, "lane": lane, "bev": bev}


def render_result(stages, cfg, fps=None):
    """Финальный кадр: исходник + зелёная маска разметки + полоса движения
    (заливка, линии, смещение) + вид сверху в углу + контур ROI."""
    out = vis.overlay_mask(stages["input"], stages["final"])
    out = vis.draw_lines(out, stages["lines"])
    out = vis.draw_roi(out, roi_points_px(out.shape, cfg["roi"]["points"]))
    labels = []
    if stages.get("bev") is not None:
        out = vis.draw_lane(out, stages["lane"], stages["bev"])
        out = vis.add_inset(out, vis.bev_view(stages["lane"], stages["bev"]))
        labels = vis.lane_text(stages["lane"])
    if fps is not None:
        labels.append(f"FPS: {fps:.1f}")
    scale = 0.8 if out.shape[1] >= 640 else 0.5
    for i, text in enumerate(labels):
        out = vis.put_label(out, text, org=(10, int(28 + i * 36 * scale / 0.8)), scale=scale)
    return out


def render_debug(stages, result):
    """Сетка со всеми этапами — для демонстрации на защите."""
    roi_view = cv2.bitwise_and(stages["equalized"], stages["equalized"], mask=stages["roi"])
    items = [
        ("1. Input", stages["input"]),
        ("2. Blur + CLAHE + ROI", roi_view),
        ("3. White (top-hat + Otsu)", stages["white"]),
        ("4. Yellow (HLS)", stages["yellow"]),
        ("5. Edges (Sobel magnitude)", stages["gradient"]),
        ("6. Color confirmed by edges", stages["combined"]),
        ("7. Morphology + contours", stages["cleaned"]),
        ("8. Temporal smoothing", stages["final"]),
    ]
    if stages.get("bev") is not None:
        bev = stages["bev"]
        items[-1] = ("8. Bird's-eye (warpPerspective)", bev.warp(stages["input"], cv2.INTER_LINEAR))
        items.append(("9. Lane search (top view)", vis.bev_view(stages["lane"], bev)))
        items.append(("10. Result", result))
        return vis.make_grid(items, cols=5, cell_width=384)
    items.append(("9. Result", result))
    return vis.make_grid(items)


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Не удалось открыть видео: {path}")
    return cap


def process_video(input_path, output_path, cfg, debug=False, show=False, max_frames=None,
                  use_temporal=None, start_sec=0.0, method=None, smoothing=None, lanes=None):
    """Обрабатывает всё видео, пишет результат в output_path, возвращает среднее время на кадр (с)."""
    cap = open_video(input_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)
    segmenter = LaneSegmenter(cfg, use_temporal, method, smoothing, lanes)
    writer = None
    times = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        stages = segmenter.process(frame)
        times.append(time.perf_counter() - t0)

        fps = 1.0 / np.mean(times[-30:])
        result = render_result(stages, cfg, fps)
        out = render_debug(stages, result) if debug else result

        if writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                     src_fps, (w, h))
        writer.write(out)

        if show:
            cv2.imshow("Lane segmentation (q - quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if max_frames and len(times) >= max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    if not times:
        raise SystemExit("В видео не прочитано ни одного кадра.")
    mean_t = float(np.mean(times))
    print(f"Кадров: {len(times)} | среднее время: {mean_t * 1000:.1f} мс/кадр "
          f"({1 / mean_t:.1f} FPS) | результат: {output_path}")
    return mean_t


def save_frame_stages(input_path, frame_idx, out_dir, cfg, warmup=10, method=None, smoothing=None):
    """Сохраняет все этапы обработки одного кадра (для отчёта).
    Перед нужным кадром прогоняет warmup предыдущих, чтобы временное
    сглаживание успело накопиться, как при обычной обработке видео."""
    cap = open_video(input_path)
    start = max(0, frame_idx - warmup)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    segmenter = LaneSegmenter(cfg, method=method, smoothing=smoothing)
    stages = None
    for _ in range(frame_idx - start + 1):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"Кадр {frame_idx} не найден в видео.")
        stages = segmenter.process(frame)
    cap.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    result = render_result(stages, cfg)
    for name in ("input", "equalized", "white", "yellow", "gradient", "combined",
                 "cleaned", "final"):
        cv2.imwrite(str(out_dir / f"{name}.png"), stages[name])
    if stages.get("bev") is not None:
        bev = stages["bev"]
        cv2.imwrite(str(out_dir / "birdseye.png"), bev.warp(stages["input"], cv2.INTER_LINEAR))
        cv2.imwrite(str(out_dir / "lane_search.png"), vis.bev_view(stages["lane"], bev))
    cv2.imwrite(str(out_dir / "result.png"), result)
    cv2.imwrite(str(out_dir / "stages_grid.png"), render_debug(stages, result))
    cv2.imwrite(str(out_dir / "before_after.png"), vis.before_after(stages["input"], result))
    print(f"Этапы кадра {frame_idx} сохранены в {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Сегментация дорожной разметки на видео")
    ap.add_argument("--input", required=True, help="путь к видео, например data/day.mp4")
    ap.add_argument("--output", help="куда сохранить видео (по умолчанию results/<имя>_out.mp4)")
    ap.add_argument("--config", help="общий конфиг (по умолчанию configs/config.yaml)")
    ap.add_argument("--debug", action="store_true", help="сетка со всеми этапами вместо одного кадра")
    ap.add_argument("--show", action="store_true", help="показывать окно в реальном времени")
    ap.add_argument("--start", type=float, default=0.0, help="с какой секунды начать")
    ap.add_argument("--max-frames", type=int, help="обработать только N кадров (30 сек ≈ 900)")
    ap.add_argument("--no-temporal", action="store_true", help="выключить сглаживание между кадрами")
    ap.add_argument("--frame", type=int, help="вместо видео сохранить этапы одного кадра")
    ap.add_argument("--method", choices=["poly", "hough"], help="поиск линий (по умолчанию из конфига)")
    ap.add_argument("--smoothing", choices=["none", "ma", "kalman"],
                    help="сглаживание линий между кадрами (по умолчанию из конфига)")
    ap.add_argument("--no-lanes", action="store_true", help="только сегментация, без полосы (как в РК1)")
    args = ap.parse_args()

    input_path = Path(args.input)
    cfg = load_config(args.config, input_path.stem)
    RESULTS_DIR.mkdir(exist_ok=True)

    if args.frame is not None:
        out_dir = RESULTS_DIR / f"{input_path.stem}_frame{args.frame}"
        save_frame_stages(input_path, args.frame, out_dir, cfg, method=args.method,
                          smoothing=args.smoothing)
        return

    suffix = "_debug" if args.debug else "_out"
    output = Path(args.output) if args.output else RESULTS_DIR / f"{input_path.stem}{suffix}.mp4"
    process_video(input_path, output, cfg, debug=args.debug, show=args.show,
                  max_frames=args.max_frames,
                  use_temporal=False if args.no_temporal else None, start_sec=args.start,
                  method=args.method, smoothing=args.smoothing,
                  lanes=False if args.no_lanes else None)


if __name__ == "__main__":
    main()
