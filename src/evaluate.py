"""Количественная оценка качества.

Команды (из корня проекта):
  1) Вытащить кадры для ручной разметки:
       python src/evaluate.py extract --video data/day.mp4 --every 30 --count 10
     → annotations/day/images/frame_00030.jpg ...
     Разметить их (CVAT, экспорт «Segmentation mask 1.1») и положить маски
     с теми же именами в annotations/day/masks/frame_00030.png.

  2) Точность по разметке (IoU, precision, recall, F1) для всех видео:
       python src/evaluate.py eval --all
     или для одного:  python src/evaluate.py eval --name day

  3) Устойчивость к помехам (шум, засветка, темнота, размытие, перекрытие):
       python src/evaluate.py robustness --all

  4) Метрики без разметки (FPS, стабильность маски между кадрами):
       python src/evaluate.py stats

  РК2 (полоса движения, см. src/lane_eval.py):
       python src/evaluate.py lanes              # 2 метода × 3 сглаживания на всех видео
       python src/evaluate.py review             # ручная проверка 50 кадров на видео
       python src/evaluate.py review-summary     # итог ручной проверки
       python src/evaluate.py lanes-robustness   # устойчивость к помехам
"""
import argparse
import csv
import re
import time
from pathlib import Path

import cv2
import numpy as np

import visualize as vis
from pipeline import ROOT, LaneSegmenter, load_config, open_video
from preprocessing import resize_frame

DATA_DIR = ROOT / "data"
ANN_DIR = ROOT / "annotations"
OUT_DIR = ROOT / "results" / "metrics"
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

# Этапы, на которых считаем метрики (абляция: вклад каждого шага пайплайна)
STAGES = {
    "color": "Только цвет/яркость",
    "combined": "+ градиент",
    "cleaned": "+ морфология и контуры",
    "final": "+ сглаживание по времени",
}


# ----------------------------- метрики --------------------------------

def compute_metrics(pred, gt, valid=None):
    """Попиксельные метрики бинарной сегментации.
    valid — маска области, где считаем (ROI): вне ROI метод разметку не ищет
    намеренно, поэтому сравнивать там нечестно."""
    p, g = pred > 0, gt > 0
    if valid is not None:
        v = valid > 0
        p, g = p & v, g & v
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


def mean_metrics(rows):
    keys = ("iou", "precision", "recall", "f1")
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


# ---------------------------- данные ----------------------------------

def find_video(name):
    for ext in VIDEO_EXTS:
        path = DATA_DIR / f"{name}{ext}"
        if path.exists():
            return path
    raise SystemExit(f"Не найдено видео data/{name}.* для разметки annotations/{name}")


def frame_index(path):
    """frame_00030.png → 30"""
    digits = re.findall(r"\d+", path.stem)
    if not digits:
        raise ValueError(f"В имени {path.name} нет номера кадра")
    return int(digits[-1])


def load_gt(ann_name):
    """Загружает маски разметки: {номер кадра: бинарная маска}.
    Любой ненулевой пиксель (в т.ч. цветной из CVAT) считается разметкой."""
    mask_dir = ANN_DIR / ann_name / "masks"
    files = sorted(mask_dir.glob("*.png"))
    if not files:
        raise SystemExit(f"Нет масок в {mask_dir}")
    gt = {}
    for f in files:
        m = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[:, :, :3].max(axis=2)
        gt[frame_index(f)] = (m > 0).astype(np.uint8) * 255
    return gt


def annotated_names():
    names = [d.name for d in sorted(ANN_DIR.iterdir())
             if d.is_dir() and any((d / "masks").glob("*.png"))] if ANN_DIR.exists() else []
    if not names:
        raise SystemExit("Нет размеченных видео в annotations/*/masks/")
    return names


def fit_to(mask, shape):
    """Приводит маску разметки к размеру предсказания (без интерполяции значений)."""
    h, w = shape[:2]
    if mask.shape[:2] == (h, w):
        return mask
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})


def print_table(rows, columns):
    widths = [max(len(c), *(len(_fmt(r[c])) for r in rows)) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    for r in rows:
        print("  ".join(_fmt(r[c]).ljust(w) for c, w in zip(columns, widths)))


def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else str(v)


# ---------------------------- команды ---------------------------------

def cmd_extract(args, cfg_path):
    """Сохраняет кадры (в рабочем разрешении пайплайна) для ручной разметки."""
    video = Path(args.video)
    cfg = load_config(cfg_path, video.stem)
    out = ANN_DIR / video.stem
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    cap = open_video(video)
    saved = 0
    for i in range(args.count):
        idx = args.start + i * args.every
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_frame(frame, cfg["resize_width"])
        cv2.imwrite(str(out / "images" / f"frame_{idx:05d}.jpg"), frame)
        saved += 1
    cap.release()
    print(f"Сохранено {saved} кадров в {out / 'images'}. Маски клади в {out / 'masks'}")


def evaluate_video(name, cfg_path):
    """Прогоняет видео целиком (чтобы работало сглаживание по времени)
    и считает метрики на размеченных кадрах для каждого этапа пайплайна."""
    cfg = load_config(cfg_path, name)
    gt = load_gt(name)
    cap = open_video(find_video(name))
    segmenter = LaneSegmenter(cfg)
    last = max(gt)
    rows, times = [], []
    idx = 0
    while idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        stages = segmenter.process(frame)
        times.append(time.perf_counter() - t0)
        if idx in gt:
            g = fit_to(gt[idx], stages["final"].shape)
            row = {"frame": idx}
            for stage in STAGES:
                m = compute_metrics(stages[stage], g, stages["roi"])
                for k, v in m.items():
                    row[f"{stage}_{k}"] = v
            rows.append(row)
        idx += 1
    cap.release()
    if not rows:
        raise SystemExit(f"{name}: ни один размеченный кадр не найден в видео")
    write_csv(OUT_DIR / f"{name}_per_frame.csv", rows)
    return rows, float(np.mean(times))


def cmd_eval(args, cfg_path):
    names = annotated_names() if args.all else [args.name]
    summary, ablation = [], []
    for name in names:
        rows, mean_t = evaluate_video(name, cfg_path)
        final = mean_metrics([{k: r[f"final_{k}"] for k in ("iou", "precision", "recall", "f1")}
                              for r in rows])
        summary.append({"video": name, "frames": len(rows), **final,
                        "ms_per_frame": mean_t * 1000, "fps": 1 / mean_t})
        ablation.append({"video": name, **{s: float(np.mean([r[f"{s}_iou"] for r in rows]))
                                           for s in STAGES}})

    print("\nИтоговое качество (внутри ROI):")
    print_table(summary, ["video", "frames", "iou", "precision", "recall", "f1", "fps"])
    print("\nАбляция — средний IoU после каждого этапа:")
    print_table(ablation, ["video", *STAGES])

    write_csv(OUT_DIR / "summary.csv", summary)
    write_csv(OUT_DIR / "ablation.csv", ablation)
    labels = [r["video"] for r in summary]
    vis.plot_grouped_bars(
        labels, {k.upper() if k == "iou" else k.capitalize(): [r[k] for r in summary]
                 for k in ("iou", "precision", "recall", "f1")},
        "Качество сегментации по условиям съёмки", "значение",
        OUT_DIR / "metrics_by_condition.png")
    vis.plot_grouped_bars(
        labels, {STAGES[s]: [r[s] for r in ablation] for s in STAGES},
        "Вклад этапов пайплайна (абляция)", "IoU", OUT_DIR / "ablation.png")
    print(f"\nТаблицы и графики: {OUT_DIR}")


# --- помехи для теста устойчивости (все применяются к исходному кадру) ---

def _noise(img, _):
    rng = np.random.default_rng(0)
    return np.clip(img.astype(np.float32) + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)


def _dark(img, _):
    lut = np.array([((i / 255.0) ** 2.2) * 255 * 0.6 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def _bright(img, _):
    return cv2.convertScaleAbs(img, alpha=1.0, beta=70)


def _glare(img, _):
    """Блик от солнца: яркое радиальное пятно в верхней части ROI."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - 0.55 * w, yy - 0.62 * h) / (0.35 * w)
    spot = (np.clip(1 - d, 0, 1) ** 1.5 * 200)[..., None]
    return np.clip(img.astype(np.float32) + spot, 0, 255).astype(np.uint8)


def _motion_blur(img, _):
    k = np.zeros((15, 15), np.float32)
    k[7, :] = 1.0 / 15
    return cv2.filter2D(img, -1, k)


OCCLUDER = (0.30, 0.68, 0.52, 0.93)  # x1, y1, x2, y2 в долях кадра — «машина» впереди


def _occlusion(img, _):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = OCCLUDER
    out = img.copy()
    cv2.rectangle(out, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (60, 60, 60), -1)
    cv2.rectangle(out, (int(x1 * w), int((y1 + 0.18) * h)), (int(x2 * w), int(y2 * h)),
                  (25, 25, 25), -1)
    return out


PERTURBATIONS = {
    "original": lambda img, _: img,
    "noise": _noise,
    "dark": _dark,
    "bright": _bright,
    "glare": _glare,
    "motion_blur": _motion_blur,
    "occlusion": _occlusion,
}


def cmd_robustness(args, cfg_path):
    """Одиночные кадры (без сглаживания), к которым добавлены искусственные помехи.
    Для перекрытия область «машины» исключается из подсчёта: проверяем,
    что метод не ломается на остальной части кадра и не даёт ложных срабатываний."""
    names = annotated_names() if args.all else [args.name]
    rows = []
    for name in names:
        cfg = load_config(cfg_path, name)
        segmenter = LaneSegmenter(cfg, use_temporal=False)
        gt = load_gt(name)
        cap = open_video(find_video(name))
        per_pert = {p: [] for p in PERTURBATIONS}
        examples = {}
        for idx, gmask in sorted(gt.items()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            frame = resize_frame(frame, cfg["resize_width"])
            for pname, fn in PERTURBATIONS.items():
                stages = segmenter.process(fn(frame, cfg))
                g = fit_to(gmask, stages["final"].shape)
                valid = stages["roi"].copy()
                if pname == "occlusion":
                    h, w = valid.shape
                    x1, y1, x2, y2 = OCCLUDER
                    valid[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 0
                per_pert[pname].append(compute_metrics(stages["final"], g, valid)["iou"])
                if pname not in examples:
                    examples[pname] = vis.overlay_mask(stages["input"], stages["final"])
        cap.release()
        row = {"video": name, **{p: float(np.mean(v)) if v else 0.0 for p, v in per_pert.items()}}
        rows.append(row)

        grid = vis.make_grid([(p, img) for p, img in examples.items()], cols=4, cell_width=400)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT_DIR / f"{name}_robustness_examples.png"), grid)

    print("\nУстойчивость — средний IoU при помехах:")
    print_table(rows, ["video", *PERTURBATIONS])
    write_csv(OUT_DIR / "robustness.csv", rows)
    vis.plot_grouped_bars(list(PERTURBATIONS), {r["video"]: [r[p] for p in PERTURBATIONS]
                                                for r in rows},
                          "Устойчивость к помехам", "IoU", OUT_DIR / "robustness.png")
    print(f"\nТаблицы и графики: {OUT_DIR}")


def cmd_stats(args, cfg_path):
    """Метрики без ручной разметки:
    - FPS (скорость);
    - стабильность: IoU маски с маской предыдущего кадра. Соседние кадры почти
      одинаковы, поэтому резкие скачки = мерцание. Сравниваем со сглаживанием и без;
    - покрытие: доля ROI, отмеченная как разметка."""
    videos = [Path(v) for v in args.videos] if args.videos else \
        sorted(p for p in DATA_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit("Нет видео в data/")
    rows, stability_curves = [], {}
    for video in videos:
        cfg = load_config(cfg_path, video.stem)
        for temporal in (False, True):
            segmenter = LaneSegmenter(cfg, use_temporal=temporal)
            cap = open_video(video)
            prev, ious, covers, times = None, [], [], []
            while len(times) < args.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                stages = segmenter.process(frame)
                times.append(time.perf_counter() - t0)
                final, roi = stages["final"], stages["roi"]
                covers.append(np.count_nonzero(final) / max(np.count_nonzero(roi), 1))
                if prev is not None:
                    ious.append(compute_metrics(final, prev, roi)["iou"])
                prev = final
            cap.release()
            label = "со сглаживанием" if temporal else "без сглаживания"
            rows.append({"video": video.stem, "temporal": label, "frames": len(times),
                         "fps": 1 / float(np.mean(times)),
                         "stability_iou": float(np.mean(ious)) if ious else 0.0,
                         "coverage_pct": 100 * float(np.mean(covers))})
            if video == videos[0]:
                stability_curves[label] = (np.arange(1, len(ious) + 1), ious)

    print("\nСкорость и стабильность:")
    print_table(rows, ["video", "temporal", "frames", "fps", "stability_iou", "coverage_pct"])
    write_csv(OUT_DIR / "stats.csv", rows)
    names = list(dict.fromkeys(r["video"] for r in rows))
    by = {(r["video"], r["temporal"]): r for r in rows}
    vis.plot_grouped_bars(
        names, {t: [by[(n, t)]["stability_iou"] for n in names]
                for t in ("без сглаживания", "со сглаживанием")},
        "Стабильность маски между соседними кадрами", "IoU(кадр t, кадр t-1)",
        OUT_DIR / "stability.png")
    vis.plot_series(stability_curves, f"Стабильность по кадрам: {videos[0].stem}",
                    "кадр", "IoU с предыдущим кадром", OUT_DIR / "stability_curve.png")
    print(f"\nТаблицы и графики: {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser(description="Оценка качества сегментации разметки")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="вытащить кадры для ручной разметки")
    p.add_argument("--video", required=True)
    p.add_argument("--every", type=int, default=30, help="шаг между кадрами")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--start", type=int, default=30)

    for name in ("eval", "robustness"):
        p = sub.add_parser(name)
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--name", help="имя папки в annotations/ (= имя видео в data/)")
        g.add_argument("--all", action="store_true", help="все размеченные видео")

    p = sub.add_parser("stats", help="FPS и стабильность без разметки")
    p.add_argument("--videos", nargs="*", help="по умолчанию — все видео в data/")
    p.add_argument("--max-frames", type=int, default=300)

    import lane_eval                       # команды РК2: lanes, review, review-summary, lanes-robustness
    commands = {"extract": cmd_extract, "eval": cmd_eval,
                "robustness": cmd_robustness, "stats": cmd_stats, **lane_eval.register(sub)}
    args = ap.parse_args()
    commands[args.cmd](args, args.config)


if __name__ == "__main__":
    main()
