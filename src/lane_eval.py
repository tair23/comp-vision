"""РК2: количественная оценка поиска полосы (команды подключены в evaluate.py).

  python src/evaluate.py lanes              # все видео из evaluation.videos: 2 метода × 3 сглаживания
  python src/evaluate.py review             # ручная проверка 50 кадров на видео (окно OpenCV)
  python src/evaluate.py review-summary     # доля верных кадров по ручной проверке
  python src/evaluate.py lanes-robustness   # шум, темнота, засветка, блик, размытие, перекрытие

Метрики (столбец «Чем измерять» в задании РК2):
  - доля кадров с верно найденной разметкой — ручная проверка 50 кадров на видео
    (кадры равномерно по оцениваемому участку, у каждого кадра две картинки:
    A — метод Хафа, B — полином; оба со сглаживанием Калмана);
  - FPS — время сегментации + время поиска полосы на кадр;
  - тест на нескольких видео при разном освещении (shadow, rain, night, snow).
Дополнительно, без ручной разметки:
  - detected — доля кадров, где есть оценка полосы (найдена или удержана сглаживанием);
  - both — доля кадров, где на кадре найдены обе линии;
  - jitter — среднее |смещение_t − смещение_{t−1}| в метрах: насколько дрожит результат
    (меньше — стабильнее; сравнение none / ma / kalman);
  - residual — средний горизонтальный разброс пикселей разметки вокруг найденной линии (px):
    насколько форма модели совпадает с разметкой (прямая Хафа против полинома на поворотах).
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import visualize as vis
from lanes import METHODS, SMOOTHERS, LaneTracker, lane_fit_residual
from pipeline import ROOT, LaneSegmenter, load_config, open_video, render_result
from preprocessing import resize_frame

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results" / "metrics"
REVIEW_DIR = ROOT / "annotations" / "review"
COMBOS = [(m, s) for m in METHODS for s in SMOOTHERS]
REVIEW_COMBOS = [("hough", "kalman"), ("poly", "kalman")]     # что показывается при ручной проверке


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})


def _merge_csv(path, rows, keys):
    """Дописывает новые строки к сохранённой таблице: строки других видео остаются как были.
    Поэтому одно видео можно пересчитать отдельно (--name), не теряя результаты остальных."""
    old = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k, v in r.items():
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
                old.append(r)
    fresh = {tuple(r[k] for k in keys) for r in rows}
    merged = [r for r in old if tuple(r[k] for k in keys) not in fresh] + rows
    _write_csv(path, merged)
    return merged


def _with_data(names):
    """Только те видео, файлы которых есть в data/ (в git видео не хранятся)."""
    have = [n for n in names if any(DATA_DIR.glob(f"{n}.*"))]
    for n in names:
        if n not in have:
            print(f"{n}: нет видео в {DATA_DIR}, пропуск (прежние результаты сохраняются)")
    if not have:
        raise SystemExit("Нет ни одного видео в data/.")
    return have


def _print_table(rows, cols):
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    widths = [max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(w) for c, w in zip(cols, widths)))


def eval_videos(cfg_path):
    base = load_config(cfg_path)
    return base["evaluation"]["videos"]


def segment_range(cfg):
    e = cfg["evaluation"]
    return e["start"], e["frames"]


def review_indices(start, frames, n):
    """n кадров равномерно по участку (без первых 30 — пусть сглаживание «прогреется»)."""
    lo = start + min(30, frames // 10)
    return set(int(round(x)) for x in np.linspace(lo, start + frames - 1, n))


def side_by_side(a, b, label_a="A: Hough + Kalman", label_b="B: Poly + Kalman"):
    return np.hstack([vis.put_label(a, label_a, scale=0.6), vis.put_label(b, label_b, scale=0.6)])


# ------------------------------- lanes -------------------------------

def run_video(name, cfg_path, save_review=True):
    """Один проход по участку видео: сегментация один раз, затем все 6 комбинаций
    «метод × сглаживание» на одной и той же маске (честное сравнение и экономия времени)."""
    cfg = load_config(cfg_path, name)
    start, frames = segment_range(cfg)
    path = next(p for p in DATA_DIR.glob(f"{name}.*"))
    cap = open_video(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    seg = LaneSegmenter(cfg, lanes=False)
    trackers = None
    review = review_indices(start, frames, cfg["evaluation"]["review_frames"]) if save_review else set()
    rev_dir = REVIEW_DIR / name / "images"
    if save_review:
        rev_dir.mkdir(parents=True, exist_ok=True)

    per_frame = {c: [] for c in COMBOS}
    seg_times = []
    for i in range(frames):
        ok, frame = cap.read()
        if not ok:
            break
        idx = start + i
        t0 = time.perf_counter()
        stages = seg.process(frame)
        seg_times.append(time.perf_counter() - t0)
        stages["lines"] = []                     # отрезки Хафа РК1 на кадре не рисуем
        if trackers is None:
            trackers = {c: LaneTracker(cfg, stages["input"].shape, *c) for c in COMBOS}
        lanes = {}
        for c, tr in trackers.items():
            t0 = time.perf_counter()
            lane = tr.update(stages["cleaned"])
            dt = time.perf_counter() - t0
            lanes[c] = lane
            margin = cfg["lanes"]["window_margin"] * tr.width_px
            res = [lane_fit_residual(lane.warped, ln, margin) for ln in lane.raw]
            res = [r for r in res if r is not None]
            per_frame[c].append({
                "frame": idx, "status": lane.status,
                "both_raw": int(lane.raw[0] is not None and lane.raw[1] is not None),
                "any_raw": int(lane.raw[0] is not None or lane.raw[1] is not None),
                "offset_m": lane.offset_m, "radius_m": lane.radius_m,
                "residual_px": float(np.mean(res)) if res else None,
                "confidence": lane.confidence, "lane_ms": dt * 1000,
            })
        if idx in review:
            imgs = []
            for c in REVIEW_COMBOS:
                st = dict(stages, lane=lanes[c], bev=trackers[c].bev)
                imgs.append(render_result(st, cfg))
            cv2.imwrite(str(rev_dir / f"frame_{idx:05d}.jpg"), side_by_side(*imgs),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    cap.release()
    return per_frame, float(np.mean(seg_times)), cfg


def summarize(name, per_frame, seg_t):
    rows = []
    for (method, smoothing), fr in per_frame.items():
        offs = [f["offset_m"] for f in fr]
        jumps = [abs(b - a) for a, b in zip(offs, offs[1:]) if a is not None and b is not None]
        resid = [f["residual_px"] for f in fr if f["residual_px"] is not None]
        lane_t = float(np.mean([f["lane_ms"] for f in fr])) / 1000
        rows.append({
            "video": name, "method": method, "smoothing": smoothing, "frames": len(fr),
            "detected_pct": 100 * np.mean([f["status"] != "none" for f in fr]),
            "both_pct": 100 * np.mean([f["both_raw"] for f in fr]),
            "any_line_pct": 100 * np.mean([f["any_raw"] for f in fr]),
            "jitter_m": float(np.mean(jumps)) if jumps else float("nan"),
            "residual_px": float(np.mean(resid)) if resid else float("nan"),
            "lane_ms": lane_t * 1000, "fps": 1 / (seg_t + lane_t),
        })
    return rows


def cmd_lanes(args, cfg_path):
    names = _with_data([args.name] if args.name else eval_videos(cfg_path))
    all_rows, series = [], {}
    for name in names:
        print(f"\n=== {name} ===")
        per_frame, seg_t, cfg = run_video(name, cfg_path, save_review=not args.no_review)
        rows = summarize(name, per_frame, seg_t)
        all_rows.extend(rows)
        for c, fr in per_frame.items():
            _write_csv(OUT_DIR / "lanes" / f"{name}_{c[0]}_{c[1]}.csv",
                       [{k: ("" if v is None else v) for k, v in f.items()} for f in fr])
        series[name] = per_frame
        _print_table(rows, ["method", "smoothing", "detected_pct", "both_pct", "jitter_m",
                            "residual_px", "fps"])
        print(f"сегментация: {seg_t * 1000:.1f} мс/кадр")
    all_rows = _merge_csv(OUT_DIR / "lanes_summary.csv", all_rows, ("video", "method", "smoothing"))
    plot_lanes(all_rows, series)
    print(f"\nТаблицы и графики: {OUT_DIR}")


def plot_lanes(rows, series):
    names = list(dict.fromkeys(r["video"] for r in rows))
    by = {(r["video"], r["method"], r["smoothing"]): r for r in rows}
    combos = [f"{m}+{s}" for m, s in COMBOS]
    vis.plot_grouped_bars(names, {c: [by[(n, *c.split("+"))]["detected_pct"] / 100 for n in names]
                                  for c in combos},
                          "Доля кадров с оценкой полосы", "доля кадров", OUT_DIR / "lanes_detected.png")
    vis.plot_grouped_bars(names, {f"{m}: обе линии на кадре": [by[(n, m, "none")]["both_pct"] / 100 for n in names]
                                  for m in METHODS},
                          "Доля кадров, где найдены обе линии (без сглаживания)", "доля кадров",
                          OUT_DIR / "lanes_both.png")
    jit = {f"poly + {s}": [by[(n, "poly", s)]["jitter_m"] for n in names] for s in SMOOTHERS}
    vis.plot_grouped_bars(names, jit, "Дрожание смещения между кадрами (меньше — стабильнее)",
                          "среднее |Δ смещения|, м", OUT_DIR / "lanes_jitter.png", ylim=None)
    res = {m: [by[(n, m, "none")]["residual_px"] for n in names] for m in METHODS}
    vis.plot_grouped_bars(names, res, "Отклонение пикселей разметки от модели линии (меньше — точнее)",
                          "px", OUT_DIR / "lanes_residual.png", ylim=None)
    fps = {m: [by[(n, m, "kalman")]["fps"] for n in names] for m in METHODS}
    vis.plot_grouped_bars(names, fps, "Скорость обработки (сегментация + полоса)", "FPS",
                          OUT_DIR / "lanes_fps.png", ylim=None)
    for name, per_frame in series.items():
        s = {}
        for sm in SMOOTHERS:
            fr = per_frame[("poly", sm)]
            s[f"poly + {sm}"] = (np.array([f["frame"] for f in fr]),
                                 np.array([np.nan if f["offset_m"] is None else f["offset_m"] for f in fr]))
        vis.plot_series(s, f"Отклонение от центра полосы: {name}", "кадр",
                        "смещение, м (>0 — правее центра)", OUT_DIR / f"offset_{name}.png")


# ------------------------------ smoothing ------------------------------

def cmd_smoothing(args, cfg_path):
    """Характеристики сглаживания на синтетической линии (без видео, воспроизводимо):
    - отклик на скачок: линия резко сдвигается на 40 px (перестроение / поворот руля) —
      через сколько кадров оценка проходит 90% скачка (меньше — быстрее реагирует);
    - подавление шума: к неподвижной линии добавлен шум σ = 5 px —
      во сколько раз уменьшается разброс оценки (меньше σ_вых/σ_вх — сильнее сглаживание);
    - пропуск: линия пропадает на 10 кадров — удерживается ли оценка."""
    from lanes import LaneLine

    cfg = load_config(cfg_path)["lanes"]
    ys = np.array([599.0, 396.0, 198.0, 0.0])
    gate = cfg["gate"] * cfg["lane_width_frac"] * 400
    rows, curves = [], {}
    for name, cls in SMOOTHERS.items():
        line_at = lambda x: LaneLine(np.array([0.0, float(x)]), 100, (0, 599))
        # скачок
        sm, out = cls(ys, 1, cfg, gate), []
        for t in range(60):
            res = sm.update(line_at(200 if t < 20 else 240))
            out.append(res.x(599) if res is not None else np.nan)
        out = np.array(out)
        reached = np.flatnonzero(out[20:] >= 200 + 0.9 * 40)
        curves[name] = (np.arange(-20, 40), out - 200)
        # шум
        rng = np.random.default_rng(0)
        meas = 200 + rng.normal(0, 5, 400)
        sm, est = cls(ys, 1, cfg, gate), []
        for x in meas:
            est.append(sm.update(line_at(x)).x(599))
        ratio = float(np.std(est[50:]) / np.std(meas[50:]))
        # пропуск 10 кадров
        sm = cls(ys, 1, cfg, gate)
        for _ in range(20):
            sm.update(line_at(200))
        held = all(sm.update(None) is not None for _ in range(10))
        rows.append({"smoothing": name,
                     "response_90_frames": int(reached[0]) if len(reached) else -1,
                     "noise_ratio": ratio, "holds_10_missing": "да" if held else "нет"})
    print("\nСглаживание на синтетической линии:")
    _print_table(rows, ["smoothing", "response_90_frames", "noise_ratio", "holds_10_missing"])
    _write_csv(OUT_DIR / "smoothing_synthetic.csv", rows)
    vis.plot_series(curves, "Отклик на резкий сдвиг линии на 40 px (кадр 0)", "кадр",
                    "сдвиг оценки, px", OUT_DIR / "smoothing_step.png")
    print(f"Таблица и график: {OUT_DIR}")


# ------------------------------- review -------------------------------

KEYS_HELP = "y - correct | n - wrong | b - back | q - save and quit"


def cmd_review(args, cfg_path):
    """Ручная проверка: для каждого кадра сначала оценивается картинка A (Хаф), потом B (полином).
    Верно = показанная полоса совпадает с реальной полосой движения (границы и направление
    смещения), или разметки на кадре нет и программа это сообщает (Lane: not found)."""
    names = [args.name] if args.name else eval_videos(cfg_path)
    for name in names:
        img_dir = REVIEW_DIR / name / "images"
        files = sorted(img_dir.glob("*.jpg"))
        if not files:
            print(f"{name}: нет кадров в {img_dir}. Сначала: python src/evaluate.py lanes")
            continue
        labels_path = REVIEW_DIR / name / "labels.csv"
        labels = {}
        if labels_path.exists():
            with open(labels_path, encoding="utf-8") as f:
                labels = {r["frame"]: r for r in csv.DictReader(f)}
        todo = [p for p in files if args.redo or p.stem not in labels]
        print(f"{name}: {len(todo)} кадров к проверке ({KEYS_HELP})")
        i, part, cur = 0, 0, {}
        win = f"review {name}: {KEYS_HELP}"
        while i < len(todo):
            img = cv2.imread(str(todo[i]))
            w = img.shape[1] // 2
            view = img.copy()
            x0 = part * w
            cv2.rectangle(view, (x0 + 2, 2), (x0 + w - 2, img.shape[0] - 2), (0, 0, 255), 4)
            title = f"{i + 1}/{len(todo)}  {'A (Hough)' if part == 0 else 'B (Poly)'}: correct? y/n"
            view = vis.put_label(view, title, org=(10, img.shape[0] - 15), scale=0.7)
            if view.shape[1] > 1800:
                view = cv2.resize(view, None, fx=1800 / view.shape[1], fy=1800 / view.shape[1])
            cv2.imshow(win, view)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("y"), ord("n")):
                cur["hough" if part == 0 else "poly"] = int(key == ord("y"))
                if part == 0:
                    part = 1
                else:
                    labels[todo[i].stem] = {"frame": todo[i].stem, **cur}
                    cur, part, i = {}, 0, i + 1
            elif key == ord("b"):
                cur, part, i = {}, 0, max(0, i - 1)
            elif key == ord("q"):
                break
        cv2.destroyAllWindows()
        if labels:
            rows = [labels[k] for k in sorted(labels)]
            _write_csv(labels_path, rows)
            print(f"{name}: сохранено {len(rows)} оценок в {labels_path}")


def cmd_review_summary(args, cfg_path):
    rows = []
    for name in eval_videos(cfg_path):
        p = REVIEW_DIR / name / "labels.csv"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            lab = list(csv.DictReader(f))
        rows.append({"video": name, "frames": len(lab),
                     "hough_correct_pct": 100 * np.mean([int(r["hough"]) for r in lab]),
                     "poly_correct_pct": 100 * np.mean([int(r["poly"]) for r in lab])})
    if not rows:
        raise SystemExit("Нет оценок: сначала python src/evaluate.py review")
    print("\nРучная проверка — доля кадров с верно найденной полосой:")
    _print_table(rows, ["video", "frames", "hough_correct_pct", "poly_correct_pct"])
    _write_csv(OUT_DIR / "review_summary.csv", rows)
    vis.plot_grouped_bars([r["video"] for r in rows],
                          {"Hough + Kalman": [r["hough_correct_pct"] / 100 for r in rows],
                           "Poly + Kalman": [r["poly_correct_pct"] / 100 for r in rows]},
                          "Ручная проверка: доля кадров с верно найденной полосой", "доля кадров",
                          OUT_DIR / "review_correct.png")
    print(f"Таблица и график: {OUT_DIR}")


def cmd_confidence(args, cfg_path):
    """Проверка оценки уверенности: сравнивает её с ручными оценками кадров.
    Если уверенность полезна, среди уверенных кадров верных больше, чем среди неуверенных."""
    thr = load_config(cfg_path)["lanes"]["conf_min"]
    rows = []
    for method in METHODS:
        for name in eval_videos(cfg_path):
            labels, frames = REVIEW_DIR / name / "labels.csv", OUT_DIR / "lanes" / f"{name}_{method}_kalman.csv"
            if not labels.exists() or not frames.exists():
                continue
            with open(frames, encoding="utf-8") as f:
                conf = {int(r["frame"]): float(r["confidence"]) for r in csv.DictReader(f) if r.get("confidence")}
            if not conf:
                continue                         # видео посчитано до появления уверенности
            with open(labels, encoding="utf-8") as f:
                pairs = [(conf[int(r["frame"][6:])] >= thr, int(r[method])) for r in csv.DictReader(f)]
            sure, unsure = [ok for c, ok in pairs if c], [ok for c, ok in pairs if not c]
            rows.append({"video": name, "method": method, "frames": len(pairs),
                         "correct_all": sum(sure) + sum(unsure),
                         "confident": len(sure), "confident_correct": sum(sure),
                         "unsure": len(unsure), "unsure_correct": sum(unsure)})
    if not rows:
        raise SystemExit("Нет данных: сначала python src/evaluate.py lanes и review")
    print(f"\nУверенность против ручной проверки (порог {thr}):")
    _print_table(rows, list(rows[0]))
    _write_csv(OUT_DIR / "confidence_check.csv", rows)


# --------------------------- lanes-robustness ---------------------------

def cmd_lanes_robustness(args, cfg_path):
    """Одиночные кадры (те же, что для ручной проверки) без сглаживания: к кадру добавляется
    помеха, и результат сравнивается с результатом на чистом кадре.
    Совпало = на обоих кадрах полосы нет, либо на обоих есть и смещение отличается < 0.25 м."""
    from evaluate import OCCLUDER, PERTURBATIONS

    rows = []
    for name in _with_data([args.name] if args.name else eval_videos(cfg_path)):
        cfg = load_config(cfg_path, name)
        start, frames = segment_range(cfg)
        idxs = sorted(review_indices(start, frames, cfg["evaluation"]["review_frames"]))
        path = next(p for p in DATA_DIR.glob(f"{name}.*"))
        cap = open_video(path)
        seg = LaneSegmenter(cfg, use_temporal=False, lanes=False)
        stats = {(m, p): [] for m in METHODS for p in PERTURBATIONS if p != "original"}
        found = {(m, p): [] for m in METHODS for p in PERTURBATIONS}
        examples = {}
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            frame = resize_frame(frame, cfg["resize_width"])
            for m in METHODS:
                ref = None
                for pname, fn in PERTURBATIONS.items():
                    st = seg.process(fn(frame, cfg))
                    tr = LaneTracker(cfg, st["input"].shape, m, "none")
                    lane = tr.update(st["cleaned"])
                    found[(m, pname)].append(lane.status != "none")
                    if pname == "original":
                        ref = lane
                    else:
                        same = (ref.offset_m is None and lane.offset_m is None) or (
                            ref.offset_m is not None and lane.offset_m is not None and
                            abs(ref.offset_m - lane.offset_m) < 0.25)
                        stats[(m, pname)].append(same)
                    if m == "poly" and idx == idxs[len(idxs) // 2]:
                        examples[pname] = render_result(dict(st, lane=lane, bev=tr.bev), cfg)
        cap.release()
        for m in METHODS:
            row = {"video": name, "method": m,
                   "found_original_pct": 100 * np.mean(found[(m, "original")])}
            for p in PERTURBATIONS:
                if p != "original":
                    row[f"{p}_same_pct"] = 100 * np.mean(stats[(m, p)])
            rows.append(row)
        if examples:
            cv2.imwrite(str(OUT_DIR / f"{name}_lanes_robustness_examples.png"),
                        vis.make_grid(list(examples.items()), cols=4, cell_width=400))
    print("\nУстойчивость поиска полосы (доля кадров, где результат совпал с чистым кадром, %):")
    cols = ["video", "method", "found_original_pct"] + [f"{p}_same_pct" for p in PERTURBATIONS if p != "original"]
    _print_table(rows, cols)
    rows = _merge_csv(OUT_DIR / "lanes_robustness.csv", rows, ("video", "method"))
    plot_robustness(rows)
    print(f"Таблица и графики: {OUT_DIR}")


def plot_robustness(rows):
    perts = [k[:-len("_same_pct")] for k in rows[0] if k.endswith("_same_pct")]
    vis.plot_grouped_bars(perts, {f"{r['video']} ({r['method']})": [r[f"{p}_same_pct"] / 100 for p in perts]
                                  for r in rows if r["method"] == "poly"},
                          "Устойчивость поиска полосы к помехам (poly)", "доля совпавших кадров",
                          OUT_DIR / "lanes_robustness.png")


def register(sub):
    """Добавляет команды РК2 в argparse из evaluate.py."""
    p = sub.add_parser("lanes", help="РК2: метрики поиска полосы, 2 метода × 3 сглаживания")
    p.add_argument("--name", help="одно видео (по умолчанию evaluation.videos)")
    p.add_argument("--no-review", action="store_true", help="не сохранять кадры для ручной проверки")
    p = sub.add_parser("review", help="РК2: ручная проверка кадров")
    p.add_argument("--name")
    p.add_argument("--redo", action="store_true", help="переоценить уже проверенные кадры")
    sub.add_parser("review-summary", help="РК2: итог ручной проверки")
    sub.add_parser("confidence", help="РК2: проверка оценки уверенности по ручным оценкам")
    p = sub.add_parser("lanes-robustness", help="РК2: устойчивость поиска полосы к помехам")
    p.add_argument("--name")
    sub.add_parser("smoothing", help="РК2: скользящее среднее и Калман на синтетической линии")
    return {"lanes": cmd_lanes, "review": cmd_review, "review-summary": cmd_review_summary, "confidence": cmd_confidence,
            "lanes-robustness": cmd_lanes_robustness, "smoothing": cmd_smoothing}
