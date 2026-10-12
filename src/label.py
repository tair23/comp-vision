"""Простая ручная разметка кадров (эталонные маски для оценки качества).

Сначала вытащить кадры:
  python src/evaluate.py extract --video data/shadow.mp4 --every 40 --count 10
Потом размечать:
  python src/label.py --name shadow

Управление:
  ЛКМ            — добавить точку полигона (обводи линию разметки по контуру)
  ПКМ или Enter  — замкнуть полигон и закрасить его
  z              — отменить последнюю точку (или последний полигон)
  c              — очистить весь кадр
  пробел         — сохранить маску и перейти к следующему кадру
  q              — выйти (текущий кадр не сохраняется)

Маски сохраняются в annotations/<name>/masks/ с тем же именем, что и кадр.
Кадр без разметки тоже можно сохранить (пустая маска) — это честный пример.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ANN_DIR = ROOT / "annotations"
WINDOW = "label: LMB point | RMB/Enter close | z undo | c clear | space save+next | q quit"


class Labeler:
    def __init__(self, image, mask, scale):
        self.image = image
        self.base = mask.copy()          # уже сохранённая разметка (если была)
        self.polygons = []               # закрытые полигоны в этой сессии
        self.points = []                 # текущий незамкнутый полигон
        self.scale = scale               # коэффициент увеличения окна

    def on_mouse(self, event, x, y, flags, param):
        px, py = int(x / self.scale), int(y / self.scale)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((px, py))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.close_polygon()

    def close_polygon(self):
        if len(self.points) >= 3:
            self.polygons.append(np.array(self.points, dtype=np.int32))
        self.points = []

    def undo(self):
        if self.points:
            self.points.pop()
        elif self.polygons:
            self.polygons.pop()

    def clear(self):
        self.points, self.polygons = [], []
        self.base[:] = 0

    def mask(self):
        m = self.base.copy()
        if self.polygons:
            cv2.fillPoly(m, self.polygons, 255)
        return m

    def render(self):
        view = self.image.copy()
        m = self.mask()
        green = np.zeros_like(view)
        green[:] = (0, 255, 0)
        blended = cv2.addWeighted(view, 0.5, green, 0.5, 0)
        view[m > 0] = blended[m > 0]
        if self.points:
            pts = np.array(self.points, dtype=np.int32)
            cv2.polylines(view, [pts], False, (0, 0, 255), 1, cv2.LINE_AA)
            for p in self.points:
                cv2.circle(view, p, 2, (0, 0, 255), -1)
        if self.scale != 1:
            view = cv2.resize(view, None, fx=self.scale, fy=self.scale,
                              interpolation=cv2.INTER_NEAREST)
        return view


def main():
    ap = argparse.ArgumentParser(description="Ручная разметка кадров")
    ap.add_argument("--name", required=True, help="папка в annotations/, например shadow")
    ap.add_argument("--redo", action="store_true", help="показать и уже размеченные кадры")
    args = ap.parse_args()

    img_dir = ANN_DIR / args.name / "images"
    mask_dir = ANN_DIR / args.name / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not images:
        raise SystemExit(f"Нет кадров в {img_dir}. Сначала: python src/evaluate.py extract ...")

    todo = [p for p in images if args.redo or not (mask_dir / f"{p.stem}.png").exists()]
    if not todo:
        print("Все кадры уже размечены. Чтобы переделать: --redo")
        return

    cv2.namedWindow(WINDOW)
    for i, path in enumerate(todo, 1):
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        mask_path = mask_dir / f"{path.stem}.png"
        existing = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
        mask = existing if existing is not None else np.zeros((h, w), np.uint8)
        scale = 2 if w < 600 else 1      # маленькие кадры увеличиваем для точности
        labeler = Labeler(image, mask, scale)
        cv2.setMouseCallback(WINDOW, labeler.on_mouse)
        print(f"[{i}/{len(todo)}] {path.name}")

        while True:
            cv2.imshow(WINDOW, labeler.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):                  # Enter
                labeler.close_polygon()
            elif key == ord("z"):
                labeler.undo()
            elif key == ord("c"):
                labeler.clear()
            elif key == ord(" "):
                labeler.close_polygon()
                cv2.imwrite(str(mask_path), labeler.mask())
                break
            elif key == ord("q"):
                cv2.destroyAllWindows()
                print("Выход. Сохранённые маски остались в", mask_dir)
                return

    cv2.destroyAllWindows()
    print(f"Готово, маски в {mask_dir}")


if __name__ == "__main__":
    main()
