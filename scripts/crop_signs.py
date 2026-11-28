"""Cut the RSL alphabet chart into frontend/public/signs/<letter>.png.

The chart (one image, 33 line drawings in three rows of eleven) was supplied by
Ruslan; its original source is not recorded yet -- see docs/alphabet.md. Rows
are split into drawings at the widest gap in the ink that still yields the
right count, each is centred on a white square and shrunk to 240 px.

Usage: python scripts/crop_signs.py   (edit SRC to point at the chart image)
"""
import cv2, numpy as np, sys, pathlib
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:/Users/Jonathan/AppData/Local/Temp/claude/ac8105ebe1c0f6ff/c65978ac-1409-470d-b713-bcce70c44a51/images/1.png"
OUT = r"D:/Codes/sign_learning/frontend/public/signs"
ROWS = ["АБВГДЕЁЖЗИЙ", "КЛМНОПРСТУФ", "ХЦЧШЩЪЫЬЭЮЯ"]
im = cv2.imread(SRC); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
ink = (g < 140).astype(np.uint8)

def runs(profile, min_gap):
    """Spans of ink separated by gaps of at least min_gap empty lines."""
    idx = np.flatnonzero(profile > 0); spans = []; start = prev = idx[0]
    for i in idx[1:]:
        if i - prev > min_gap: spans.append((start, prev)); start = i
        prev = i
    spans.append((start, prev)); return spans

# rows alternate: a hand band, then a letter-label band
bands = runs(ink.sum(axis=1), 6)
hand_bands = [bands[0], bands[2], bands[4]]
PAD = 8
count = 0
for letters, (top, bottom) in zip(ROWS, hand_bands):
    strip = ink[top : bottom + 1]
    found = {gap: len(runs(strip.sum(axis=0), gap)) for gap in range(2, 30)}
    print(letters, "columns by gap:", found)
    # The widest gap that still separates every letter: least likely to split
    # one drawing (a dotted arrow) in two.
    gaps = [gap for gap, n in found.items() if n == len(letters)]
    assert gaps, "no gap splits this row into the right number of drawings"
    cols = runs(strip.sum(axis=0), max(gaps))
    assert len(cols) == len(letters), "segmentation does not match the letter count"
    for letter, (left, right) in zip(letters, cols):
        # Own vertical extent too, so every picture is tight around its hand.
        sub = ink[top : bottom + 1, left : right + 1]
        ys = np.flatnonzero(sub.sum(axis=1)); y0, y1 = top + ys[0], top + ys[-1]
        crop = im[max(0, y0 - PAD) : y1 + PAD + 1, max(0, left - PAD) : right + PAD + 1]
        # Square white canvas, so the page can show every sign at one size.
        side = max(crop.shape[:2])
        canvas = np.full((side, side, 3), 255, np.uint8)
        h, w = crop.shape[:2]
        canvas[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = crop
        canvas = cv2.resize(canvas, (240, 240), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", canvas); assert ok
        pathlib.Path(OUT, f"{letter}.png").write_bytes(buf.tobytes())
        count += 1
print("wrote", count)
