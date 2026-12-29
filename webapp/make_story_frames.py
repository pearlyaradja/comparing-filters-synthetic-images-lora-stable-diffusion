"""
Frame denoising ASLI untuk cerita scroll di halaman utama. TIDAK ada training:
hanya memanggil generator yang sudah dilatih (webapp/core.py) untuk satu seed,
menyimpan gambar antara + gambar akhir + skor 3 filternya.

  venv\\Scripts\\python webapp/make_story_frames.py --fold 0 --cls adc --mag 40x --seed 1000114
Output: webapp/static/img/story/{00..NN}.jpg dan story.json
"""
import argparse
import json

import core

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--cls", default="adc")
ap.add_argument("--mag", default="40x")
ap.add_argument("--seed", type=int, default=1000114)
ap.add_argument("--frames", type=int, default=12)
a = ap.parse_args()

out = core.HERE / "static" / "img" / "story"
out.mkdir(parents=True, exist_ok=True)
eng = core.Engine()
img, snaps = eng.generate(a.fold, a.cls, a.mag, a.seed, 4.5, 25, n_snap=a.frames)
steps = []
for i, (s, im) in enumerate(snaps + [(25, img)]):
    im.convert("RGB").resize((512, 512)).save(out / f"{i:02d}.jpg", quality=82)
    steps.append(int(s))
sc = eng.score(img, a.fold, a.cls)
keep = {k: {"score": float(sc[k]["score"]), "thr": float(sc[k]["thr"]), "pass": bool(sc[k]["pass"])} for k in "abc"}
info = {"cls": a.cls, "fold": a.fold, "seed": a.seed, "steps": steps, "scores": keep}
(out / "story.json").write_text(json.dumps(info), encoding="utf-8")
print(info)
