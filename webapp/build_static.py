"""
Rakit versi web GRATIS (tanpa server) ke webapp/build/site, dari webapp/static + build/pregen.
Tampilan dan isinya sama; hanya "Make an image" yang membuka gambar yang sudah dibuat
(make_static_images.py), dan halaman mengatakan hal itu terus terang. webapp/static tidak diubah.
"""
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, PRE, OUT = HERE / "static", HERE / "build" / "pregen", HERE / "build" / "site"


def sub(s, a, b):
    assert s.count(a) == 1, f"teks ditemukan {s.count(a)}x: {a[:70]}"  # gagal keras kalau halaman berubah
    return s.replace(a, b)


def relative(s):
    """Alamat relatif, supaya jalan di folder/host mana pun."""
    s = s.replace("/static/", "static/").replace('href="/profil"', 'href="profil.html"')
    return s.replace('href="/#', 'href="index.html#').replace('href="/"', 'href="index.html"')


def honest(s):
    """Di versi ini gambar dibuka, bukan dibuat saat itu juga, jadi ajakannya ikut diganti."""
    for a, b in [("Make an image", "Open an image"), ("Make an AI image", "Open an AI image"),
                 ("Make AI microscope images", "Open AI-made microscope images"),
                 ("Make AI lung cancer histopathology images", "Open AI-made lung cancer histopathology images"),
                 ("Which cancer should the AI make?", "Which cancer do you want to see?"),
                 ("About 10 seconds later you get the image and its check results.",
                  "You get an image my AI models made, with its check results.")]:
        s = s.replace(a, b)
    return s


def main():
    recs = [json.loads(p.read_text()) for p in sorted(PRE.glob("*.json"))]
    assert len(recs) == 200 or "--partial" in sys.argv, f"baru {len(recs)} dari 200 gambar; jalankan make_static_images.py dulu"
    if OUT.exists():
        shutil.rmtree(OUT)  # hanya folder hasil rakitan ini
    shutil.copytree(SRC, OUT / "static")
    made = OUT / "static" / "data" / "made"
    made.mkdir()
    for r in recs:
        for s in ["", *[f"_s{k}" for k in r["snaps"]]]:
            shutil.copy(PRE / f"{r['seed']}{s}.jpg", made)
        assert (SRC / "data" / "thumbs" / f"{r['scores']['nn_patch']}.jpg").exists()
    (OUT / "static" / "data" / "made.json").write_text(json.dumps(recs, separators=(",", ":")))

    h = honest(relative((SRC / "index.html").read_text(encoding="utf-8")))
    h = sub(h, '<script src="static/fx.js', '<script>window.LAB_STATIC = true;</script>\n<script src="static/fx.js')
    h = sub(h, "Pick a cancer type and press the button. You can leave everything else as it is.",
            "Pick a cancer type and press the button to open an image my AI models made, with its real check scores.")
    h = sub(h, '<input id="seed" type="number" value="1000000" min="0" inputmode="numeric">',
            '<input id="seed" type="number" value="1000000" readonly>')
    h = sub(h, "Every number makes its own image. Type the same one again and you get the same image back. The technical name is",
            "Every number is a different image. There are 100 per cancer type, and I didn't pick the good ones, so some fail the checks. The technical name is")
    a, b = h.index('<label class="field-label" for="cfg">'), h.index("</details>", h.index('id="steps"'))
    h = h[:a] + ('<p class="micro">Every image here uses the study\'s settings: <button type="button" class="term" data-t="guidance">guidance scale</button> 4.5 '
                 'and 25 <button type="button" class="term" data-t="steps">denoising steps</button>.</p>\n      ') + h[b:]
    h = sub(h, 'id="go">Make an ADC image', 'id="go">Show me an ADC image')
    h = sub(h, "The first image takes about a minute because the AI has to load. After that it's around 10 seconds.",
            "I made these images ahead of time on my laptop, because this free site has no GPU to run the AI.")
    (OUT / "index.html").write_text(h, encoding="utf-8")
    (OUT / "profil.html").write_text(honest(relative((SRC / "profil.html").read_text(encoding="utf-8"))), encoding="utf-8")
    for f in ("index.html", "profil.html"):
        (OUT / "static" / f).unlink()
    for f in ("app.js", "fx.js", "detector.js"):
        p = OUT / "static" / f
        p.write_text(honest(relative(p.read_text(encoding="utf-8"))), encoding="utf-8")
    p = OUT / "static" / "style.css"  # url() di CSS relatif terhadap file CSS
    p.write_text(p.read_text(encoding="utf-8").replace("url(/static/", "url("), encoding="utf-8")
    assert "Make an image" not in h and "10 seconds" not in h
    left = [f"{f.name}: {m}" for f in OUT.rglob("*") if f.suffix in {".html", ".js", ".css"}
            for m in re.findall(r"""["'(`]/(?:static|profil|#)[^"')`]*""", f.read_text(encoding="utf-8"))]
    assert not left, left
    fs = [f for f in OUT.rglob("*") if f.is_file()]
    print(f"[OK] {OUT}: {len(fs)} file, {sum(f.stat().st_size for f in fs) / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
