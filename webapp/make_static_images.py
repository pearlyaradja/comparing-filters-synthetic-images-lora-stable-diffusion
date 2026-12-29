"""
Buat 200 gambar siap pakai untuk versi web GRATIS (Hugging Face static Space, tanpa server).

Tidak ada training. Gambar dibuat dengan inference memakai LoRA & filter hasil training kita,
lewat server lokal (webapp/server.py harus sedang jalan), jadi kode dan hasilnya persis sama
dengan tombol "Make an image" di laptop.

Semua hasil dipakai apa adanya, termasuk yang gagal pemeriksaan: tidak ada yang dipilih-pilih.
Isi: 5 fold x 2 kelas x 2 pembesaran x 10 nomor = 200. Aman diulang (yang sudah ada dilewati).
"""
import base64, io, json, time, urllib.request
from pathlib import Path
from PIL import Image

OUT = Path(__file__).resolve().parent / "build" / "pregen"
URL = "http://127.0.0.1:7860/api/generate"


def dec(uri):
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


jobs = []
for fold in range(5):  # urut per fold supaya LoRA & classifier jarang diganti
    for ci, cls in enumerate(("adc", "scc")):
        for mi, mag in enumerate(("20x", "40x")):
            for n in range(10):
                # Nomor unik per gambar, sekaligus seed aslinya (bisa diulang di versi laptop).
                jobs.append(dict(fold=fold, cls=cls, mag=mag, seed=1000000 + ci * 100 + n * 10 + mi * 5 + fold,
                                 cfg=4.5, steps=25))
assert len({j["seed"] for j in jobs}) == 200
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
for i, j in enumerate(jobs, 1):
    meta = OUT / f"{j['seed']}.json"
    if meta.exists():
        continue
    req = urllib.request.Request(URL, json.dumps(j).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    dec(r["image"]).save(OUT / f"{j['seed']}.jpg", quality=92)
    for s in r["snaps"]:
        dec(s["image"]).resize((320, 320), Image.LANCZOS).save(OUT / f"{j['seed']}_s{s['step']}.jpg", quality=80)
    # .json ditulis paling akhir = tanda gambar ini lengkap
    meta.write_text(json.dumps(dict(j, scores=r["scores"], snaps=[s["step"] for s in r["snaps"]])))
    if i % 10 == 0:
        print(f"{i}/200  {(time.time() - t0) / 60:.1f} menit", flush=True)
recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem.isdigit()]
assert len(recs) == 200
for c in ("adc", "scc"):
    ok = [r for r in recs if r["cls"] == c and all(r["scores"][k]["pass"] for k in "abc")]
    print(c, "lolos semua:", len(ok), "/ 100")
print("SELESAI")
