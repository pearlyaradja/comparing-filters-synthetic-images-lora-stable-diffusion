"""
Upload Pearlyaradja Lung Lab ke Hugging Face: 2 repo model + 1 Space.

Tidak ada training di sini. Skrip hanya MENGUNGGAH file yang sudah ada:
  webapp/build/hf/HistoPearl-Diffusion     (dibuat prepare_assets.py)
  webapp/build/hf/HistoPearl-Filter   (dibuat prepare_assets.py)
  Space = webapp/build/site (dibuat build_static.py) + space/README.md. Space STATIS (gratis):
          Docker Space butuh langganan PRO, jadi server.py/core.py/Dockerfile tidak diunggah.

Langkah (dijalankan sendiri oleh pemilik akun, BUKAN otomatis):
  1. Buat akun di huggingface.co, lalu buat token "Write" (Settings > Access Tokens).
  2. venv\\Scripts\\hf auth login          (tempel token di terminal sendiri)
  3. venv\\Scripts\\python webapp/deploy_hf.py               # cek saja (dry run), tidak mengunggah
  4. venv\\Scripts\\python webapp/deploy_hf.py --push        # unggah sungguhan

Default: repo PUBLIC (situs ini memang untuk umum). Pakai --private kalau mau dicek dulu.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF_BUILD = HERE / "build" / "hf"
CARDS = HERE / "hf_cards"
SPACE_DIR = HERE / "space"
SITE = HERE / "build" / "site"
MODELS = ["HistoPearl-Diffusion", "HistoPearl-Filter"]
SPACE_NAME = "Pearlyaradja-Lung-Lab"
# File yang tidak boleh ikut ke Space (cache Python, dsb.).
SPACE_IGNORE = ["**/__pycache__/**", "**/*.pyc"]


def size(p):
    files = [f for f in Path(p).rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    return len(files), sum(f.stat().st_size for f in files) / 2**20


def card(name, user):
    # Model card ditulis dengan {HF_USER}; diganti username asli saat upload.
    return (CARDS / f"{name}.md").read_text(encoding="utf-8").replace("{HF_USER}", user)


def check():
    """Pastikan semua file yang mau diunggah ada, sebelum menyentuh internet."""
    ok = True
    for name in MODELS:
        d = HF_BUILD / name
        if not d.exists():
            print(f"[X] {d} belum ada -> jalankan webapp/prepare_assets.py dulu"); ok = False; continue
        n, mb = size(d)
        print(f"[OK] model {name}: {n} file, {mb:.0f} MB")
        if not (CARDS / f"{name}.md").exists():
            print(f"[X] model card {name}.md tidak ada"); ok = False
    if not (SITE / "index.html").exists():
        print("[X] build/site belum ada -> jalankan webapp/build_static.py dulu"); return False
    n, mb = size(SITE)
    print(f"[OK] Space statis: build/site ({n} file, {mb:.0f} MB)")
    return ok


def push(private):
    from huggingface_hub import HfApi
    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        sys.exit("Belum login. Jalankan dulu: venv\\Scripts\\hf auth login")
    print(f"Login sebagai: {user}  (repo {'PRIVATE' if private else 'PUBLIC'})")

    for name in MODELS:
        rid = f"{user}/{name}"
        api.create_repo(rid, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(repo_id=rid, folder_path=HF_BUILD / name, repo_type="model",
                          commit_message="Upload weights")
        api.upload_file(path_or_fileobj=card(name, user).encode("utf-8"), path_in_repo="README.md",
                        repo_id=rid, repo_type="model", commit_message="Model card")
        if name == "HistoPearl-Filter":  # kode skor lengkap yang dirujuk model card
            api.upload_file(path_or_fileobj=HERE / "core.py", path_in_repo="core.py",
                            repo_id=rid, repo_type="model", commit_message="Scoring code")
        print(f"[OK] https://huggingface.co/{rid}")

    sid = f"{user}/{SPACE_NAME}"
    api.create_repo(sid, repo_type="space", space_sdk="static", private=private, exist_ok=True)
    api.upload_folder(repo_id=sid, folder_path=SITE, repo_type="space",
                      ignore_patterns=SPACE_IGNORE, commit_message="Upload site")
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8").replace("{HF_USER}", user)
    api.upload_file(path_or_fileobj=readme.encode("utf-8"), path_in_repo="README.md",
                    repo_id=sid, repo_type="space", commit_message="Space card")
    print(f"[OK] https://huggingface.co/spaces/{sid}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true", help="unggah sungguhan (default: cek saja)")
    ap.add_argument("--private", action="store_true", help="buat repo private")
    a = ap.parse_args()
    if not check():
        sys.exit(1)
    if a.push:
        push(a.private)
    else:
        print("\nDry run selesai, tidak ada yang diunggah. Tambah --push untuk mengunggah.")
