"""
Server web Pearlyaradja Lung Lab (FastAPI + halaman statis buatan sendiri).

  venv\\Scripts\\python webapp/server.py        -> http://localhost:7860

Halaman galeri, kuis, dan hasil memakai file statis di webapp/static/data
(dibuat prepare_assets.py). Hanya /api/generate yang memakai GPU.
Port 7860 = port bawaan Hugging Face Spaces, jadi file ini bisa dipakai apa adanya.
"""
import base64
import io
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import core

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Pearlyaradja Lung Lab")
engine = core.Engine()


def b64(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


class GenReq(BaseModel):
    fold: int = Field(0, ge=0, le=4)
    cls: str = Field("adc", pattern="^(adc|scc)$")
    mag: str = Field("20x", pattern="^(20x|40x)$")
    seed: int = Field(1000000, ge=0, le=2**31 - 1)
    cfg: float = Field(4.5, ge=1.0, le=12.0)
    steps: int = Field(25, ge=8, le=40)


@app.get("/api/status")
def status():
    return {"device": engine.device.type,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "loaded": engine.pipe is not None}


@app.post("/api/generate")
async def generate(r: GenReq):
    def work():
        # Kunci: hanya satu proses generate pada satu waktu (VRAM terbatas).
        with engine.lock:
            t0 = time.time()
            img, snaps = engine.generate(r.fold, r.cls, r.mag, r.seed, r.cfg, r.steps)
            t1 = time.time()
            sc = engine.score(img, r.fold, r.cls)
            t2 = time.time()
        return {"image": b64(img), "snaps": [{"step": s, "image": b64(im, "JPEG")} for s, im in snaps],
                "scores": sc, "steps": r.steps,
                "time": {"generate": round(t1 - t0, 1), "filter": round(t2 - t1, 1)}}
    try:
        return await run_in_threadpool(work)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise HTTPException(503, "GPU kehabisan memori, coba lagi sebentar lagi.")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/profil")
def profil():
    return FileResponse(STATIC / "profil.html")


if __name__ == "__main__":
    # Lokal: hanya laptop sendiri (127.0.0.1). Di Space, Dockerfile memberi HOST=0.0.0.0.
    import os
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 7860)))
