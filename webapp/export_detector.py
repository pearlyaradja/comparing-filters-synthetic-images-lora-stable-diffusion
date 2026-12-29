"""Ubah 5 pendeteksi AI v3 (m0-m4) 5 HistoPearl-Filter (t0-t4, ADC/SCC, seed pertama tiap fold) dan 5 penebak versi 2 (u0-u4, 08j) ke ONNX untuk browser pengunjung (tanpa server, tanpa training).
Bobot disimpan 8-bit per kanal (hitungannya tetap float32) supaya unduhan 4x lebih kecil.
Butuh onnx + onnxruntime: PYTHONPATH=<folder alat> python webapp/export_detector.py"""
import importlib.util
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("det", ROOT / "src/08a_train_ai_detector.py")
det = importlib.util.module_from_spec(s); s.loader.exec_module(det)
OUT = ROOT / "webapp/static/detector"


class Web(torch.nn.Module):
    """Masukan 0..1 RGB; keluaran peluang kelas 1 (m: buatan AI, t dan u: SCC)."""
    def __init__(self, m):
        super().__init__(); self.m = m
        self.register_buffer("mean", det.clf4a.MEAN.view(1, 3, 1, 1)); self.register_buffer("std", det.clf4a.STD.view(1, 3, 1, 1))

    def forward(self, x):
        return torch.softmax(self.m((x - self.mean) / self.std), 1)[:, 1]


def shrink_weights(p):
    g = onnx.load(p); new, extra = [], []
    for t in g.graph.initializer:
        w = numpy_helper.to_array(t)
        if w.dtype != np.float32 or w.ndim < 2 or w.size < 1000:
            new.append(t); continue
        ax = tuple(range(1, w.ndim)); sc = np.maximum(np.abs(w).max(ax) / 127, 1e-12).astype(np.float32)
        q = np.clip(np.round(w / sc.reshape(-1, *[1] * (w.ndim - 1))), -127, 127).astype(np.int8)
        new += [numpy_helper.from_array(q, t.name + "_q"), numpy_helper.from_array(sc, t.name + "_s"),
                numpy_helper.from_array(np.zeros(len(sc), np.int8), t.name + "_z")]
        extra.append(helper.make_node("DequantizeLinear", [t.name + "_q", t.name + "_s", t.name + "_z"], [t.name], axis=0))
    del g.graph.initializer[:]; g.graph.initializer.extend(new)
    nodes = extra + list(g.graph.node); del g.graph.node[:]; g.graph.node.extend(nodes)
    onnx.checker.check_model(g); onnx.save(g, p)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, src in [(f"{c}{k}", f"outputs/{d}/best.safetensors".format(k=k)) for c, d in (("m", "ai_detector/fold{k}_v3"), ("t", "filter_clf/fold{k}_v3"), ("u", "type_v2/fold{k}")) for k in range(5)]:
        p = OUT / f"{name}.onnx"
        if p.exists():
            continue
        m = det.clf4a.build_model().eval(); m.load_state_dict(load_file(ROOT / src))
        torch.onnx.export(Web(m).eval(), torch.rand(1, 3, 512, 512), str(p), input_names=["x"], output_names=["p"],
                          opset_version=17, dynamic_axes={"x": {0: "n"}, "p": {0: "n"}}, dynamo=False)
        a = p.stat().st_size; shrink_weights(p); print(p.name, f"{a / 2**20:.1f} -> {p.stat().st_size / 2**20:.1f} MB")
