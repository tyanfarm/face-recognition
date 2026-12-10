"""Export AdaFace IR-101 WebFace12M (HF minchul/cvlface_adaface_ir101_webface12m) sang ONNX.

Chạy: uv run --group export python scripts/export_adaface.py
Kiểm tra sai khác PyTorch ↔ onnxruntime(CPU) < 1e-4, nếu không thoát mã 1.
"""
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel

ROOT = Path(__file__).resolve().parent.parent
REPO = "minchul/cvlface_adaface_ir101_webface12m"
LOCAL = ROOT / "models" / "hf_adaface_ir101_wf12m"
OUT = ROOT / "models" / "adaface_ir101_wf12m.onnx"
TOL = 1e-4


def load_model(path: Path):
    cwd = os.getcwd()
    os.chdir(path)
    sys.path.insert(0, str(path))
    try:
        model = AutoModel.from_pretrained(str(path), trust_remote_code=True)
    finally:
        os.chdir(cwd)
        sys.path.pop(0)
    return model.eval()


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        out = self.m(x)
        return out[0] if isinstance(out, (tuple, list)) else out


def main() -> None:
    snapshot_download(REPO, local_dir=str(LOCAL))
    model = Wrapper(load_model(LOCAL)).eval()
    x = torch.randn(4, 3, 112, 112)
    with torch.no_grad():
        ref = model(x).numpy()
    print("torch output:", ref.shape, "norms:", np.linalg.norm(ref, axis=1))

    torch.onnx.export(
        model, (x,), str(OUT), opset_version=17,
        input_names=["input"], output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        dynamo=False,
    )
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    print(f"max diff = {diff:.3e}; file = {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")
    if diff >= TOL:
        print("FAIL: sai khác vượt ngưỡng", TOL)
        sys.exit(1)


if __name__ == "__main__":
    main()
