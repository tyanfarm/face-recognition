# Face Recognition Eval

Browser demo for enrolling faces and measuring face recognition accuracy (SCRFD-10G detection + AdaFace IR-101, ONNX).
Details on the flow, API and evaluation are in [FLOW.md](FLOW.md) (Vietnamese).

## Requirements

- Python 3.10
- [uv](https://docs.astral.sh/uv/)
- curl
- Node 18+ (`npm pack` in `scripts/fetch_vendor.sh`, and the JS tests)
- NVIDIA GPU optional: without one, onnxruntime falls back to CPU.
  CUDA 12 and cuDNN 9 come from pip (`onnxruntime-gpu[cuda,cudnn]`) into `.venv`, so only the NVIDIA driver is needed on the host.

## Install

```bash
uv sync --group dev                                     # creates .venv; runtime + test dependencies
bash scripts/fetch_models.sh                            # models/det_10g.onnx + tests/assets/t1.jpg
uv run --group export python scripts/export_adaface.py  # exports models/adaface_ir101_wf12m.onnx (~260 MB)
bash scripts/fetch_vendor.sh                            # Chart.js → static/vendor/
```

Copy `.env.example` to `.env` and fill it in:

```bash
FACE_API_KEY=...         # python -c 'import secrets; print(secrets.token_urlsafe(32))'
FACE_ADMIN_USER=...      # login for the demo pages
FACE_ADMIN_PASSWORD=...
```

## Run

```bash
uv run uvicorn app.main:app --port 8000
```

Open http://localhost:8000 and log in with the admin account.
Browsers only allow the camera on `localhost` or HTTPS; to serve other machines, add
`--host 0.0.0.0 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem`.

## Deploy (systemd)

A sample unit file and deploy steps are in [FLOW.md](FLOW.md#deploy-bằng-systemd).
After `git pull`, run `uv sync` and restart the service (it runs `.venv/bin/uvicorn` directly).
