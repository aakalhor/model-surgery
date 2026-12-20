# Vendored: Kokoro-82M v0.19 model code

- Source: https://huggingface.co/hexgrad/Kokoro-82M, revision `af66a3715e` (2025-01-24; last commit before v1.0)
- Files: models.py, plbert.py, istftnet.py, kokoro.py, config.json
- License: Apache-2.0 (per the model card)
- Weights (not vendored): kokoro-v0_19.pth, sha256 prefix 3b0c392f8750; voicepack voices/af_bella.pt
- Read in full before use on 2026-12-18: no network, exec or file writes; weights loaded with torch.load(weights_only=True).
- Only change: models.py's two imports made package-relative (`from .istftnet`, `from .plbert`).
