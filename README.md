# Traffic License Plate Detection and Recognition

This repository contains a video-based Chinese license plate detection and recognition project built with Flask, OpenCV, MTCNN, DeepSORT, and LPRNet.

## What is included

- Core source code for detection, lightweight tracking, OCR, logging, and visualization
- Config files in `configs/`
- Built-in local plate OCR and MTCNN weights required by the current pipeline
- Web demo pages in `templates/`
- Utility scripts and diagnostics in `tools/` and `scripts/`

## What is not included in the GitHub package

To keep the repository small enough for GitHub upload, these local files are intentionally excluded:

- Virtual environments such as `.venv/`
- Generated outputs under `output/`
- Large test videos under `static/images/`
- Temporary packages such as `temp_paddle/`
- Large local training assets and checkpoints not required for the current demo pipeline

If you need to run batch video testing, place your own videos in `static/images/` or pass `--input-dir` explicitly.

## Current pipeline

- Plate detection: MTCNN fallback backend
- OCR: local LPRNet backend
- Stability: lightweight plate tracking plus multi-frame OCR consensus
- Output: cleaned overlay labels and de-duplicated CSV logging

## Quick start

1. Create and activate a Python environment.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run batch processing on a video directory:

```powershell
python .\app.py --input-dir ".\static\images" --output-dir ".\output\batch"
```

4. Or start the Flask preview service:

```powershell
python .\app.py --mode serve
```

Then open `http://127.0.0.1:40/`.

## Important notes

- `configs/license_plate.yaml` currently prefers the local `lprnet` OCR backend.
- The repository may reference optional assets that are not uploaded to GitHub, especially large videos and training checkpoints.
- If you want to reproduce the same local demo effect, restore your own sample videos to `static/images/`.

## Recommended upload flow

1. Commit the cleaned source repository.
2. Add your GitHub remote.
3. Push `master` to GitHub.

If you already have a GitHub repository URL, this project is now ready for the final `git remote add` and `git push`.
