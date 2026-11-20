# DistanceID demo

Plain HTML, CSS and JavaScript, plus one local Python server. All demo files stay in this folder. The server imports the existing course model and alignment code without changing them.

## Start it

Use **Python 3.12 and your existing course environment** with PyTorch, torchvision, NumPy and Pillow installed. Then add the detector dependency:

```bash
python -m pip install -r demo/requirements.txt
```

If that environment uses uv without pip, use `uv pip install --python /path/to/your/python -r demo/requirements.txt` instead. Install one OpenCV wheel variant in that environment; the demo uses the headless variant and does not open native windows.

Download the small face detector (already downloaded in this working copy):

```bash
python demo/server.py --download-detector
```

Place your **Dev-selected adapted `best.pt`** at:

```text
demo/models/best.pt
```

Then run from the project root:

```bash
python demo/server.py
```

Open **http://localhost:8000**. Stop with **Ctrl+C** in the server terminal. This replaces the old `python -m http.server` command; stop that server first if port 8000 is occupied.

For a background instance, find it with `pgrep -af '^[^ ]*python[^ ]* .*demo/server.py'`, then use `kill PID` with that server's listed PID.

For a checkpoint elsewhere:

```bash
python demo/server.py --checkpoint /path/to/best.pt --device cuda:0
```

`--device auto` (the default) uses CUDA when available, otherwise CPU. `--device cpu` works for slower inference. `--port 8001` uses another port. Model inference is FP32, and the model stays loaded between requests.

The page and camera capture work even without a checkpoint or PyTorch. The page reports what is missing. It polls every five seconds and loads a checkpoint when the expected file appears. Finish copying the file before loading it, ideally by copying to another filename and renaming it to `best.pt`. Restart the server after installing dependencies, fixing a load error, or changing an already loaded model.

Use `best.pt` for an adapted backbone, or a pretrained `model.pt`. A classifier-only `warmup.pt` is not an adapted recognition model. The checkpoint has about 464 million parameters, so allow time and memory to load it. The public TinyFace download is the baseline, not your SCface-adapted model.

For a separate CPU environment on Linux/Windows, without touching the project's environment:

```bash
python3.12 -m venv demo/.venv
source demo/.venv/bin/activate
python -m pip install -r requirements.txt -r demo/requirements.txt
python demo/server.py
```

On Windows activate with `demo\.venv\Scripts\Activate.ps1`. For the measured GPU behavior, use the existing CUDA training environment instead of this CPU setup.

## Use the website

1. **Add an identity:** give it a name and upload a reference photo containing exactly one visible face. When online, the server detects, aligns and embeds it immediately. Offline references are enrolled automatically on the first match after connection.
2. **Add a probe:** upload/drop an image or choose **Take a photo**. Capturing selects the photo as the probe and releases the camera.
3. **Find match:** see real face boxes, cosine scores, aligned face thumbnails and up to five ranked candidates per face.
4. **Live camera:** enable the camera, then choose **Start recognition**. Requests run sequentially with a half-second pause after each response. The video remains live; boxes reflect the last analyzed frame, with processing latency. Pause recognition or stop the camera at any time.

Raw photos use YuNet eyes, nose and the midpoint of the mouth corners, followed by the project's four-point similarity fit and single Pillow warp to 120 × 120. RGB normalization is `pixel / 127.5 - 1`; FaceMoE produces a normalized 512-dimensional embedding.

For **prepared SCface crops**, check **Already aligned 120 × 120** separately for the gallery reference and probe. This bypasses detection and re-alignment and requires the exact input size. Raw dataset images need automatic detection because this website does not read SCface's annotation files. Measured course results used supplied annotation landmarks, so automatic detection is an additional source of variation.

Large uploads are reduced to a maximum dimension of 1600 pixels in the browser; smaller uploads are not recompressed. Live recognition sends frames up to 960 pixels wide. Detection uses images with a maximum dimension of 960, while alignment samples from the uploaded image. Up to eight faces per probe are processed, largest first.

## Unknown-person filter

With the filter **off**, results are nearest gallery candidates. The model does not claim that every face is known.

Enable **Flag unrecognized faces** to compare the top cosine score with the entered threshold. Scores below it show **Unrecognized person / Review required**; scores at or above it show **Recognized**. The initial `0.45` is an **uncalibrated demo value**, not a validated FaceMoE threshold. Check separate known/unknown examples before choosing a value for the recording. Changing the threshold does not retrain the model. Cosine scores are not confidence percentages.

## Files and local data

- `server.py`: static assets, model loading, detection, alignment, embedding and comparison.
- `app.js`: gallery state, uploads, camera, API calls and results.
- `index.html`, `style.css`, `icon.svg`: the interface.
- `models/`: detector, license and your checkpoint; model binaries are ignored by Git.

Photos are sent only to this local server for processing and are not written to disk. Embeddings and reference photos stay in the browser's memory; refreshing clears the gallery. A model fingerprint prevents matching gallery embeddings from a different checkpoint. The server binds only to `127.0.0.1`, serves only website assets and does not expose checkpoint downloads. Google Fonts is the only external browser request, with system font fallbacks.

The research statistics on the page are the saved SCface experiment, not measurements of your own photos or current camera. Request timings cover server processing and model inference separately, excluding browser/network time. Gallery ties in this demo preserve enrollment order; the course evaluation separately uses ascending subject ID.

## Detector source

[OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) supplies detection and five landmarks; [FaceDetectorYN documents their order](https://docs.opencv.org/4.x/df/d20/classcv_1_1FaceDetectorYN.html). Recognition uses the course's FaceMoE, not OpenCV's SFace recognizer.

The downloader pins OpenCV's model mirror revision `d4938dfc9d4ec5d098bfa33e98b3f3345a236586`, verifies SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, and saves its MIT license in `models/YUNET_LICENSE.txt`.
