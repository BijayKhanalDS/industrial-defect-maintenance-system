# Visual Anomaly Inspector

Find defects in product images without ever showing the model a defect.

This project implements **PatchCore** ([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)) from the paper and wraps it in a command-line tool, a REST API and a small web page. You train it on photos of good parts only. It then flags new images that contain anything unusual and draws a heatmap showing where.

Tested on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) industrial inspection benchmark (15 object and texture categories).

## How it works

1. **Features.** A frozen, ImageNet-pretrained WideResNet-50 turns each image into a grid of patch descriptors (from `layer2` + `layer3`, each smoothed over a 3×3 neighbourhood).
2. **Memory bank.** Patch descriptors from all training images are reduced to a representative 10% subset with **greedy coreset sampling**, as in the paper.
3. **Scoring.** Each patch of a new image is compared to its nearest neighbour in the memory bank. The distances form the anomaly map (upsampled and Gaussian-smoothed). The largest distance is the image score.
4. **Decision threshold.** 10% of the good training images are held out and never enter the memory bank. The threshold is set to *mean + 3 × std* of their scores, so no test labels are used to choose it.

A longer walkthrough, with the reasoning behind each choice, is in [docs/how-it-works.md](docs/how-it-works.md).

## Quick start

```bash
pip install -e ".[dev]"

# 1. Download MVTec AD and extract it so that data/mvtec/bottle/train/good/... exists
# 2. Train one category (or --all)
inspector train --data-root data/mvtec --category bottle

# 3. Measure it on the test split
inspector evaluate --data-root data/mvtec --category bottle

# 4. Inspect a single image
inspector predict path/to/image.png --model models/bottle.pt --save-overlay overlay.png

# 5. Start the web app at http://127.0.0.1:8000 (API docs at /docs)
inspector serve
```

With Docker, after training:

```bash
docker build -t anomaly-inspector .
docker run -p 8000:8000 -v "$PWD/models:/models" anomaly-inspector
```

## Results

<!-- Run `inspector evaluate --data-root data/mvtec --all` and paste results/results.md here. -->

_Results will be added after running the full evaluation._ No local GPU? [`notebooks/run_mvtec_benchmark.ipynb`](notebooks/run_mvtec_benchmark.ipynb) runs the full benchmark on a free Kaggle or Colab GPU.

Metrics reported per category:

- **Image AUROC**: how well scores separate good from defective images, independent of any threshold.
- **Pixel AUROC**: how well the heatmap matches the ground-truth defect masks, computed over all test pixels together.
- **Precision / recall / F1**: at the threshold chosen from held-out good images. The F1 at the best possible threshold is also saved in `results.json`, but only for reference, because choosing it uses test labels.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Status and number of trained models |
| GET | `/api/models` | Trained categories, thresholds, memory bank sizes |
| POST | `/api/inspect/{category}` | Upload an image (≤ 10 MB) and get the verdict, score, flagged area and a heatmap PNG |

## Project layout

```
src/anomaly_inspector/
  config.py       model settings, saved with every model
  data.py         MVTec folder reading and transforms
  features.py     patch features from the pretrained CNN
  patchcore.py    coreset sampling, memory bank, scoring, save/load
  pipeline.py     training and evaluation per category
  inspection.py   single-image inspection and heatmap overlay
  api.py          FastAPI service
  cli.py          `inspector` command
  web/index.html  upload page
tests/            pytest suite on synthetic images (no downloads needed)
```

## Limitations

- The image score is the maximum patch distance. The paper adds a small re-weighting step, which is left out here for simplicity.
- Greedy coreset sampling is quadratic-ish in the number of patches. Training on CPU takes minutes per category, while a GPU is much faster. Lower `--coreset-ratio` to speed it up.
- The threshold rule assumes the held-out good images are representative. With only a few of them, it can be too strict or too loose.
- There's no authentication on the API, so it's meant for local use.

## License

Code: MIT. The MVTec AD dataset is licensed separately (CC BY-NC-SA 4.0) and is not included.
