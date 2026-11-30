# Visual Anomaly Inspector

An end-to-end visual inspection system for manufacturing. It finds defects in product photos, shows where they are with a heatmap, rates how serious they are, recommends a maintenance action, and keeps a searchable history with a dashboard and PDF reports.

The detector is **PatchCore** ([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)), implemented from the paper. It learns only from photos of good parts, so it needs no examples of defects. It is evaluated on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) industrial inspection benchmark (15 product categories).

## Features

- **Defect detection and localisation.** Each image gets an anomaly score, a pass/defect verdict and a heatmap. One model is trained per product category.
- **Knows when it isn't sure.** Scores too close to the threshold are marked *Unsure* and sent to a person instead of being decided automatically. Evaluation reports how much this lowers the automatic error rate, and at what review cost.
- **Learns from inspectors.** Inspectors record Pass or Defect for Unsure parts. Every 10 reviews, the model retunes its threshold to match them and adjusts its own review band: narrower when inspectors agree with the side of the threshold the model was leaning towards, wider when they don't. Every update is versioned and logged. A test-then-train simulation measures whether this beats a model that never learns.
- **Severity and maintenance advice.** Results are graded *none / low / medium / high*. The actions are PASS, REVIEW, HOLD or REJECT, each with concrete steps that depend on where the defect is and whether the product is a texture or an object.
- **Inspection history.** Every inspection is stored with its images, and you can filter, page through, open and delete records. SQLite by default, PostgreSQL in Docker Compose.
- **Dashboard.** Shows totals, defect rate, inspections per day, defects by severity and defect rate per product.
- **PDF reports.** A one-page report per inspection, with images, figures and recommended actions.
- **Web app.** React frontend with Inspect, History and Dashboard pages, a drag-to-compare photo/heatmap view, light and dark mode, and mobile layouts.
- **CLI and REST API.** `inspector train | evaluate | predict | serve`, with OpenAPI docs at `/docs`.
- **Evaluation.** Image AUROC, pixel AUROC, precision, recall and F1 per category.
- **Engineering.** 46 pytest tests on synthetic data (no downloads), GitHub Actions CI, and a multi-stage Docker image.

## How the detector works

1. **Features.** A frozen, ImageNet-pretrained WideResNet-50 turns each image into a 28×28 grid of patch descriptors (from `layer2` + `layer3`, each averaged over its 3×3 neighbourhood).
2. **Memory bank.** Patch descriptors from all good training images are reduced to a representative 10% with **greedy coreset sampling**, as in the paper.
3. **Scoring.** Each patch of a new image is compared with its nearest neighbour in the memory bank. These distances form the heatmap, and the largest one is the image score.
4. **Threshold.** 10% of the good training images are held out and never enter the memory bank. The threshold is *mean + 3 × std* of their scores, so no test labels are used to set it.
5. **Review band.** Scores within one standard deviation of the threshold (the same held-out spread) are *Unsure*: within normal variation of the boundary, so the model shouldn't decide alone.
6. **Feedback loop.** Inspectors' decisions on Unsure parts update the threshold and the band width (`feedback.py`). That forms a loop: the model monitors its uncertainty, defers, learns from the answer and adjusts how much it trusts itself.

The full walkthrough, with the reasons behind each choice, is in [docs/how-it-works.md](docs/how-it-works.md).

## Quick start

```bash
pip install -e ".[dev]"

# 1. Download MVTec AD and extract it so data/mvtec/bottle/train/good/... exists
# 2. Train (one category, several with repeated --category, or --all)
inspector train --data-root data/mvtec --category bottle

# 3. Evaluate on the test split -> results/results.md
inspector evaluate --data-root data/mvtec --category bottle

# 4. Does learning from inspector reviews help? (test-then-train simulation) -> results/feedback.md
inspector simulate-feedback --data-root data/mvtec --category bottle

# 5. Build the frontend once, then start the app at http://127.0.0.1:8000
cd frontend && npm install && npm run build && cd ..
inspector serve
```

For frontend development with hot reload, run `inspector serve` in one terminal and `npm run dev` in `frontend/` in another (Vite proxies `/api`).

Command-line inspection of a single image:

```bash
inspector predict part.png --model models/bottle.pt --save-overlay heatmap.png
```

### Docker Compose (app + PostgreSQL)

```bash
# after training, with models/*.pt present
POSTGRES_PASSWORD=choose-one docker compose up --build
```

## Results

<!-- Run `inspector evaluate --data-root data/mvtec --all` and paste results/results.md here.
     Then `inspector simulate-feedback --data-root data/mvtec --all` and paste results/feedback.md. -->

_Results will be added after running the full evaluation._ No local GPU? [`notebooks/run_mvtec_benchmark.ipynb`](notebooks/run_mvtec_benchmark.ipynb) runs the full benchmark on a free Kaggle or Colab GPU.

- **Image AUROC**: how well scores separate good from defective images, regardless of threshold.
- **Pixel AUROC**: how well the heatmap matches the ground-truth defect masks, computed over all test pixels together.
- **Precision / recall / F1**: at the threshold chosen from held-out good images. The best possible F1 is also saved in `results.json`, for reference only, because choosing it uses test labels.
- **Sent to review / error with and without review**: the share of test images marked *Unsure*, and the error rate on the remaining, automatically decided images compared with deciding everything automatically. `results.json` also has the full risk–coverage trade-off for review bands from 0 to 3 standard deviations wide.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Status and number of trained models |
| GET | `/api/models` | Trained categories with thresholds and review bands |
| POST | `/api/inspections` | Form fields `category` + `file` (image ≤ 10 MB). Runs and stores an inspection |
| GET | `/api/inspections` | History. `limit`, `offset`, `category`, `verdict`, `severity` |
| GET | `/api/inspections/{id}` | One inspection |
| GET | `/api/inspections/{id}/image` · `/overlay` | Stored photo and heatmap |
| GET | `/api/inspections/{id}/report` | PDF report |
| DELETE | `/api/inspections/{id}` | Delete an inspection and its images |
| POST | `/api/inspections/{id}/review` | `{"label": "OK" \| "DEFECT"}`: record the inspector's decision; may trigger a model update |
| GET | `/api/models/{category}/history` | Log of the model's updates from reviews |
| POST | `/api/models/{category}/recalibrate` | Update the model from all reviews now |
| GET | `/api/stats?days=14` | Dashboard figures |

## Project layout

```
src/anomaly_inspector/
  config.py       model settings, saved inside every model file
  data.py         MVTec folder reading and transforms
  features.py     patch features from the pretrained CNN
  patchcore.py    coreset sampling, memory bank, scoring, save/load
  pipeline.py     training and evaluation per category
  inspection.py   single-image inspection and heatmap overlay
  assessment.py   severity levels, defect location, maintenance advice
  feedback.py     learning from reviews: recalibration and the test-then-train simulation
  storage.py      inspection history (SQLAlchemy) and stored images
  report.py       PDF report
  api.py          FastAPI app
  cli.py          `inspector` command
frontend/         React + Vite web app
notebooks/        benchmark notebook for Kaggle/Colab
tests/            pytest suite on synthetic images
```

## Limitations

- The image score is the maximum patch distance. The paper adds a small re-weighting step, which is left out here.
- Severity bands and maintenance steps are hand-written rules, a readable starting point that a real plant would tune.
- Greedy coreset sampling is slow on CPU for large categories. Use a GPU or lower `--coreset-ratio`.
- The threshold assumes the held-out good images are representative.
- There's no authentication and no rate limiting, so this is meant for local use.

## License

Code: MIT. The MVTec AD dataset is licensed separately (CC BY-NC-SA 4.0) and is not included.
