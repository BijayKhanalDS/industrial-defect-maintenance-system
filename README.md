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
- **Engineering.** 50 pytest tests on synthetic data (no downloads), GitHub Actions CI, and a multi-stage Docker image.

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

Full run on all 15 MVTec AD categories (Kaggle, GPU T4 ×2, WideResNet-50, 10% coreset; 17 minutes including training, evaluation and the feedback simulation):

| Category | Image AUROC | Pixel AUROC | Precision | Recall | F1 | Sent to review | Error (no review) | Error (automatic) |
|---|---|---|---|---|---|---|---|---|
| bottle | 1.000 | 0.984 | 1.000 | 1.000 | 1.000 | 0.0% | 0.0% | 0.0% |
| cable | 0.994 | 0.982 | 0.988 | 0.859 | 0.919 | 12.7% | 9.3% | 3.8% |
| capsule | 0.982 | 0.987 | 1.000 | 0.661 | 0.796 | 30.3% | 28.0% | 14.1% |
| carpet | 0.988 | 0.987 | 0.906 | 0.978 | 0.941 | 2.6% | 9.4% | 7.9% |
| grid | 0.984 | 0.975 | 0.982 | 0.965 | 0.973 | 3.8% | 3.8% | 2.7% |
| hazelnut | 1.000 | 0.985 | 1.000 | 1.000 | 1.000 | 2.7% | 0.0% | 0.0% |
| leather | 1.000 | 0.990 | 0.968 | 1.000 | 0.984 | 3.2% | 2.4% | 0.8% |
| metal_nut | 0.998 | 0.984 | 0.989 | 0.978 | 0.984 | 6.1% | 2.6% | 0.0% |
| pill | 0.957 | 0.978 | 1.000 | 0.518 | 0.682 | 31.1% | 40.7% | 33.9% |
| screw | 0.970 | 0.990 | 0.988 | 0.672 | 0.800 | 28.1% | 25.0% | 15.7% |
| tile | 0.990 | 0.952 | 0.988 | 0.976 | 0.982 | 3.4% | 2.6% | 1.8% |
| toothbrush | 1.000 | 0.986 | 1.000 | 0.900 | 0.947 | 9.5% | 7.1% | 2.6% |
| transistor | 1.000 | 0.972 | 0.930 | 1.000 | 0.964 | 9.0% | 3.0% | 0.0% |
| wood | 0.989 | 0.937 | 0.894 | 0.983 | 0.937 | 6.3% | 10.1% | 6.8% |
| zipper | 0.992 | 0.980 | 0.992 | 0.983 | 0.987 | 2.6% | 2.0% | 2.0% |
| **mean** | **0.990** | **0.978** | 0.975 | 0.898 | 0.926 | 10.1% | 9.7% | 6.1% |

**Reading it.** Ranking quality (AUROC) is close to the PatchCore paper's reported averages (0.991 image, 0.981 pixel). Recall is the weak spot on pill, capsule and screw: their defects are small and subtle, and the threshold (set from good images only, without test labels) is conservative there. Those are also the categories where the review band does the most: it sends about 30% of their parts to an inspector and roughly halves the error on the rest.

**Learning from inspector reviews** (test-then-train simulation, mean of 5 random stream orders; the model updates after every 10 reviews):

| Category | Updates | Sent to review (fixed → learning) | Automatic error (fixed → learning) | Error in last quarter of the stream |
|---|---|---|---|---|
| pill | 3.4 | 31.1% → 23.7% | 33.9% → 14.2% | 39.1% → 9.9% |
| screw | 3.2 | 28.1% → 22.2% | 15.7% → 7.3% | 14.7% → 2.9% |
| capsule | 2.4 | 30.3% → 21.5% | 14.1% → 7.3% | 11.4% → 3.5% |
| cable | 1.4 | 12.7% → 12.4% | 3.8% → 3.0% | 5.1% → 2.4% |
| other 11 categories | 0 | unchanged | unchanged | unchanged |

Where the fixed model struggles, learning from reviews cut its automatic error by roughly half **while sending fewer parts to review**, and the gain grows over the stream. In the other 11 categories too few parts were uncertain to reach 10 reviews, so the model correctly left its settings alone. Caveats: test sets are small (pill has 167 images), and the true labels stand in for an inspector, so a real inspector's mistakes would reduce the gain.

**Meta-learning: learning how to learn from reviews.** The feedback loop above runs on hand-set settings: how wide the review band starts, how many reviews to collect before an update, and how much to narrow or widen the band. A new product line depends on those settings to become trustworthy quickly. `inspector meta-learn` treats each of the 15 categories as one task and **learns the settings from the other 14** (leave-one-category-out, 300 random candidate settings). It then runs the feedback loop with them on the held-out category, using stream orders not seen during selection. The cost is 1 for a wrong automatic decision plus a review cost for each part sent to a person:

| Review cost (× a wrong decision) | No learning | Hand-set loop | **Meta-learned loop** | Oracle (tuned on the held-out category) | Meta-learned vs hand-set |
|---|---|---|---|---|---|
| 0.1 | 5.8 (5.7) | 4.2 (5.5) | **2.8 (3.2)** | 2.3 (2.5) | better on 9, worse on 5 |
| 0.2 | 6.8 (6.7) | 5.1 (6.5) | **4.1 (4.8)** | 3.7 (4.0) | better on 7, worse on 6 |
| 0.5 | 9.8 (9.9) | 7.7 (9.7) | 7.9 (9.7) | 6.4 (8.0) | better on 3, worse on 5 |

*Mean cost per 100 images over the 15 held-out categories; cost in the first quarter of the stream in brackets.*

- **When reviews are cheap, the learned settings work better on a product line they have never seen.** At a review cost of 0.1 they cut the cost by a third compared with the hand-set loop (4.2 → 2.8), and by 42% in the first quarter of the stream (5.5 → 3.2). That closes about 74% of the gap to an oracle that tunes on the held-out category itself. The learned rule starts with a wider review band (about 1.7–1.9 standard deviations instead of 1.0) and updates after every 5 reviews instead of 10: *ask more at first, then trust yourself sooner*.
- **The gains are concentrated where learning matters.** On pill the cost dropped from 15.7 to 7.7 per 100 images, on carpet from 7.9 to 3.0 and on wood from 7.0 to 3.9. On easy categories (bottle, hazelnut, metal nut) the wider starting band costs a little, for example 0.0 → 0.2.
- **This is not a universal win.** When a review costs half as much as an error (0.5), the meta-learned settings are no better than the hand-set ones (7.9 vs 7.7). Across categories the improvement is consistent in direction but not statistically significant with 15 tasks (Wilcoxon signed-rank p = 0.055 at cost 0.1 and p = 0.10 at 0.2). The scores are cached in `scores.json`, so `inspector meta-learn --scores results/scores.json` reruns this on a CPU in a few minutes.

- **Image AUROC**: how well scores separate good from defective images, regardless of threshold.
- **Pixel AUROC**: how well the heatmap matches the ground-truth defect masks, computed over all test pixels together.
To reproduce without a local GPU, run [`notebooks/run_mvtec_benchmark.ipynb`](notebooks/run_mvtec_benchmark.ipynb) on Kaggle or Colab.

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
