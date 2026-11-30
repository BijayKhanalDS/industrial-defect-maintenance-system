# How it works

This walks through the system in the order data flows through it, with the reason behind each design choice. The last section lists questions people tend to ask about a project like this.

## The problem

On a production line, defects are rare and varied. You might have thousands of photos of good parts and only a handful of scratches, cracks or stains, and next month's defect may look like none of them. A normal classifier needs many labelled examples of every defect type, so it fits this problem badly.

**Anomaly detection** turns the problem around: learn what *normal* looks like, and flag anything that doesn't match. Training needs only good images.

## 1. Patch features (`features.py`)

A CNN pretrained on ImageNet already knows useful visual building blocks such as edges, textures and shapes. We never train it. We just read its intermediate activations.

- **Why `layer2` and `layer3`?** Early layers are too low-level (pixels, edges). The last layers are too abstract and too coarse spatially (a 7×7 grid can't localise a small scratch). The middle layers balance detail and meaning.
- **Why average over a 3×3 neighbourhood?** Each patch descriptor then includes a little context around it, which makes matching more robust to small shifts.
- **Why upsample `layer3` to `layer2`'s size and concatenate?** This gives one descriptor per position that combines both levels. For a 224×224 input, the result is a 28×28 grid of 1,536-dimensional vectors, so 784 patches per image.

## 2. The memory bank and coreset sampling (`patchcore.py`)

Storing every patch from every training image is wasteful. 200 images × 784 patches is about 157,000 vectors, and most are near-duplicates (background, repeated texture).

**Greedy coreset sampling** keeps a small subset that still *covers* everything seen:

1. Start from a random patch.
2. Repeatedly add the patch that is **farthest** from everything already chosen.
3. Stop at 10% of the total.

Each new pick fills the biggest remaining gap, so rare-but-normal patches (an unusual edge that appears in a few good images) survive. Random sampling would often drop them, and they'd then cause false alarms.

To make this fast, distances are computed after a **random projection** to 128 dimensions. Random projections roughly preserve distances (the Johnson–Lindenstrauss lemma), and the full 1,536-dimensional vectors are still what get stored.

## 3. Scoring a new image

For each of the 784 patches, find the distance to its **nearest neighbour** in the memory bank (`torch.cdist`, in chunks to limit memory).

- A patch that looks like something seen in good images gets a small distance.
- A scratch, stain or missing piece gets a large one.

The 28×28 grid of distances is upsampled to image size and smoothed with a Gaussian (σ = 4, as in the paper) to make the **anomaly map**. The **image score** is the largest patch distance: one bad patch is enough to make the part defective.

## 4. Choosing the threshold (`pipeline.py`)

The score is just a distance. To say "OK" or "DEFECT" you need a cut-off, and how you choose it matters:

- Choosing it from the **test labels** makes results look better than they would be in practice. That's information you wouldn't have on a real line.
- Here, 10% of the good training images are **held out** from the memory bank. They are scored like new images, and the threshold is set at **mean + 3 standard deviations** of their scores.

That makes the reported precision, recall and F1 honest. The best-possible F1 is also saved, but it's clearly marked as a reference only.

## 4b. Knowing when not to decide: the review band

A score just below the threshold and one just above it are almost the same. Calling one "OK" and the other "DEFECT" with equal confidence pretends to a precision the model doesn't have. So scores close to the threshold get a third answer, **Unsure**, and go to a person.

How close is "close"? The band is the threshold ± one standard deviation of the scores of held-out *good* images, the same images used to set the threshold. That's the size of normal variation, so a part inside the band is within normal noise of the boundary. Nothing about the band is tuned on test labels.

This is **selective prediction**: the model trades *coverage* (the share of parts decided automatically) for lower *risk* (the error rate on those parts). Evaluation reports both:

- the share of test images sent to review,
- the error rate on automatic decisions, compared with deciding everything automatically,
- a **risk–coverage curve**: the same numbers for bands from 0 to 3 standard deviations wide, so a plant can pick its own trade-off. One more inspector-minute per hundred parts buys this much less risk.

Reviewed borderline parts are also the most useful new data. Each one is a hard case with a human label, which is exactly what you'd want for retuning the threshold later. The advice for an *Unsure* part says to keep it for that reason.

## 4c. Closing the loop: learning from inspectors

The review band is *monitoring*: the model notices it's unsure and asks a person. This step adds *control*: the person's answer changes the model. Together they form the monitor → defer → learn → adjust cycle that cognitive psychology calls metacognition, and that the related MSc thesis studies with predictive uncertainty as the signal.

**What is learned.** Only the decision settings, never the backbone or memory bank, so updates are fast, auditable and easy to roll back:

1. **Threshold.** After every 10 new reviews (and at least 10 in total), the threshold is moved to the value that makes the fewest mistakes on all reviews *plus* the held-out good images. Including the good images stops a run of reviews from making the model forget what normal parts look like. Ties go to the value closest to the current threshold, so it never jumps further than the evidence requires.
2. **Self-trust (band width).** For each reviewed part, did the inspector agree with the side of the threshold the score fell on? If they disagree less than 10% of the time, the model is more reliable near the boundary than it assumed, so the band narrows by 20% and it asks less. If they disagree more than 30% of the time, the band widens by 25% and it asks more. The width is kept between 0.25 and 3 standard deviations.

Each update gets a version number and is appended to `models/<category>.history.json` (time, reviews used, disagreement, old and new threshold and band). The dashboard shows each product's review count, update count and current settings.

**Does it help? A test-then-train simulation.** `inspector simulate-feedback` streams a category's test images in random order. Each image is decided with the model's *current* settings first. Only after that, if it went to review, is its true label (standing in for the inspector) used for learning. So no image is ever judged by a model that has seen its label: this is called *prequential* evaluation. A fixed copy that never learns sees the same stream. The output compares review rate and automatic error rate over the whole stream and in each quarter of it (learning should help most later on), averaged over 5 random orders.

**What it can and can't do.** It learns where the boundary really is and how far to trust itself near it. It can't learn new kinds of defects the features don't capture, because that would need retraining the memory bank. Inspectors only see Unsure parts, so the reviews come from near the boundary, not from the whole range. That's the right data for tuning a threshold, but not a random sample.

## 5. Evaluation metrics

- **Image AUROC** measures ranking: the chance that a random defective image scores higher than a random good one. It doesn't depend on the threshold, which is why papers report it.
- **Pixel AUROC** does the same for individual pixels against the ground-truth masks. All test pixels are pooled into one calculation.
- **Precision / recall / F1** measure the actual decisions at the chosen threshold, which is what matters in deployment.

## 6. Serving (`api.py`, `inspection.py`)

- Models are saved as one file per category (`<category>.pt`). Each file holds the memory bank, the threshold and the full config, so a model always reloads with the settings it was trained with.
- The API loads a model the first time it is requested and caches it.
- Inference runs in a thread pool so a slow image doesn't block other requests.
- The heatmap colours are scaled **relative to the threshold** rather than to each image's own min/max. Otherwise a perfectly good part would still show bright red somewhere, because stretching any image's values to fill the colour range makes its highest point look alarming.

## 7. Severity and maintenance advice (`assessment.py`)

A verdict alone doesn't tell an operator what to do. Severity uses two numbers that mean the same thing for every product, so no per-product tuning is needed:

- **Score ÷ threshold.** 1.0 is the boundary, and 2.0 means the worst patch is twice as unusual as the boundary.
- **Flagged area.** This is the share of pixels above the threshold. A tiny but extreme spot and a wide, mild blemish both deserve attention, so either one can raise the level.

| Severity | Rule (either condition) | Action |
|---|---|---|
| none | score below threshold | PASS |
| low | otherwise | REVIEW |
| medium | ratio ≥ 1.3 or area ≥ 3% | HOLD |
| high | ratio ≥ 1.8 or area ≥ 10% | REJECT |

The advice also uses two more facts:
- **Where the defect is.** The centre of the flagged region is named on a 3×3 grid ("top right"), so the operator knows where to look.
- **Texture or object.** For textures such as carpet, leather or wood, the advice points at material supply and surface treatment. For objects such as bottles or screws, it points at handling, assembly and tooling.

If more than a quarter of the image is flagged, the advice says to check the camera first. A huge "defect" is often a lighting, focus or positioning problem.

These are deliberately simple, readable rules. A real plant would tune the bands with its quality engineers. Being able to explain every rule is more useful here than a learned black box.

## 8. History, dashboard and reports (`storage.py`, `report.py`)

- **Storage.** Each inspection is a database row (scores, verdict, severity, advice) plus two PNG files on disk (photo and heatmap). Keeping images out of the database keeps it small and fast.
- **SQLAlchemy** lets the same code run on SQLite (no setup, good for development) and PostgreSQL (Docker Compose). Tests run on SQLite, and the code has also been run against a real PostgreSQL server.
- **Dashboard numbers** come from one `/api/stats` call. Per-day counts are grouped in Python rather than SQL, because date functions differ between SQLite and PostgreSQL.
- **PDF reports** are drawn with ReportLab when requested, from the stored record and images, so they always match the history.

## 9. Frontend (`frontend/`)

React + Vite, three pages:
- **Inspect.** Choose a product, drop a photo, get the verdict. Dragging the divider over the image compares the photo with the heatmap.
- **History.** A filterable, paged table. Clicking a row opens the full record, with the report download and delete.
- **Dashboard.** Totals, a per-day chart (passed vs defective), severity breakdown and defect rate per product.

In production FastAPI serves the built files, so there is a single server. In development, Vite's dev server forwards `/api` calls to FastAPI. Chart colours were checked for colour-blind readability, and every colour also has a text label.

## Questions you might be asked

**Why not train a classifier?** Defects are rare, and new defect types appear. Anomaly detection needs no defect examples and still catches defect types it has never seen.

**What happens with a new product?** Collect a few hundred good images and run `inspector train`. Nothing else changes. There's no gradient training, so this takes minutes.

**Where does it struggle?** Defects that look like normal variation, such as subtle defects on screws or capsules, and very small defects below the patch resolution. Lighting or camera changes between training and use also make normal parts look unusual.

**How would you make it faster?** Use a GPU, a smaller coreset ratio or an approximate nearest-neighbour index such as FAISS. You could also reduce the feature dimension.

**Why not just trust the threshold?** Close to the boundary the score is within noise, so a hard yes/no there is overconfident. The review band makes the model's uncertainty visible and routes exactly those cases to a person. The risk–coverage numbers show what that costs and what it buys.

**Is this really metacognition?** In the monitoring-and-control sense, yes: the system estimates its own reliability near the boundary, defers when it's low, and adjusts both its decision and its self-trust from the outcome. It does not re-learn its features, so it adapts its decisions, not its representations. The thesis asks a related question at the learning level: whether uncertainty can trigger adaptation of the network itself.

**Why rules for severity instead of a model?** There are no labels for "how serious" a defect is in MVTec, so there's nothing to learn from. Rules based on two understandable signals are honest about that, and easy to adjust.

**Why SQLite and PostgreSQL?** SQLite needs no setup for development and demos. PostgreSQL handles several users writing at once in a real deployment. SQLAlchemy keeps one code path for both.

**How do you know the tests mean anything?** The test suite builds a synthetic dataset (striped texture, with bright squares as defects) and checks that the model ranks defects above good images and that the heatmap lands on the square. It also checks the coreset, nearest-neighbour search, save/load, CLI and API. It runs in seconds in CI without downloading anything.
