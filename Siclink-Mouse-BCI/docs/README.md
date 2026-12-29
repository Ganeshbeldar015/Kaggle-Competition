# SiClink Mouse Visual Reconstruction BCI Competition

Vision is a primary channel through which biological organisms perceive the world, and reconstructing visual perception directly from neural activity is a fundamental step toward next-generation brain–computer interfaces (BCIs). **Can we recover the exact spatial structure of what an animal sees purely from visual cortex spikes?**

Reconstruct **64 × 64 grayscale images** (white strokes on a black background) of Chinese characters and novel visual glyphs from **250 ms** recordings of mouse visual cortex spiking activity. Tasks 1–3 contribute up to **100 points** together and Task 4 up to **50 points** (**150 points maximum**).

> **Quick Start (4 Steps)**
> 1. **Download the release:** On **Data**, choose **Download All → Download as zip** (~288 MB). After extraction, open `siclink_competition_files/`. Alternatively, download that folder directly from **Data Explorer**; its ZIP opens directly to the same four directories.
> 2. **Run locally:** Keep the four directories together. Follow the README in either `participant_package_en/` or `participant_package_zh/` to run the PyTorch/DDPM starter locally (no Kaggle Notebook required).
> 3. **Prepare one submission:** In Section 4, choose **A** to predict all 30,800 images or **B** to combine 600 new Task 4 images with your previous Tasks 1–3 predictions.
> 4. **Submit:** In **Submit Prediction → File Upload**, upload the validated `kaggle_submission.zip` (A) or `kaggle_submission_merged.zip` (B), not the PNG archive or demo output.

## Challenge Tasks

Each test sample requires one predicted image. You may select or combine trials within a sample. Each task is scored independently using image-level OCF.

* **Task 1 — Within-Session, Unseen Characters** *(1/3 of Tasks 1–3, up to 33.33 pts)*
  Training and test recordings come from the same session (`session1`–`session4`). Reconstruct an unseen character absent from the training set using responses to 20 repeated presentations.
  * **Test volume:** 2 mice × 4 sessions × 340 characters = **2,720 samples** (1 predicted image per sample ID).

* **Task 2 — Cross-Day, Seen Characters** *(1/3 of Tasks 1–3, up to 33.33 pts)*
  Reconstruct a character from the training set using responses to 4 repeated presentations in a separate session (`session5`) recorded on a different day for the same mouse.
  * **Test volume:** 2 mice × 2,748 characters = **5,496 samples**.

* **Task 3 — Within-Session, Single-Trial Seen Characters** *(1/3 of Tasks 1–3, up to 33.33 pts)*
  Reconstruct a character from the training set using a single held-out trial from the same session (`session1`–`session4`).
  * **Test volume:** 2 mice × 4 sessions × 2,748 characters = **21,984 samples**.

* **Task 4. Within-session reconstruction of novel unseen glyphs.** *(up to 50 pts)*
  Training and test recordings come from a supplemental independent recording session (`session6`) in the same two mice. Reconstruct a novel unseen visual glyph—without assuming membership in any standard Chinese character dictionary—using responses to 20 repeated presentations.
  * **Test volume:** 2 mice × 300 glyphs = **600 samples**.
  * **Important unit-matching note:** `session1`–`session5` share a consistent spike-sorted unit set per mouse (**134** units for `mice1`, **78** for `mice2`). `session6` was **spike-sorted independently** (**125** units for `mice1`, **68** for `mice2`). Training and test units match *within* `session6` for each mouse, but `session6` unit indices **cannot** be concatenated directly with `session1`–`session5`.

## Experimental Design and Provided Data

Two awake mice (`mice1` and `mice2`) viewed white-on-black visual stimuli while visual cortex spiking activity was recorded at 30 kHz. Each stimulus appeared for 250 ms, and each presentation counted as one trial.

- **Sessions 1–5 (Tasks 1–3, jointly spike-sorted):** Each mouse saw **2,748 training characters five times each** and **340 unseen test characters 20 times each** per session (20,540 presentations). **For `session5`, only the 10,992 Task 2 trials per mouse are released** (2,748 characters × 4 trials). Unit indices are shared across these five sessions within each mouse (`mice1`: **134 units**, `mice2`: **78 units**).
- **Session 6 (`Task 4`, independently spike-sorted):** Recorded in the same two mice with independent stimulus playback orders for each mouse. Each session presented all **2,748 training characters five times each** and **300 novel unseen test glyphs per mouse 20 times each** (`600` distinct glyphs total, strictly disjoint across mice; `19,740` public trials per session). Because `session6` was spike-sorted independently, **`mice1` has 125 units and `mice2` has 68 units**. Within `session6`, each mouse's training and test blocks share the exact same unit indices, but `session6` unit indices **cannot** be concatenated directly with `session1`–`session5`.

The training set and all four test sets provide per-trial spike events timed relative to stimulus onset. Training images, submitted images, and scoring references are all **64×64 single-channel grayscale images** (white strokes on black background). The bundled `data/` directory contains a small four-task subset for verifying the code end-to-end.

### Image and Session Splits

The official dataset contains **12 sessions from two mice** (6 sessions per mouse):

| Mouse | Sessions 1–4 (`n_units`: 134 / 78) | Session 5 (`n_units`: 134 / 78) | Session 6 (`n_units`: 125 / 68, independent sorting) |
|---|---|---|---|
| `mice1` | Shared training + Tasks 1 & 3 | Task 2 (cross-day test) | Task 4 training (5 repeats/char) + Task 4 test |
| `mice2` | Shared training + Tasks 1 & 3 | Task 2 (cross-day test) | Task 4 training (5 repeats/char) + Task 4 test |

### Training Data

All four tasks share the identical **2,748-image training bank** (`train/pictures.npz`):

- **`session1`–`session4` (`train/<mouse>/session1..4.npz`):** 4 of the 5 presentations per character (`2 mice × 4 sessions × 2,748 characters × 4 trials = 87,936` training trials, IDs `train_pic0`–`train_pic87935`).
- **`session6` (`train/<mouse>/session6.npz`):** All 5 presentations per character (`2 mice × 1 session × 2,748 characters × 5 trials = 27,480` training trials, IDs `train_pic87936`–`train_pic115415`).

Total across all training blocks: **115,416 labeled training trials**.

### Test Data

| Test directory | Sessions | Trials per sample | Test samples | Test trials |
|---|---|---:|---:|---:|
| `test/task1/` | `session1`–`session4` | 20 | 2,720 | 54,400 |
| `test/task2/` | `session5` | 4 | 5,496 | 21,984 |
| `test/task3/` | `session1`–`session4` | 1 | 21,984 | 21,984 |
| `test/task4/` | `session6` | 20 | 600 | 12,000 |

The four test sets contain **30,800 samples and 110,368 trials** in total.

> **Task 4: match by `sample_id`, never by row.** In the full dataset, the loader returns `mice2` first (`test_task4_pic300`–`test_task4_pic599`), then `mice1` (`test_task4_pic0`–`test_task4_pic299`). The template puts `mice1` first. Assigning predictions by position would mismatch all 600 images, even if `--check` passes. Section 2 shows how to align them.

## 1. File Structure

### Participant Package

```text
participant_package_en/
├── README.md
├── BACKGROUND_AND_TASKS.md   # scientific background and all four tasks
├── SCORING.md                # OCF scoring formula (150-point scale) and local usage
├── data/                     # bundled 4-task demo subset
│   ├── catalog.json          # data index
│   ├── train/                # demo training signals (session1 & session6) and images
│   └── test/                 # demo unlabeled signals for tasks 1–4
├── src/
│   ├── __init__.py
│   ├── dataloader.py         # load spikes and character images (tasks 1–4)
│   ├── spike_counts.py       # optional binned spike counts for the example
│   ├── submission.py         # save and package 4-task prediction images
│   └── ocf/
│       ├── __init__.py
│       ├── score.py          # score paired images
│       ├── ocf_native.py     # CPU scoring
│       └── ocf_cuda.py       # optional CUDA scoring
└── example/
    ├── __init__.py
    ├── README.md             # example instructions
    ├── read_data.py          # inspect train and all four test sets
    ├── model.py              # spike-conditioned DDPM and sampling
    ├── train.py              # split data, train per-session & cross-day models
    ├── predict.py            # predict tasks 1–4 and build submission archive
    └── requirements.txt
```

The bundled `data/` demo contains 16 training trials (8 in `session1`, 8 in `session6`) and 2 test samples per task. **Demo IDs are renumbered**: `test_task4_pic1` refers to `mice2` in the demo but `mice1` in the full dataset. Never reuse demo predictions in a submission.

### Official Dataset

Extract the official competition dataset into a directory containing `catalog.json`:

```text
../siclink_chinese_character_decoding_dataset/
├── catalog.json                # unified index for all 30 blocks (sessions 1–6)
├── train/
│   ├── pictures.npz            # 2,748 training images at 64×64 (shared by all tasks)
│   ├── mice1/
│   │   ├── session1.npz ... session4.npz   # 134 units, 10,992 samples each
│   │   └── session6.npz                    # 125 units, 13,740 samples (Task 4)
│   └── mice2/
│       ├── session1.npz ... session4.npz   # 78 units, 10,992 samples each
│       └── session6.npz                    # 68 units, 13,740 samples (Task 4)
└── test/
    ├── task1/  (mice1, mice2 × session1..4)
    ├── task2/  (mice1, mice2 × session5)
    ├── task3/  (mice1, mice2 × session1..4)
    └── task4/  (mice1, mice2 × session6)
```

Pass the directory directly containing `catalog.json` to `--data` or `load_dataset()`.

## 2. Loading Data

`load_dataset()` returns a `SpikeDataset`. Each sample's `sample["trials"]` is a binary array of shape `(n_trials, n_units, n_time_bins)`. Time bins start at stimulus onset (default `bin_ms=1`, giving 250 columns over the 250 ms window). Each trial window is capped at 250 ms without crossing into the next trial.

> **Unit matching:** Each mouse has one shared unit set in `session1`–`session5` and a separate set in `session6`. Always match models by `(mouse, session)` for within-session tasks (`task1`, `task3`, `task4`). For Task 2 (test: `session5`), pool only `session1`–`session4` for training; do not include `session6`. The demo uses only `session1` for this model.

### Training Sets, Test Sets, and Trials

| Loader arguments | Trials per sample |
|---|---:|
| `split="train"` | 1 |
| `split="test", task="task1"` | 20 |
| `split="test", task="task2"` | 4 |
| `split="test", task="task3"` | 1 |
| `split="test", task="task4"` | 20 |

```python
import torch

from src.dataloader import load_dataset

data_dir = "data"  # Use the directory containing catalog.json.
train = load_dataset(data_dir, split="train")
test4 = load_dataset(data_dir, split="test", task="task4", bin_ms=1)

image = train[0]["image"]
sample = test4[0]
trials = sample["trials"]
x = torch.from_numpy(trials[0]).float()

print(image.shape)             # (64, 64)
print(sample["sample_id"])     # test_task4_pic0 in the bundled demo
print(trials.shape)            # (20, n_units, 250)
print(x.shape)                 # (n_units, 250)
```

### Sample Fields

| Field | Type | Meaning |
|---|---|---|
| `sample_id` | `str` | Unique sample ID, e.g., `train_pic0`, `test_task1_pic0`, or `test_task4_pic0`. |
| `mouse` | `str` | Mouse ID (`mice1` or `mice2`). |
| `session` | `str` | Recording session ID (`session1` through `session6`). |
| `n_units` | `int` | Number of recorded units in that session block (`134`/`78` for `session1`–`session5`; `125`/`68` for `session6`). |
| `trials` | `numpy.ndarray` (`uint8`, `(n_trials, n_units, n_time_bins)`) | Binary spike matrices for the sample's presentations. |
| `image` | `numpy.ndarray` (`uint8`, `(64, 64)`) | Reference grayscale image (training samples only, values 0–255). |

### Task 4: training and ID alignment (full dataset)

`task=` filters **test data only**. Even with `task="task4"`, `split="train"` returns all 115,416 samples. The starter command `example.train --task task4` selects `session6` automatically. For your own pipeline, keep the two mice separate:

```python
from src.dataloader import SpikeDataset, load_blocks, load_images

root = "../siclink_chinese_character_decoding_dataset"
images = load_images(root)
train4 = {
    block.mouse: SpikeDataset([block], images)
    for block in load_blocks(root, split="train")
    if block.session == "session6"
}
assert len(train4["mice1"]) == len(train4["mice2"]) == 13_740
```

Save each prediction as `task4/<sample_id>.png` for the converter. If you work in template order instead, look up each input by ID:

```python
import csv
from src.dataloader import load_dataset

root = "../siclink_chinese_character_decoding_dataset"
test4 = load_dataset(root, split="test", task="task4")
index_by_id = {s["sample_id"]: i for i, s in enumerate(test4)}
with open("../kaggle_submission_adapter/sample_submission.csv", encoding="utf-8-sig", newline="") as f:
    ids = [r["sample_id"] for r in csv.DictReader(f) if r["sample_id"].startswith("test_task4_")]
assert len(ids) == len(set(ids)) == len(index_by_id) == len(test4) == 600
for sid in ids:
    sample = test4[index_by_id[sid]]
    assert sample["sample_id"] == sid
```

### Reading All Four Test Sets

```python
from src.dataloader import load_dataset

for task in ("task1", "task2", "task3", "task4"):
    test = load_dataset("data", split="test", task=task)
    total_trials = sum(sample["trials"].shape[0] for sample in test)
    print(task, "Test samples:", len(test), "Total trials:", total_trials)
```

Run `python -m example.read_data --data data` from `participant_package_en/` to print statistics for the training set and all four test sets.

### Optional Binned Spike Counts

```python
from src.dataloader import load_blocks
from src.spike_counts import count_spikes

block = load_blocks("data", split="train")[0]
counts = count_spikes(block, bin_ms=50)
print(counts.shape)  # (n_samples, n_units * 5)
```

## 3. Quick Start

Run these commands from `participant_package_en/` to verify all four tasks end-to-end on the bundled `data/` directory:

```bash
python -m pip install -r example/requirements.txt
python -m example.train --data data --output runs_demo --epochs 1
python -m example.predict --data data --checkpoints runs_demo --output submission_demo
```

Training saves checkpoints in `runs_demo/`. For Task 2, the demo trains `across_sessions` on **`session1` only**; the full run pools `session1`–`session4`. Task 4 uses `session6` in both. Prediction writes two 64×64 grayscale PNGs per task to `submission_demo/` and creates `submission_demo.zip` for local testing only.

## 4. Full Dataset and Submission

Previously accepted 30,200-row submissions retain their scores with $S_4 = 0$. **Kaggle does not combine separate submissions.** Each new submission must contain all 30,800 predictions together.

### Before you run

* **Folder layout:** Keep `siclink_chinese_character_decoding_dataset/`, `kaggle_submission_adapter/`, `participant_package_en/` and `participant_package_zh/` side by side. Work from one language folder. Both contain the same starter code and demo.
* **Full dataset:** Use `../siclink_chinese_character_decoding_dataset`, not `data/`. Expect 10 training and 20 test blocks, with 2,720 / 5,496 / 21,984 / 600 test samples. Match by `sample_id`; its numeric suffix is not an index into `pictures.npz`.
* **Variable Tensor Shapes:** At `bin_ms=1`, `trials` has binary `uint8` shape `(n_trials, n_units, 250)`. Because `n_units` varies by mouse and session (`134/78` in `session1`–`5`; `125/68` in `session6`) and `n_trials` varies by task (`1`, `4`, or `20`), group samples by mouse, unit set, and trial count before batch stacking.
* **Local Validation Note:** The baseline `example/train.py` reports diffusion loss on a random 10% character holdout—it is only a minimal starting point. To estimate OCF locally, reconstruct held-out images and build task-aligned splits (hold out character IDs for Tasks 1/4, a full session for Task 2, and one repeat per familiar character for Task 3).
* **Outputs:** Use fresh output directories and ZIP names. The converter does not overwrite files by default. Stop if a command fails, or the next check may validate an old ZIP. Filtered predictions (`--task` or `--mouse`) produce PNG folders only.

Install dependencies once with `python -m pip install -r example/requirements.txt`, then **choose A or B, not both**.

### A. Predict all four tasks

```bash
python -m example.train --data ../siclink_chinese_character_decoding_dataset --output runs_full --epochs 10
python -m example.predict --data ../siclink_chinese_character_decoding_dataset --checkpoints runs_full --output submission
python ../kaggle_submission_adapter/convert_to_kaggle.py submission.zip kaggle_submission.zip
python ../kaggle_submission_adapter/convert_to_kaggle.py --check kaggle_submission.zip
```

### B. Reuse Tasks 1–3 and predict only Task 4

Place your earlier Kaggle ZIP (not a PNG archive) in the current folder as `prev_kaggle_submission.zip`. The first check accepts 30,200 or 30,800 rows with `--allow-legacy-30200`. The merge preserves Tasks 1–3 and **replaces all previous Task 4 predictions** in the new ZIP with the 600 PNGs in `submission_task4/task4/`. The original ZIP is unchanged. Validate the final ZIP **without** the legacy flag.

```bash
python ../kaggle_submission_adapter/convert_to_kaggle.py --check prev_kaggle_submission.zip --allow-legacy-30200
python -m example.train --data ../siclink_chinese_character_decoding_dataset --output runs_task4 --task task4 --epochs 10
python -m example.predict --data ../siclink_chinese_character_decoding_dataset --checkpoints runs_task4 --output submission_task4 --task task4
python ../kaggle_submission_adapter/convert_to_kaggle.py --merge-prev prev_kaggle_submission.zip --task4 submission_task4/task4/ kaggle_submission_merged.zip
python ../kaggle_submission_adapter/convert_to_kaggle.py --check kaggle_submission_merged.zip
```

### Submission format

`--check` verifies format, not whether each image matches its ID. The template contains black placeholders. Inspect several predictions per task before uploading.

* **Archive contents:** A single file `submission.csv` at the archive root.
* **CSV schema:** Header `sample_id,prediction` with exactly **30,800** unique test IDs.
  * `sample_id`: Exact ID without file extension (e.g., `test_task1_pic0`, **not** `test_task1_pic0.png`).
  * `prediction`: Standard Base64 encoding of the raw bytes of a single-frame, opaque **64 × 64, 8-bit grayscale PNG** (Pillow `mode="L"`, white strokes on black). The converter accepts at most 65,536 bytes per PNG before encoding. Do **not** include a Data URL prefix or raw pixel arrays.
* **Avoid common upload mistakes:**
  * In **Submit Prediction → File Upload**, select **`kaggle_submission.zip`** (A) or **`kaggle_submission_merged.zip`** (B).
  * `submission.zip` (containing `task1/`–`task4/` PNG folders) is only the **intermediate input** to the converter—do not upload it directly.
  * After clicking **Submit**, check the **Submissions** tab. A `Pending` status means scoring is underway—wait for completion rather than re-uploading. If an error occurs, run `--check` locally before trying again.

## 5. Scoring

The competition uses **OCF** (0–100 per image) to compare each **64×64** generated image with its **64×64** reference image. Let $S_1, S_2, S_3, S_4$ be the mean image scores for Tasks 1–4. The total score (maximum **150 points**) is:

$$
S_{\mathrm{final}} = \frac{S_1 + S_2 + S_3}{3} + 0.5 \times S_4.
$$

For full details and local examples, open `SCORING.md` in the same folder after extraction.
