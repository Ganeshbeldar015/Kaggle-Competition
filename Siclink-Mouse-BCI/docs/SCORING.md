# OCF Scoring

The competition uses **OCF** to compare the contours of generated and reference 64×64 images at multiple scales. The metric allows small shifts and smooth deformations. Per-image scores range from **0 to 100**. Higher scores indicate closer agreement in stroke orientation and contour energy.

## Official Scoring

Each predicted image is matched to its ground-truth reference by `sample_id` on the same 64 × 64 grid. During scoring, the decoded grayscale PNG is normalized to `[0, 1]` by dividing by 255 (preserving continuous grayscale intensities), while the reference image is binarized at a pixel threshold of 128.

| Image | Input format | Preprocessing |
|---|---|---|
| Generated image | 64×64 single-channel grayscale PNG, white strokes on black background | Divide pixel values by 255 to retain grayscale values in `[0, 1]`. |
| Reference image | Single-channel `uint8` image of the same size | Set pixel values ≥ 128 to 1 (foreground) and all other values to 0 (background). |

Each test sample corresponds to one submitted image and one OCF score. For task $j \in \{1, 2, 3, 4\}$ with $N_j$ test images ($N_1 = 2{,}720$, $N_2 = 5{,}496$, $N_3 = 21{,}984$, $N_4 = 600$), let $s_{j,i}$ be the OCF score for image $i$. The task score is:

$$
S_j = \frac{1}{N_j}\sum_{i=1}^{N_j} s_{j,i} \in [0, 100].
$$

The final competition score combines Tasks 1–3 (up to **100 points**) and Task 4 (up to **50 additional points**), for a maximum total score of **150 points**:

$$
S_{\mathrm{final}} = \frac{S_1 + S_2 + S_3}{3} + 0.5 \times S_4 \in [0, 150].
$$

All 30,800 test samples contribute to the public leaderboard. Previous valid 30,200-row submissions (Tasks 1–3 only) retain their original scores on the leaderboard ($S_4 = 0$). To earn Task 4 points, submit all 30,800 predictions in one file; scores from separate submissions are not added together. Final awards remain subject to Competition Rules and reproducibility verification.

## Calculation

Let $P$ be the normalized generated image, $T$ the binary reference image, and $x$ a pixel location. Let $\mathcal{G}_\sigma[f]=G_\sigma*f$ denote zero-padded Gaussian filtering, where $\sigma$ is measured in pixels.

### 1. Constrained Registration

Pad each image with 8 pixels of zeros on all sides. Define $A(I)=\mathcal{G}_2[I]/\max(\sum_x\mathcal{G}_2[I](x),10^{-12})$, which smooths the image and then normalizes its sum. Find the rotation $R_\theta$ and translation $\tau_t$ of the reference image that minimize the registration error.

$$
(\theta^\ast,t^\ast)=\underset{\theta,t}{\arg\min}\ \sum_x
\left|A(P)(x)-\tau_t A(R_\theta T)(x)\right|.
$$

Search angles $\theta$ from −10° to +10° in 2° steps. Search each component of $t$ from −2 to +2 pixels in 1-pixel steps. Fit a smooth displacement field $u$ from each of two starting alignments, the best rotation-plus-translation alignment and the best translation-only alignment. For each initial alignment $M$, select the field that minimizes the following objective among the initial state and the 60 optimization steps.

$$
\sum_x \left[A(P)(x)-A(M)(x+u(x))\right]^2,
\qquad \max_{x,k}|u_k(x)|\le 2,\quad
\max_x\|\nabla u(x)\|_F\le 0.45.
$$

Apply the displacement field to $M$ by nearest-neighbor sampling. Select the final reference image $T^\ast$ by the squared error after smoothing and normalization. Add another 24 pixels of zero padding to each side of $P$ and $T^\ast$ before computing their contours.

### 2. Directional Features and Local Energy

Let $J_\sigma=\mathcal{G}_\sigma[I]$. Compute the signed second derivative in each direction $\phi$. Sum the squared responses across directions and pool them with a Gaussian kernel of $\sigma=2$ to obtain the local energy.

$$
D_{\sigma,\phi}^{I}
=\cos^2\phi\,\partial_{xx}J_\sigma
+2\sin\phi\cos\phi\,\partial_{xy}J_\sigma
+\sin^2\phi\,\partial_{yy}J_\sigma,
\qquad
E_\sigma^{I}=\mathcal{G}_2\!\left[\sum_\phi (D_{\sigma,\phi}^{I})^2\right].
$$

The directions $\phi$ are 0°, 45°, 90°, and 135°. The contour scales $\sigma$ are 1, 2, and 4, with kernel sizes of 9×9, 17×17, and 33×33, respectively.

### 3. Directional Agreement and Overlap Energy

Let $a_\sigma=E_\sigma^{P}$ and $b_\sigma=E_\sigma^{T^\ast}$. Shift the reference directional features by each offset $\delta\in\{-1,0,1\}^2$ and take the highest agreement among the nine candidates.

$$
\begin{aligned}
C_{\sigma,\delta}(x)
&=\mathcal{G}_2\!\left[
  \sum_\phi D_{\sigma,\phi}^{P}(\cdot)\,D_{\sigma,\phi}^{T^\ast}(\cdot-\delta)
\right](x),\\
q_\sigma(x)
&=\max_{\delta\in\{-1,0,1\}^2}
\min\!\left(1,\frac{\max(C_{\sigma,\delta}(x),0)^2}
{a_\sigma(x)\,b_\sigma(x-\delta)}\right),\\
h_\sigma(x)
&=\min\!\left(a_\sigma(x),b_\sigma(x)\right)\,q_\sigma(x).
\end{aligned}
$$

An offset contributes zero agreement if its denominator is zero. The offsets determine directional agreement. The overlap energy $h_\sigma(x)$ uses the smaller of the two energy values at the original location $x$.

### 4. Per-Image Score

Sum the overlap and union energies over all pixels and the three scales, then divide the total overlap by the total union.

$$
\mathrm{OCF}(P,T)=100\,
\frac{\sum_{\sigma,x} h_\sigma(x)}
{\sum_{\sigma,x}\bigl(a_\sigma(x)+b_\sigma(x)-h_\sigma(x)\bigr)}.
$$

Identical images score 100, including a pair of all-zero images. A pair with exactly one all-zero image scores 0. In all other cases, a total union energy of zero yields a score of 100.

## Local Scoring

Run the following command from the participant package directory. A CPU is sufficient for scoring.

```bash
python -m pip install numpy scipy Pillow
```

`score(predictions, targets)` accepts arrays of shape `(64, 64)`, `(N, 64, 64)`, or `(N, 1, 64, 64)`. Pass the predictions and corresponding references in the same order. Use grayscale values in `[0, 1]` for predictions and binary masks with values 0 or 1 for references.

```python
import numpy as np

from src.ocf.score import score

with np.load("data/train/pictures.npz", allow_pickle=False) as pictures:
    target = pictures["images"][0] >= 128

prediction = target.astype(np.float32)
print(score(prediction, target)[0])  # An identical pair scores 100.
```

`score_png()` takes a PNG path and the matching **original 64×64 `uint8` reference**, not a binary mask. This standalone check creates a temporary PNG from a training image and should print 100. For validation, use your own prediction and its matching held-out reference.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from src.ocf.score import score_png

with np.load("data/train/pictures.npz", allow_pickle=False) as pictures:
    reference_image = pictures["images"][0]

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "prediction.png"
    Image.fromarray((reference_image >= 128).astype(np.uint8) * 255).save(path)
    print(score_png(path, reference_image))
```

With a CUDA-enabled PyTorch installation, pass `device="cuda:0"` to either function. CPU and CUDA scoring use identical 64×64 parameters.

Local files: `src/ocf/score.py` (API), `src/ocf/ocf_native.py` (CPU), `src/ocf/ocf_cuda.py` (CUDA).
