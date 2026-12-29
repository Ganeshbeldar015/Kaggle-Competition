# SiClink Mouse Visual Reconstruction BCI Competition

## 1. Background

Vision is a primary way that living organisms perceive the world. Decoding neural activity allows machines to recover information about what an organism sees. Reconstructing an image from neural activity requires a precise mapping between neural responses and image content, with enough detail to recover visual structure from limited observations. This line of research can help explain how the brain represents visual information and inform the development of visual brain-computer interfaces.

SiClink's goal is to bring silicon-based intelligence and biological perception closer together through visual brain-computer interfaces. Decoding what the brain sees is one step toward making it possible to convey images directly to the brain. For this challenge, SiClink recorded neural activity from mice as they viewed high-contrast 64×64 grayscale character and glyph stimuli. Characters share strokes and components, and some differ by only a few local strokes, making them well suited for testing whether reconstruction methods recover both global layout and fine local structure.

## 2. Research Questions

**Question 1. Can a model reconstruct characters it has never seen?** The model must apply the relationship learned between neural responses and training characters to unseen characters absent from the training set (zero-shot reconstruction).

**Question 2. Can a model reconstruct characters from recordings made on a different day?** Neural responses in the same mouse can drift across days, shifting the data distribution between training and testing. A reconstruction method must extract visual information that remains reliable across recording days.

**Question 3. Can a model reconstruct a character from a single trial?** Averaging responses across repeated presentations reduces trial-to-trial variability. Reconstructing an image from a single 250 ms presentation is closer to real-time BCI use and remains highly challenging.

**Question 4. Can a model directly reconstruct novel unseen visual glyphs without relying on a fixed character dictionary?** Standard character sets offer strong closed-set priors. Testing reconstruction on novel unseen visual glyphs—without assuming membership in any standard Chinese character dictionary—directly probes whether a model extracts genuine stroke geometry and spatial layout from neural spiking activity.

## 3. Competition Tasks

The organizers provide neural recordings paired with training images, open-source data loaders, a reference DDPM baseline, and official OCF evaluation code. Teams develop reconstruction methods for four tasks:

1. **Task 1 — Within-session reconstruction of unseen characters.** Evaluate generalization to unseen characters within `session1`–`session4` (20 trials per sample).
2. **Task 2 — Cross-day reconstruction of seen characters.** Evaluate reconstruction on `session5`, recorded on a separate day from training sessions `session1`–`session4` (4 trials per sample).
3. **Task 3 — Within-session single-trial reconstruction of seen characters.** Evaluate single-trial reconstruction from one held-out presentation within `session1`–`session4` (1 trial per sample).
4. **Task 4 — Within-session reconstruction of novel unseen glyphs.** Evaluate direct visual reconstruction on an independently recorded and independently spike-sorted session (`session6`) with novel unseen visual glyphs outside standard dictionary assumptions (20 trials per sample).

Together, these four tasks evaluate zero-shot generalization, cross-day robustness, single-trial decoding, and dictionary-free visual reconstruction within one unified, reproducible benchmark.

## 4. Who Can Participate

The challenge is open to researchers in neuroscience, artificial intelligence, and brain-computer interfaces. Teams from universities, research institutions, and companies are welcome, along with undergraduate and graduate students interested in neuroscience, generative modeling, or brain-computer interfaces. By sharing data and evaluating methods across all four tasks, we aim to advance accurate, generalizable visual reconstruction from neural spikes—bringing us closer to conveying images directly to the brain.
