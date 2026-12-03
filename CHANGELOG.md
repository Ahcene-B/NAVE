# Changelog

## 0.1.8

- Pretrained weights download into the standard caches, where other tools reuse them: Hugging Face's hub cache for
  the checkpoints hosted there (timm's), PyTorch's hub cache for DINO's ResNet50.
- Notebooks: every notebook that trains a model prints and plots its training loss next to a held-out loss; the image
  atlas shows the chosen photo's patches among the others'.

## 0.1.7

- Refining concepts, for `NAVEImage`, `NAVESeries` and `NAVEText`:
  - `split(concept, k, items)`: one concept into k, by k-means on its own pixels (steps, tokens); the other
    concepts keep their colours, the new ones are shades of the split one's. With a Bayesian k-means
    projector, one E-step re-estimates the mixture weights;
  - `projectors_` (the fitted projectors) and `concept_order_` (their concepts' order in explanations);
  - `composite_features(items, concept=None, sample=None)`: the rows NAVE clusters;
  - `update_concepts(items=None, groups=None, reorder="ward")`: after editing or replacing a projector, updates
    K, prototypes, order, colours and statistics.
- API reference: methods shared by the three explainers (`reorder`, `set_palette`, and the above) are now listed.

## 0.1.6

- Saliency (`NAVEImage`, `NAVESeries`, `NAVEText`) now uses the explanation's own segments: the cosine with
  the class vector is averaged over each segment (or run) of the item's explanation, so the map is constant
  on the segments you see. Before, it fitted its own regions on each item, similar to the explanation's but
  not the same. `regions="levels"` keeps that older behaviour.

## 0.1.5

- The package no longer bundles ViT-Ti/16's weights (the wheel was about 10 MB larger): they download on first
  use (about 11 MB), like the other models' weights.
- `nave_xai.download_weights(model, training)`: download a built-in model's weights ahead, e.g. before working
  offline.
- The source archive leaves the notebooks out (their saved outputs made it 18 MB); they are on GitHub and
  open in Colab.
- Releasing: no weights to fetch before building (`tools/fetch_shipped_weights.py` is gone).

## 0.1.4

- Packaging: the source archive holds the notebooks only, not the data they download or the files they
  write (`.gitignore` excludes those too).
- `notebooks/inspecting/09_causality.ipynb`: concepts' causal effects on predictions, by interventions
  (resampling ablation with a random-token control), against their correlation, for a ResNet50 and a ViT-S/16.
- Docs: the causality notebook in Inspecting models, with a short section on the method.

## 0.1.3

- README: absolute links, so they also work on PyPI.

## 0.1.2

- Default upsampling: `"nearest"` (the paper's blocky maps) for images, series and text.
- The GIMP 3 plugin in `gimp/`, with the package's model graphs (its ViT graph now works on
  onnxruntime 1.20 and newer).
- Animated demo notebooks (`notebooks/animations/`), shown in the notebook and saved as GIFs:
  - `01_vit_blocks.ipynb`: a ViT's patch tokens block by block, with UMAP (the last block or the
    previous one as reference), coloured by the last block's concepts, and optionally the NAVE
    explanation, uncertainty and NAVE saliency of an image at every block, from the block outputs and
    from the attention keys; a section following the artifact tokens;
  - `03` to `10`: augmentation, supervised against self-supervised, an image atlas of the tokens, the
    artifact tokens, a learned shortcut, fine-tuning with CKA, overfitting, class imbalance;
  - sliders (`ipywidgets`) in the ViT and training notebooks;
  - `02_resnet34_training.ipynb`: a ResNet34 trained from scratch on Imagenette, the same views from
    one checkpoint to the next, with the probe accuracy.
- Built-in models: `b0`, the input of block 1 (ResNets: the stem's output; ViTs: patch and position
  embeddings), usable as a layer.
- `animation` extra: `pip install "nave-xai[animation]"` (umap-learn, scikit-image).
- Built-in ViTs: `features="keys"`; summaries: `saliency_range`, `label=`, mean saliency per concept
  when there is no correlation, fixed width.

## 0.1.0

First release.

- `NAVESeries` (time series, 1D CNNs and transformers) and `NAVEText` (one concept per token; spaCy's
  encoder built in with the `text` extra), sharing the projectors, ordering and colours of images.
- Built-in ViTs: `features="keys"` reads the attention keys of the chosen blocks.
- `NAVEImage`: one object for everything. `explain` (fits afresh on the images unless `fit` was called),
  `fit`, `predict`, `fit_predict`, `segment`, `reorder`, `set_palette`, `update_patches`,
  `saliency` and `summarize` (a figure in the style of the paper's Figure 1).
- `ImageExplanation`: the explanation map (`explanation`), the optional `uncertainty`, `K`, and
  `segmentation()` and `border()`.
- Projectors: k-means (exact on all composite pixels, or streamed), Bayesian k-means (Gibbs
  sampling, Dirichlet prior), PCA, or any scikit-learn-style clusterer or projection.
- Groups: one projector per group (the paper's protocol), merged or kept apart; concepts ordered
  and coloured by group.
- Fitted attributes: `prototypes`, `palette`, `patches` (closest and largest cell per concept),
  `classes` (groups or predictions) and `correlation`.
- Ordering: Ward, average or single linkage of the prototypes, or by class; colour families per class.
- Built-in encoders without torch: ViT-Ti/16 (ImageNet weights shipped), ResNet18, ResNet50 and
  ViT-S/16 (random, ImageNet, DINO); PyTorch modules, ONNX files and functions as backbones.
- Large images in windows twice the model's input size, every half window, each pixel from the
  window whose centre is nearest; memory estimates and warnings.
