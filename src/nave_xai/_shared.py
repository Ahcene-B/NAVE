# SPDX-License-Identifier: MIT
"""What NAVEImage, NAVESeries and NAVEText share: projectors per group, ordering and colours."""
import numpy as np

from ._summary import family_palette, prediction_groups
from .clustering import BayesianKMeans, ForeignClusterer, KMeans, as_clusterer


# --------------------------------------------------------------------------
# Several projectors (one per group), side by side
# --------------------------------------------------------------------------
def _shade(rgb, i, n, spread=0.32):
    """The i-th of n shades of an RGB colour (uint8), from darker to lighter."""
    import colorsys
    h, l, s = colorsys.rgb_to_hls(*(np.asarray(rgb, float) / 255))
    t = 0.0 if n == 1 else i / (n - 1) - 0.5
    l = min(0.92, max(0.12, l + spread * t))
    return np.round(np.array(colorsys.hls_to_rgb(h, l, s)) * 255).astype(np.uint8)


class _Stack:
    """Fitted projectors with their concepts side by side, in a chosen order."""

    def __init__(self, projectors, sizes):
        self.projectors, self.sizes = projectors, list(sizes)
        self.order = np.arange(sum(self.sizes))

    def scores(self, X):
        return np.concatenate([p.scores(X) for p in self.projectors], axis=1)[:, self.order]

    @property
    def probabilistic(self):
        return all(isinstance(p, BayesianKMeans) or getattr(p, "kind", None) == "proba" for p in self.projectors)

    @property
    def centroid_based(self):
        """True when concepts are prototypes in composite-pixel space (k-means-like)."""
        return all(isinstance(p, (KMeans, BayesianKMeans)) or
                   (isinstance(p, ForeignClusterer) and p.kind in ("transform", "proba", "means", "predict"))
                   for p in self.projectors)

    @property
    def centroids_(self):
        parts = [getattr(p, "centroids_", None) for p in self.projectors]
        if any(c is None for c in parts):
            return None
        return np.concatenate([np.asarray(c, np.float32) for c in parts])[self.order]


class _Subset:
    """Scores of some concepts only (one group's)."""

    def __init__(self, scorer, cols):
        self.scorer, self.cols = scorer, np.asarray(cols)

    def scores(self, X):
        return self.scorer.scores(X)[:, self.cols]


def _identity(*_):
    return None


class _ConceptsBase:
    """Projectors, concept order and colours, common to every modality.

    Subclasses set `_PER_CONCEPT`: names of attributes indexed by concept (arrays or lists),
    permuted when concepts are renumbered."""

    _PER_CONCEPT = ()

    def _new_projector(self, seed_offset=0):
        spec = self.projector
        algo = as_clusterer(spec, self.k, self.seed + seed_offset, self.bayes_alpha, self.bayes_iter,
                            self.bayes_burn_in)
        if isinstance(spec, (str, type(None))) or seed_offset == 0:
            return algo
        from .clustering import fresh_copy
        return fresh_copy(algo, self.seed + seed_offset)

    def _set_projectors(self, projectors, sizes, labels, groups, merge_groups):
        self._stack = _Stack(projectors, sizes)
        self._group_labels = labels
        self._merged = merge_groups or groups is None
        self._concept_group = np.repeat(np.arange(len(labels)), sizes)
        self.prototypes = self._stack.centroids_
        self._weights = None if not all(isinstance(p, BayesianKMeans) for p in projectors) else \
            np.concatenate([p.weights_ * (np.sum(groups == g) / len(groups) if g is not None else 1.0)
                            for p, g in zip(projectors, labels)])

    def _finish_fit(self, groups, reorder):
        """Order the concepts (by group first, if any) and colour them."""
        K = sum(self._stack.sizes)
        if reorder is not None and self.prototypes is not None:
            if groups is not None:
                self._order_by(self._concept_group, reorder)
            else:
                from .hierarchy import concept_order
                self._apply_order(concept_order(self.prototypes, self._sizes, reorder)[0])
        self.palette = family_palette(self._concept_group, "lightness", 0.5) if groups is not None \
            else self._default_palette(K)

    @staticmethod
    def _default_palette(K):
        from ._draw import make_palette
        return make_palette(K, "Spectral")

    def _apply_order(self, order, keep_colors=True):
        order = np.asarray(order)
        self._stack.order = self._stack.order[order]
        self.prototypes = None if self.prototypes is None else self.prototypes[order]
        self._weights = None if self._weights is None else self._weights[order]
        self._sizes = self._sizes[order]
        self._concept_group = self._concept_group[order]
        self._proportions = self._proportions[:, order]
        for name in self._PER_CONCEPT:                 # modality-specific per-concept attributes
            value = getattr(self, name, None)
            if value is not None:
                setattr(self, name, value[order] if isinstance(value, np.ndarray) else [value[o] for o in order])
        if self.correlation is not None:
            self.correlation = self.correlation[order]
        if keep_colors and self.palette is not None:
            self.palette = self.palette[order]

    def _order_by(self, groups, method):
        """Concepts by group (in group order, -1 last), then by a dendrogram within each group."""
        from .hierarchy import concept_order
        groups = np.asarray(groups)
        order, new_groups = [], []
        for g in [g for g in dict.fromkeys(sorted(set(groups.tolist()))) if g >= 0] + [-1]:
            members = np.nonzero(groups == g)[0]
            if not len(members):
                continue
            sub = concept_order(self.prototypes[members], self._sizes[members], method)[0] \
                if method is not None else np.arange(len(members))
            order += members[sub].tolist()
            new_groups += [g] * len(members)
        self._apply_order(np.array(order))
        return np.array(new_groups)

    def reorder(self, method="ward", by=None, threshold=0.1, recolor=False, color_vary="lightness",
                color_spread=0.5):
        """Renumber the concepts. Changes this explainer; returns it.

        method : "ward", "average", "single" (dendrogram of the prototypes, weighted by concept
            size), or a list giving the new order (new id i = old id method[i])
        by : None (one dendrogram) or "classes": grouped under the class they correlate with most
            (classes in `classes` order, concepts below `threshold` unassigned and last), then a
            dendrogram within each class
        threshold : minimum correlation to join a class
        recolor : False (colours follow their concepts) or True (a new palette for the new order:
            with by="classes" one colour per class, shades within it; else the Spectral gradient)
        color_vary : "lightness", "saturation", "hue", or a list of these (shades within a class)
        color_spread : how far the shades go, 0 to 1
        """
        from ._draw import make_palette
        from .hierarchy import concept_order
        self._check_fitted()
        K = len(self.palette)
        if not isinstance(method, str) and method is not None:
            order = np.asarray(method)
            if sorted(order.tolist()) != list(range(K)):
                raise ValueError(f"A custom order must be a permutation of 0..{K - 1}.")
            self._apply_order(order)
            if recolor:
                self.palette = make_palette(K, "Spectral")
            return self
        if self.prototypes is None:
            raise ValueError("This projector has no prototypes to order.")
        if by is None:
            self._apply_order(concept_order(self.prototypes, self._sizes, method)[0])
            if recolor:
                self.palette = make_palette(K, "Spectral")
        elif by == "classes":
            if self.correlation is None:
                raise ValueError("reorder(by='classes') needs classes: fit with groups, or with a model that "
                                 "predicts classes (or classifier=), on at least two images.")
            groups = self._order_by(prediction_groups(self.correlation, threshold), method)
            if recolor:
                self.palette = family_palette(groups, color_vary, color_spread)
        else:
            raise ValueError("by must be None or 'classes'.")
        return self

    def set_palette(self, palette):
        """Concept colours: a (K, 3) uint8 array or a matplotlib colormap name ("tab20", "ordered", ...)."""
        from ._draw import make_palette
        self._check_fitted()
        K = len(self.palette)
        if isinstance(palette, str):
            self.palette = make_palette(K, palette)
        else:
            palette = np.asarray(palette, np.uint8)
            if palette.shape != (K, 3):
                raise ValueError(f"palette must have shape ({K}, 3).")
            self.palette = palette
        return self

    def _check_fitted(self):
        if self._stack is None:
            raise RuntimeError("Fit first: fit(images) (or explain(image)).")

    # -- the fitted projectors, and changing them ------------------------------------------
    @property
    def projectors_(self):
        """The fitted projectors: one per group (one without groups), in fitting order.

        Their concepts are numbered differently from the explanations': concept `c` of an
        explanation is concept `concept_order_[c]` of the projectors side by side. To change the
        concepts, replace a projector (`explainer.projectors_[0] = my_kmeans`) or edit it (e.g. its
        `centroids_`), then call `update_concepts`.
        """
        self._check_fitted()
        return self._stack.projectors

    @property
    def concept_order_(self):
        """For every explanation concept, its index among the projectors' concepts side by side."""
        self._check_fitted()
        return self._stack.order.copy()

    def composite_features(self, items, concept=None, sample=None, seed=None):
        """The composite features NAVE clusters, one row per pixel (or step, or token) of `items`.

        concept : None (every row) or a concept id: only the rows assigned to it
        sample : None (every row) or a maximum number of rows, drawn at random
        Returns an (n, D) float32 array: what a projector is fitted on, e.g. to refine a concept.
        """
        self._check_fitted()
        rows = []
        for X in self._feature_chunks(self._as_list(items)):
            X = np.asarray(X, np.float32)
            if concept is not None:
                X = X[self._stack.scores(X).argmax(1) == concept]
            if len(X):
                rows.append(X)
        if not rows:
            dim = self.prototypes.shape[1] if self.prototypes is not None else 0
            return np.zeros((0, dim), np.float32)
        X = np.concatenate(rows)
        if sample is not None and len(X) > sample:
            rng = np.random.default_rng(self.seed if seed is None else seed)
            X = X[np.sort(rng.choice(len(X), sample, replace=False))]
        return X

    def update_concepts(self, items=None, groups=None, reorder="ward"):
        """Bring the explainer in line with its projectors, after one was replaced or edited.

        Reads every projector's number of concepts (from its `centroids_`, else by scoring one row of
        `items`), then updates K, the prototypes, the concept order (`reorder`) and the colours (a new
        palette). With `items`, the concepts' sizes, patches, classes, correlation and uncertainty are
        recomputed on them (pass `groups` if the explainer was fitted with groups); without, they are
        cleared until the next `update_concepts(items)`. Returns the explainer.
        """
        self._check_fitted()
        items = None if items is None else self._as_list(items)
        projectors = list(self._stack.projectors)
        sizes, probe = [], None
        for p in projectors:
            c = getattr(p, "centroids_", None)
            if c is not None:
                sizes.append(len(c))
                continue
            if items is None:
                raise ValueError("A projector has no centroids_: pass items= so that its number of concepts "
                                 "can be read.")
            if probe is None:
                probe = np.asarray(next(iter(self._feature_chunks(items[:1]))), np.float32)[:1]
            sizes.append(p.scores(probe).shape[1])
        with_groups = self._group_labels != [None] and not self._merged
        self._stack = _Stack(projectors, sizes)
        self._concept_group = np.repeat(np.arange(len(self._group_labels)), sizes)
        self.prototypes = self._stack.centroids_
        self._weights = np.concatenate([np.asarray(p.weights_, float) for p in projectors]) \
            if all(isinstance(p, BayesianKMeans) for p in projectors) else None
        K = sum(sizes)
        self._sizes, self._proportions = np.ones(K), np.zeros((0, K))
        for name in self._PER_CONCEPT:
            setattr(self, name, None)
        self.correlation = self.palette = None            # a new palette comes with the new order
        if items is not None:
            self._rescan(items, None if groups is None else np.asarray(groups))
        self._finish_fit(np.asarray(groups) if groups is not None else (True if with_groups else None), reorder)
        return self

    def split(self, concept, k=2, items=None, groups=None, sample=None, seed=None, reorder="ward",
              keep_colors=True):
        """Refine one concept into `k`: k-means on the rows of `items` assigned to it.

        The concept's centroid is replaced by the `k` new ones in its (k-means) projector, then
        `update_concepts(items, groups, reorder)` renumbers the concepts and recomputes their
        statistics. K grows by k - 1. Returns the explainer.

        sample : at most this many rows for the new k-means (default: the explainer's sample_size)
        keep_colors : True (the other concepts keep their colours, the new ones are shades of the
            split concept's) or False (a new palette)
        Every row still goes to its nearest centroid, so a few rows of neighbouring concepts can move
        to the new ones. With a Bayesian k-means projector, the mixture weights are then re-estimated by
        one E-step on the projector's rows (the shared variance is kept). For other projectors, replace
        the projector yourself and call `update_concepts`.
        """
        from .clustering import KMeans
        self._check_fitted()
        if items is None:
            raise ValueError("split needs items: the images (series, texts) whose rows of the concept are refined.")
        K = len(self._stack.order)
        if not 0 <= concept < K:
            raise ValueError(f"concept must be between 0 and {K - 1}.")
        raw = int(self._stack.order[concept])
        bounds = np.cumsum([0] + list(self._stack.sizes))
        pi = int(np.searchsorted(bounds, raw, side="right") - 1)
        j = raw - int(bounds[pi])
        proj = self._stack.projectors[pi]
        bayesian = isinstance(proj, BayesianKMeans)
        if not (isinstance(proj, KMeans) or bayesian) or proj.centroids_ is None:
            raise ValueError("split works with k-means and Bayesian k-means projectors; for others, replace "
                             "the projector yourself and call update_concepts().")
        X = self.composite_features(items, concept=concept, sample=sample or self.sample_size, seed=seed)
        if len(X) < k:
            raise ValueError(f"Only {len(X)} rows of concept {concept} in these items: fewer than k={k}.")
        sub = KMeans(k, seed=self.seed if seed is None else seed).fit(X)
        # where every concept's row lands among the projectors once the centroid is replaced
        old_palette, old_order, old_sizes = self.palette.copy(), self._stack.order.copy(), list(self._stack.sizes)
        new_sizes = list(old_sizes); new_sizes[pi] += k - 1
        new_bounds = np.cumsum([0] + new_sizes)
        def new_raw(r):
            p = int(np.searchsorted(bounds, r, side="right") - 1)
            local = r - int(bounds[p])
            if p == pi:
                local -= int(local > j)
            return int(new_bounds[p]) + local
        moved = {c: new_raw(int(old_order[c])) for c in range(K) if c != concept}
        subs = [int(new_bounds[pi]) + old_sizes[pi] - 1 + s for s in range(k)]
        if bayesian:
            # the projector's rows: those whose concept, before the split, belongs to this projector
            rows = self.composite_features(items, sample=sample or self.sample_size, seed=seed)
            mine = (self._stack.order[self._stack.scores(rows).argmax(1)] >= bounds[pi]) & \
                   (self._stack.order[self._stack.scores(rows).argmax(1)] < bounds[pi + 1])
            rows = rows[mine]
            share = sub.counts_ / max(sub.counts_.sum(), 1.0)
            proj.weights_ = np.concatenate([np.delete(proj.weights_, j), proj.weights_[j] * share])
            proj.centroids_ = np.concatenate([np.delete(proj.centroids_, j, axis=0), sub.centroids_]).astype(np.float32)
            if len(rows):                     # one E-step: responsibilities with the new centroids, then weights
                s = proj.scores(rows).astype(np.float64)
                r = np.exp(s - s.max(1, keepdims=True))
                r /= r.sum(1, keepdims=True)
                w = r.mean(0)
                proj.weights_ = np.maximum(w, 1e-12) / np.maximum(w, 1e-12).sum()
            proj.k_used_ = len(proj.centroids_)
        else:
            proj.centroids_ = np.concatenate([np.delete(proj.centroids_, j, axis=0), sub.centroids_]).astype(np.float32)
            if proj.counts_ is not None:
                proj.counts_ = np.concatenate([np.delete(proj.counts_, j), sub.counts_])
            proj.k = len(proj.centroids_)
        self.update_concepts(items, groups=groups, reorder=reorder)
        if keep_colors:
            where = np.empty(len(self._stack.order), int)
            where[self._stack.order] = np.arange(len(self._stack.order))      # projector row -> concept id
            palette = np.zeros((len(where), 3), np.uint8)
            for c, r in moved.items():
                palette[where[r]] = old_palette[c]
            for s, r in enumerate(subs):
                palette[where[r]] = _shade(old_palette[concept], s, k)
            self.palette = palette
        return self

