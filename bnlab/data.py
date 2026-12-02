"""Synthetic multi-class image data and simulated card partitions.

The data are tiny 3x16x16 images rendered with class-specific colour prototypes
and geometric patterns plus noise / brightness jitter, so a small CNN can learn
them quickly on CPU while the class composition of each simulated card's shard
strongly affects batch-normalisation statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

NUM_CLASSES = 10
IMG_SIZE = 16
CHANNELS = 3

# Per-class pattern ids (one of 10 simple renderers).
PATTERN_NAMES = [
    "circle", "rect", "triangle", "hbar", "vbar",
    "ring", "cross", "diag", "checker", "half",
]


def _class_colors(num_classes: int, rng: np.random.Generator) -> np.ndarray:
    """Distinct RGB prototypes spread around the hue wheel with jitter."""
    hues = np.linspace(0.0, 1.0, num_classes, endpoint=False) + rng.uniform(-0.03, 0.03, num_classes)
    colors = np.zeros((num_classes, 3), dtype=np.float32)
    for i, h in enumerate(hues):
        # HSV -> RGB (s=0.75, v=0.9)
        h = h % 1.0
        c = 0.9 * 0.75
        x = c * (1.0 - abs((h * 6.0) % 2.0 - 1.0))
        m = 0.9 - c
        if h < 1 / 6:
            r, g, b = c, x, 0.0
        elif h < 2 / 6:
            r, g, b = x, c, 0.0
        elif h < 3 / 6:
            r, g, b = 0.0, c, x
        elif h < 4 / 6:
            r, g, b = 0.0, x, c
        elif h < 5 / 6:
            r, g, b = x, 0.0, c
        else:
            r, g, b = c, 0.0, x
        colors[i] = np.array([r + m, g + m, b + m], dtype=np.float32)
    return colors


def _render_pattern(kind: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Return a float mask in [0,1], shape (size, size), for one pattern."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size / 2.0 + rng.uniform(-1.2, 1.2, size=2)
    r = rng.uniform(4.2, 6.0)
    m = np.zeros((size, size), dtype=np.float32)
    if kind == 0:  # filled circle
        m[((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2] = 1.0
    elif kind == 1:  # rectangle
        w, h = rng.uniform(6, 9), rng.uniform(5, 8)
        x0, x1 = int(cx - w / 2), int(cx + w / 2)
        y0, y1 = int(cy - h / 2), int(cy + h / 2)
        m[max(y0, 0):min(y1, size), max(x0, 0):min(x1, size)] = 1.0
    elif kind == 2:  # triangle
        h = rng.uniform(8, 11)
        ytop = cy - h / 2
        for y in range(size):
            t = (y - ytop) / max(h, 1e-6)
            if 0 <= t <= 1:
                half_w = r * 0.9 * t + 0.5
                m[y, int(cx - half_w):int(cx + half_w) + 1] = 1.0
    elif kind == 3:  # horizontal bars
        for k in range(3):
            y0 = int(2 + k * 5 + rng.integers(-1, 2))
            m[y0:y0 + 2, 2:size - 2] = 1.0
    elif kind == 4:  # vertical bars
        for k in range(3):
            x0 = int(2 + k * 5 + rng.integers(-1, 2))
            m[2:size - 2, x0:x0 + 2] = 1.0
    elif kind == 5:  # ring
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        m[(d <= r) & (d >= r - 1.8)] = 1.0
    elif kind == 6:  # cross
        t = 2
        m[int(cy) - t:int(cy) + t + 1, 2:size - 2] = 1.0
        m[2:size - 2, int(cx) - t:int(cx) + t + 1] = 1.0
    elif kind == 7:  # diagonal stripe
        m[np.abs((xx - yy) - rng.uniform(-2, 2)) <= 1.6] = 1.0
    elif kind == 8:  # checker block
        for y in range(0, size, 4):
            for x in range(0, size, 4):
                if ((x // 4) + (y // 4)) % 2 == 0:
                    m[y:y + 4, x:x + 4] = 1.0
    else:  # half split
        m[:, : int(cx)] = 1.0
    return m


def generate_dataset(
    n_train_per_class: int = 256,
    n_val_per_class: int = 64,
    n_test_per_class: int = 64,
    seed: int = 20260303,
    image_size: int = IMG_SIZE,
    train_noise: float = 0.10,
    eval_noise: float = 0.07,
    brightness_jitter: float = 0.30,
) -> Dict[str, np.ndarray]:
    """Build train/val/test synthetic arrays.

    Returns dict with keys train_x [N,3,S,S] float32 (standardised with train
    statistics), train_y, val_x, val_y, test_x, test_y, plus meta.

    ``train_noise`` / ``eval_noise`` control additive Gaussian noise and
    ``brightness_jitter`` the per-image gain spread; higher values make the
    classification task (and therefore BN-statistics sensitivity) stronger.
    """
    rng = np.random.default_rng(seed)
    colors = _class_colors(NUM_CLASSES, rng)

    def build(n_per_class: int, noise: float) -> tuple[np.ndarray, np.ndarray]:
        n_total = n_per_class * NUM_CLASSES
        x = np.zeros((n_total, CHANNELS, image_size, image_size), dtype=np.float32)
        y = np.zeros(n_total, dtype=np.int64)
        idx = 0
        for cl in range(NUM_CLASSES):
            for _ in range(n_per_class):
                img = np.zeros((CHANNELS, image_size, image_size), dtype=np.float32)
                mask = _render_pattern(cl % 10, image_size, rng)
                # background: dark-ish class colour with spatial gradient
                bg = colors[cl] * rng.uniform(0.10, 0.22)
                bg_img = bg[:, None, None] * (0.7 + 0.3 * np.linspace(0, 1, image_size)[None, :, None])
                bg_img = np.broadcast_to(bg_img, (CHANNELS, image_size, image_size)).copy()
                # foreground: bright version of the class colour / white-ish
                fg = np.clip(colors[cl] * rng.uniform(1.0, 1.28) + 0.15, 0, 1)
                for c in range(CHANNELS):
                    img[c] = bg_img[c] * (1 - mask) + fg[c] * mask
                # per-image brightness / contrast jitter (class-conditional shifts
                # give BN statistics something real to estimate)
                gain = rng.uniform(1.0 - brightness_jitter, 1.0 + brightness_jitter)
                img = np.clip(img * gain + rng.uniform(-0.06, 0.06), 0.0, 1.0)
                img += rng.normal(0.0, noise, img.shape).astype(np.float32)
                x[idx] = np.clip(img, 0.0, 1.0)
                y[idx] = cl
                idx += 1
        return x, y

    train_x, train_y = build(n_train_per_class, noise=train_noise)
    val_x, val_y = build(n_val_per_class, noise=eval_noise)
    test_x, test_y = build(n_test_per_class, noise=eval_noise)

    # Standardise with training-set per-channel mean/std.
    mean = train_x.mean(axis=(0, 2, 3), keepdims=True)
    std = train_x.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    train_x = (train_x - mean) / std
    val_x = (val_x - mean) / std
    test_x = (test_x - mean) / std

    # Shuffle the arrays so any sequential chunked pass is class-mixed
    # (generation was class-by-class).
    perm_tr = rng.permutation(len(train_y))
    perm_va = rng.permutation(len(val_y))
    perm_te = rng.permutation(len(test_y))
    train_x, train_y = train_x[perm_tr], train_y[perm_tr]
    val_x, val_y = val_x[perm_va], val_y[perm_va]
    test_x, test_y = test_x[perm_te], test_y[perm_te]

    return {
        "train_x": train_x.astype(np.float32),
        "train_y": train_y,
        "val_x": val_x.astype(np.float32),
        "val_y": val_y,
        "test_x": test_x.astype(np.float32),
        "test_y": test_y,
        "mean": mean.reshape(-1).astype(np.float32),
        "std": std.reshape(-1).astype(np.float32),
        "colors": colors.astype(np.float32),
        "pattern_names": np.array(PATTERN_NAMES),
        "num_classes": NUM_CLASSES,
        "image_size": image_size,
    }


def class_index_map(y: np.ndarray, num_classes: int = NUM_CLASSES) -> List[np.ndarray]:
    """class -> array of global sample indices."""
    return [np.where(y == c)[0].astype(np.int64) for c in range(num_classes)]


def make_card_class_maps(
    num_classes: int,
    num_cards: int,
    concentration_k: int,
    seed: int = 0,
) -> List[List[int]]:
    """Assign classes to simulated cards.

    concentration_k = target number of classes each card may sample from.
      * k >= num_classes  -> every card sees every class ("uniform").
      * small k (1..4)    -> each card sees only a few classes ("skewed"),
                             while every class is still covered by >=1 card so
                             the global batch / shared weights see all classes.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_classes).tolist()
    k = max(1, min(int(concentration_k), num_classes))
    maps: List[set] = [set() for _ in range(num_cards)]
    # Guarantee full class coverage, round-robin.
    for i, cl in enumerate(perm):
        maps[i % num_cards].add(int(cl))
    # Fill cards up to k classes.
    for c in range(num_cards):
        for cl in perm:
            if len(maps[c]) >= k:
                break
            maps[c].add(int(cl))
    return [sorted(m) for m in maps]


@dataclass
class BatchSequence:
    """Pre-generated canonical global batches for one experiment family.

    Sample order inside each batch is card-major, then accumulation-micro major,
    then sample: index = ((c * A + a) * b + j). The BN layout plan relies on this
    exact ordering.
    """

    batches: List[np.ndarray]
    card_of_sample: np.ndarray
    micro_of_sample: np.ndarray
    card_maps: List[List[int]]
    num_cards: int
    per_card_batch: int
    accum_steps: int

    @property
    def global_batch(self) -> int:
        return self.num_cards * self.per_card_batch * self.accum_steps

    def __len__(self) -> int:
        return len(self.batches)


def build_batch_sequence(
    data: Dict[str, np.ndarray],
    num_cards: int,
    per_card_batch: int,
    accum_steps: int,
    card_maps: Sequence[Sequence[int]],
    steps: int,
    seed: int,
    balanced: bool = True,
) -> BatchSequence:
    """Draw `steps` global batches following the simulated card partition."""
    rng = np.random.default_rng(seed)
    cidx = class_index_map(data["train_y"], int(data["num_classes"]))
    n_classes = int(data["num_classes"])
    b, A, N = per_card_batch, accum_steps, num_cards
    G = N * b * A
    batches: List[np.ndarray] = []
    card_of = np.empty(G, dtype=np.int64)
    micro_of = np.empty(G, dtype=np.int64)

    for _ in range(steps):
        batch = np.empty(G, dtype=np.int64)
        pos = 0
        for c in range(N):
            classes = [cl for cl in card_maps[c] if len(cidx[cl]) > 0]
            for a in range(A):
                n = b
                micro = np.empty(n, dtype=np.int64)
                if balanced and len(classes) > 1:
                    # Class-balanced round-robin draw within the card.  A random
                    # per-micro offset makes different cards / steps cover all
                    # classes even when n < len(classes).
                    start = int(rng.integers(len(classes)))
                    class_pick = [classes[(start + j) % len(classes)] for j in range(n)]
                    for j, cl in enumerate(class_pick):
                        pool = cidx[cl]
                        micro[j] = pool[int(rng.integers(len(pool)))]
                    rng.shuffle(micro)
                else:
                    pool = np.concatenate([cidx[cl] for cl in classes])
                    if len(pool) >= n:
                        micro = pool[rng.choice(len(pool), size=n, replace=False)]
                    else:
                        micro = pool[rng.choice(len(pool), size=n, replace=True)]
                batch[pos:pos + n] = micro
                card_of[pos:pos + n] = c
                micro_of[pos:pos + n] = a
                pos += n
        batches.append(batch)
    return BatchSequence(
        batches=batches,
        card_of_sample=card_of,
        micro_of_sample=micro_of,
        card_maps=[list(m) for m in card_maps],
        num_cards=N,
        per_card_batch=b,
        accum_steps=A,
    )


def build_iid_batches(
    data: Dict[str, np.ndarray],
    batch_size: int,
    steps: int,
    seed: int,
) -> List[np.ndarray]:
    """Ordinary i.i.d. batches for the literal single-card reference anchor."""
    rng = np.random.default_rng(seed)
    n = len(data["train_y"])
    return [rng.integers(0, n, size=batch_size).astype(np.int64) for _ in range(steps)]


def iter_array_chunks(x: np.ndarray, y: np.ndarray, batch_size: int = 256):
    """Yield torch tensors in chunks (eval / oracle passes)."""
    import torch

    for s in range(0, len(x), batch_size):
        yield torch.from_numpy(x[s:s + batch_size]), torch.from_numpy(y[s:s + batch_size])
