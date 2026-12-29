import numpy as np
import pytest

from al_selftrain.data.loader import load_data
from al_selftrain.data.pool import Pool
from al_selftrain.schema.data import Split


def _make_split(n_per_class: int = 40) -> Split:
    texts = [f"tweet_{i}" for i in range(n_per_class * 3)]
    labels = np.concatenate([
        np.zeros(n_per_class, dtype=np.int64),
        np.ones(n_per_class, dtype=np.int64),
        np.full(n_per_class, 2, dtype=np.int64),
    ])
    return Split(texts=texts, labels=labels)


def test_from_split_stratified_and_disjoint() -> None:
    split = _make_split(n_per_class=40)
    pool = Pool.from_split(split, initial_size=30, seed=42, stratified=True)

    assert len(pool.labeled) == 30
    assert len(pool.unlabeled) == len(split) - 30

    # Invariants de partition : disjoints et union complète
    assert np.intersect1d(pool.labeled, pool.unlabeled).size == 0
    union = np.sort(np.concatenate([pool.labeled, pool.unlabeled]))
    np.testing.assert_array_equal(union, np.arange(len(split), dtype=np.int64))

    # Équilibre des classes dans L_0 (10 par classe pour 30 exemples / 3 classes)
    init_labels = split.labels[pool.labeled]
    counts = np.bincount(init_labels, minlength=3)
    np.testing.assert_array_equal(counts, np.array([10, 10, 10]))


def test_from_split_reproducible_seed() -> None:
    split = _make_split(n_per_class=30)
    pool_a = Pool.from_split(split, initial_size=19, seed=123, stratified=True)
    pool_b = Pool.from_split(split, initial_size=19, seed=123, stratified=True)

    np.testing.assert_array_equal(pool_a.labeled, pool_b.labeled)
    np.testing.assert_array_equal(pool_a.unlabeled, pool_b.unlabeled)
    assert np.bincount(split.labels[pool_a.labeled], minlength=3).sum() == 19


def test_acquire_moves_indices_and_clears_pseudo_labels() -> None:
    split = _make_split(n_per_class=20)
    pool = Pool.from_split(split, initial_size=12, seed=42, stratified=True)

    candidates = pool.unlabeled[:4]
    probs = np.array([
        [0.95, 0.03, 0.02],
        [0.10, 0.88, 0.02],
        [0.50, 0.40, 0.10],
        [0.02, 0.05, 0.93],
    ])
    pool.set_hard_pseudo_labels(
        candidate_indices=candidates,
        probs=probs,
        confidence_threshold=0.85,
        max_per_round=2,
    )
    assert pool.pseudo_indices.size == 2

    queried = pool.unlabeled[:2].copy()
    prev_labeled_size = pool.labeled.size
    pool.acquire(queried)

    assert pool.labeled.size == prev_labeled_size + 2
    assert np.intersect1d(pool.labeled, pool.unlabeled).size == 0
    assert pool.pseudo_indices.size == 0
    assert pool.pseudo_labels.size == 0


def test_acquire_rejects_duplicates_and_out_of_pool() -> None:
    split = _make_split(n_per_class=20)
    pool = Pool.from_split(split, initial_size=12, seed=42, stratified=True)

    dup = np.array([pool.unlabeled[0], pool.unlabeled[0]])
    with pytest.raises(ValueError, match="Doublons"):
        pool.acquire(dup)

    already_labeled = np.array([pool.labeled[0]])
    with pytest.raises(ValueError, match="unlabeled_indices"):
        pool.acquire(already_labeled)


def test_training_arrays_tracks_pseudo_mask() -> None:
    split = _make_split(n_per_class=20)
    pool = Pool.from_split(split, initial_size=9, seed=42, stratified=True)

    candidates = pool.unlabeled[:3]
    probs = np.array([
        [0.92, 0.05, 0.03],
        [0.40, 0.35, 0.25],  # sous le seuil
        [0.01, 0.04, 0.95],
    ])
    pool.set_hard_pseudo_labels(
        candidate_indices=candidates,
        probs=probs,
        confidence_threshold=0.90,
        max_per_round=5,
    )

    texts, labels, is_pseudo = pool.training_arrays(split, include_pseudo=True)
    assert len(texts) == len(labels) == len(is_pseudo) == 9 + 2
    assert int(is_pseudo.sum()) == 2
    assert int((~is_pseudo).sum()) == 9


def test_random_start_has_three_classes() -> None:
    train = load_data().train
    for seed in range(5):
        pool = Pool.from_split(train, 100, seed, stratified=False)
        assert set(train.labels[pool.labeled]) == {0, 1, 2}
