"""Vérifie le chargement et le nettoyage."""

import numpy as np

from al_selftrain.data.loader import (
    UNICODE_CODE,
    clean_text,
    comparison_key,
    load_data,
)


def test_clean_text():
    assert clean_text(r"can\u2019t") == "can\u2019t"
    assert clean_text(r"ok \ud83d\ude00") == "ok \U0001f600"
    assert clean_text(r'\""party\""') == '"party"'


def test_comparison_key():
    assert comparison_key("Hello, World!") == comparison_key("hello world")


def test_load_data():
    data = load_data()
    assert len(data.train) == 45_491
    assert len(data.validation) == 2_000
    assert len(data.test) == 12_284
    for split in (data.train, data.validation, data.test):
        assert set(np.unique(split.labels)) == {0, 1, 2}
        assert not any(UNICODE_CODE.search(t) for t in split.texts)
    train_keys = {comparison_key(t) for t in data.train.texts}
    validation_keys = {comparison_key(t) for t in data.validation.texts}
    assert len(train_keys) == len(data.train)
    assert not train_keys & validation_keys
