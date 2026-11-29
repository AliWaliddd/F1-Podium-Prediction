"""Regression tests for text and entity-key normalization."""
import pytest

from milestone3.preprocessing.text_normalizer import (
    compact_alias,
    normalize_alias,
    normalize_text,
)


@pytest.mark.parametrize(("raw", "expected"), [
    ("  HOW   MANY\tPodiums\n?  ", "how many podiums ?"),
    ("Sergio Pérez", "sergio perez"),
    ("Kimi Räikkönen", "kimi raikkonen"),
    ("Pe\u0301rez", "perez"),
    ("Norris’s wins", "norris's wins"),
    ("2014–2021", "2014-2021"),
    ("grid 3, gap −0.25s, podium rate 50%", "grid 3, gap -0.25s, podium rate 50%"),
    ("Before 2020, not after 2020!", "before 2020, not after 2020!"),
    ("Ｍｉａｍｉ GP ２０２４", "miami gp 2024"),
    ("", ""),
])
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected
    assert normalize_text(expected) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("Pérez-Sala", "perez sala"),
    ("bmw_sauber", "bmw sauber"),
    ("  Mercedes-AMG ", "mercedes amg"),
    ("Circuit de Spa-Francorchamps", "circuit de spa francorchamps"),
    ("D’Ambrosio", "d ambrosio"),
    ("...", ""),
])
def test_normalize_alias(raw, expected):
    assert normalize_alias(raw) == expected
    assert normalize_alias(expected) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("Red Bull", "redbull"),
    ("redbull", "redbull"),
    ("Mercedes AMG", "mercedesamg"),
    ("Pérez-Sala", "perezsala"),
])
def test_compact_alias(raw, expected):
    assert compact_alias(raw) == expected
