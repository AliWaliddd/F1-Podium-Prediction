"""Regression checks against the real, unchanged Milestone 2 CSV files."""
import pytest

from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.schemas import EntityType


@pytest.fixture(scope="module")
def catalog():
    return EntityCatalog()


@pytest.mark.parametrize("kind,count", [
    (EntityType.DRIVER, 861), (EntityType.CONSTRUCTOR, 212),
    (EntityType.CIRCUIT, 77), (EntityType.RACE, 1125),
])
def test_counts(catalog, kind, count):
    assert catalog.count(kind) == count


@pytest.mark.parametrize("mention,expected", [
    ("Lewis Hamilton", 1), ("leclerc", 844), ("NORRIS", 846),
    ("Sergio Perez", 815), ("Sergio Pérez", 815), ("HAM", 1),
])
def test_driver_aliases(catalog, mention, expected):
    assert [r.id for r in catalog.lookup(EntityType.DRIVER, mention)] == [expected]


@pytest.mark.parametrize("mention,expected", [
    ("Hamilton", {1, 708}), ("Schumacher", {23, 30, 854}),
    ("Verstappen", {50, 830}),
])
def test_ambiguous_surnames(catalog, mention, expected):
    assert {r.id for r in catalog.lookup(EntityType.DRIVER, mention)} == expected


@pytest.mark.parametrize("mention,expected", [
    ("redbull", 9), ("Red Bull Racing", 9), ("Mercedes-AMG", 131),
    ("mercedesamg", 131), ("Alpine", 214), ("Renault", 4),
])
def test_constructor_aliases(catalog, mention, expected):
    assert [r.id for r in catalog.lookup(EntityType.CONSTRUCTOR, mention)] == [expected]


@pytest.mark.parametrize("mention,expected", [
    ("Silverstone", 9), ("Monza", 14), ("Montreal", 7),
    ("Interlagos", 18), ("COTA", 69), ("Lusail", 78),
])
def test_circuit_aliases(catalog, mention, expected):
    assert [r.id for r in catalog.lookup(EntityType.CIRCUIT, mention)] == [expected]


def test_ambiguous_circuit_location(catalog):
    assert {r.id for r in catalog.lookup(EntityType.CIRCUIT, "Barcelona")} == {49, 67}


def test_race_name_year(catalog):
    candidates = catalog.lookup_races("Miami GP", 2024)
    assert len(candidates) == 1
    assert candidates[0].id == 1126
    assert candidates[0].name == "2024 Miami Grand Prix"
    assert catalog.lookup_races("2024 Miami GP") == candidates
    record = catalog.race_record(1126)
    assert record.year == 2024 and record.circuit_id == 79
    assert record.grand_prix_name == "Miami Grand Prix"


def test_race_without_year_keeps_candidates(catalog):
    assert {catalog.race_record(r.id).year for r in catalog.lookup_races("Miami GP")} == {2022, 2023, 2024}


def test_circuit_can_host_two_races_in_one_year(catalog):
    assert {r.id for r in catalog.races_at_circuit(9, 2020)} == {1034, 1035}


def test_unknown_and_missing_values(catalog):
    assert catalog.lookup(EntityType.DRIVER, "") == ()
    assert catalog.lookup(EntityType.DRIVER, r"\N") == ()
    assert catalog.lookup(EntityType.DRIVER, "not a driver") == ()
    assert catalog.lookup_races("Miami GP", 2025) == ()
    assert catalog.get(EntityType.DRIVER, -1) is None
    assert catalog.race_record(-1) is None


def test_alias_index_keeps_collisions_and_compact_keys(catalog):
    assert {r.id for r in catalog.alias_index(EntityType.DRIVER)["hamilton"]} == {1, 708}
    assert catalog.alias_index(EntityType.CONSTRUCTOR)["redbull"][0].id == 9
    with pytest.raises(TypeError):
        catalog.alias_index(EntityType.DRIVER)["fake"] = ()


def test_missing_source_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="drivers.csv"):
        EntityCatalog(tmp_path)
