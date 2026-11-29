"""Regression tests for the shared intent registry."""

from dataclasses import FrozenInstanceError

import pytest

from milestone3.preprocessing.intents import (
    INTENT_REGISTRY,
    Intent,
    Route,
    get_intent_definition,
    get_retrieval_intents,
)


def test_registry_contains_all_twelve_intents():
    assert len(Intent) == 12
    assert set(INTENT_REGISTRY) == set(Intent)


def test_retrieval_routes_exclude_special_intents():
    expected = set(Intent) - {Intent.PODIUM_PREDICTION, Intent.OUT_OF_SCOPE}
    retrieval = get_retrieval_intents()
    assert len(retrieval) == 10
    assert set(retrieval) == expected
    assert all(INTENT_REGISTRY[i].route == Route.GRAPH_RETRIEVAL for i in retrieval)


def test_special_intent_routes():
    assert get_intent_definition(Intent.PODIUM_PREDICTION).route == Route.PREDICTION
    assert get_intent_definition(Intent.OUT_OF_SCOPE).route == Route.REFUSAL
    assert get_intent_definition(Intent.OUT_OF_SCOPE).required_entities == ()


def test_registry_covers_all_seven_graph_categories():
    assert {INTENT_REGISTRY[i].category for i in get_retrieval_intents()} == {
        "Driver performance", "Constructor performance", "Head-to-head",
        "Race and circuit facts", "Qualifying and grid", "Pit stops and strategy",
        "Season and history",
    }


def test_entity_slots_are_unique_and_disjoint():
    for definition in INTENT_REGISTRY.values():
        slots = definition.required_entities + definition.optional_entities
        assert len(slots) == len(set(slots))
        assert definition.description.strip()


def test_required_entity_contract():
    expected = {
        Intent.DRIVER_SEASON_PERFORMANCE: ("driver", "season"),
        Intent.DRIVER_SEASON_PODIUMS: ("driver", "season"),
        Intent.DRIVER_CIRCUIT_WINS: ("driver", "circuit"),
        Intent.CONSTRUCTOR_RELIABILITY: ("constructor", "start_year", "end_year"),
        Intent.TEAMMATE_COMPARISON: ("driver", "second_driver"),
        Intent.RACE_PODIUM: ("race", "season"),
        Intent.DRIVER_POLE_POSITIONS: ("driver", "season"),
        Intent.GRID_POSITION_GAINS: ("race", "season"),
        Intent.FASTEST_PIT_STOP: ("race", "season"),
        Intent.SEASON_DRIVERS: ("season",),
        Intent.PODIUM_PREDICTION: ("driver",),
        Intent.OUT_OF_SCOPE: (),
    }
    for intent, slots in expected.items():
        assert get_intent_definition(intent).required_entities == slots


def test_intent_lookup_returns_registered_definition():
    for intent in Intent:
        assert get_intent_definition(intent) is INTENT_REGISTRY[intent]


def test_intent_definition_is_immutable():
    definition = get_intent_definition(Intent.SEASON_DRIVERS)
    with pytest.raises(FrozenInstanceError):
        definition.description = "Changed"
