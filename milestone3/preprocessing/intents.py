from dataclasses import dataclass
from enum import Enum


class Intent(str, Enum):
    DRIVER_SEASON_PERFORMANCE = "DRIVER_SEASON_PERFORMANCE"
    DRIVER_SEASON_PODIUMS = "DRIVER_SEASON_PODIUMS"
    DRIVER_CIRCUIT_WINS = "DRIVER_CIRCUIT_WINS"
    CONSTRUCTOR_RELIABILITY = "CONSTRUCTOR_RELIABILITY"
    TEAMMATE_COMPARISON = "TEAMMATE_COMPARISON"
    RACE_PODIUM = "RACE_PODIUM"
    DRIVER_POLE_POSITIONS = "DRIVER_POLE_POSITIONS"
    GRID_POSITION_GAINS = "GRID_POSITION_GAINS"
    FASTEST_PIT_STOP = "FASTEST_PIT_STOP"
    SEASON_DRIVERS = "SEASON_DRIVERS"

    PODIUM_PREDICTION = "PODIUM_PREDICTION"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class Route(str, Enum):
    GRAPH_RETRIEVAL = "GRAPH_RETRIEVAL"
    PREDICTION = "PREDICTION"
    REFUSAL = "REFUSAL"


@dataclass(frozen=True)
class IntentDefinition:
    description: str
    category: str
    required_entities: tuple[str, ...]
    optional_entities: tuple[str, ...] = ()
    route: Route = Route.GRAPH_RETRIEVAL


INTENT_REGISTRY: dict[Intent, IntentDefinition] = {

    Intent.DRIVER_SEASON_PERFORMANCE: IntentDefinition(
        description=(
            "Retrieve a driver's Grand Prix points "
            "and race wins in a specific season."
        ),
        category="Driver performance",
        required_entities=("driver", "season"),
    ),

    Intent.DRIVER_SEASON_PODIUMS: IntentDefinition(
        description=(
            "Count a driver's podium finishes "
            "in a specific season."
        ),
        category="Driver performance",
        required_entities=("driver", "season"),
    ),

    Intent.DRIVER_CIRCUIT_WINS: IntentDefinition(
        description=(
            "Count a driver's race wins at a circuit, "
            "optionally restricted to a year range."
        ),
        category="Driver performance",
        required_entities=("driver", "circuit"),
        optional_entities=("start_year", "end_year"),
    ),

    Intent.CONSTRUCTOR_RELIABILITY: IntentDefinition(
        description=(
            "Calculate a constructor's classified "
            "finish rate over a specified period."
        ),
        category="Constructor performance",
        required_entities=(
            "constructor",
            "start_year",
            "end_year",
        ),
    ),

    Intent.TEAMMATE_COMPARISON: IntentDefinition(
        description=(
            "Compare two drivers in shared races "
            "where they represented the same constructor."
        ),
        category="Head-to-head",
        required_entities=("driver", "second_driver"),
        optional_entities=(
            "constructor",
            "start_year",
            "end_year",
        ),
    ),

    Intent.RACE_PODIUM: IntentDefinition(
        description=(
            "Retrieve the winner and top-three "
            "finishers of a particular race."
        ),
        category="Race and circuit facts",
        required_entities=("race", "season"),
    ),

    Intent.DRIVER_POLE_POSITIONS: IntentDefinition(
        description=(
            "Count a driver's qualifying pole "
            "positions in a specific season."
        ),
        category="Qualifying and grid",
        required_entities=("driver", "season"),
    ),

    Intent.GRID_POSITION_GAINS: IntentDefinition(
        description=(
            "Identify the drivers who gained the most "
            "positions from the starting grid in a race."
        ),
        category="Qualifying and grid",
        required_entities=("race", "season"),
    ),

    Intent.FASTEST_PIT_STOP: IntentDefinition(
        description=(
            "Retrieve the fastest recorded pit stop "
            "in a particular race."
        ),
        category="Pit stops and strategy",
        required_entities=("race", "season"),
    ),

    Intent.SEASON_DRIVERS: IntentDefinition(
        description=(
            "List the drivers who participated "
            "in a specific Formula 1 season."
        ),
        category="Season and history",
        required_entities=("season",),
    ),

    Intent.PODIUM_PREDICTION: IntentDefinition(
        description=(
            "Predict a driver's podium probability "
            "using pre-race information."
        ),
        category="Prediction",
        required_entities=("driver",),
        optional_entities=(
            "race",
            "season",
            "constructor",
            "circuit",
        ),
        route=Route.PREDICTION,
    ),

    Intent.OUT_OF_SCOPE: IntentDefinition(
        description=(
            "Handle questions outside the supported "
            "Formula 1 knowledge and prediction capabilities."
        ),
        category="Unsupported",
        required_entities=(),
        route=Route.REFUSAL,
    ),
}


def get_intent_definition(intent: Intent) -> IntentDefinition:
    """Return the registered definition of an intent."""
    return INTENT_REGISTRY[intent]


def get_retrieval_intents() -> tuple[Intent, ...]:
    """Return all intents that require graph retrieval."""
    return tuple(
        intent
        for intent, definition in INTENT_REGISTRY.items()
        if definition.route == Route.GRAPH_RETRIEVAL
    )