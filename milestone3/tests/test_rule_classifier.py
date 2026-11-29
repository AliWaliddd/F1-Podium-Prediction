"""Development regression tests, not the held-out intent evaluation dataset."""
import pytest

from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.rule_classifier import RuleBasedClassifier, explicit_out_of_scope
from milestone3.preprocessing.schemas import ClassificationMethod, ClassificationStatus


@pytest.fixture(scope="module")
def classifier():
    return RuleBasedClassifier()


@pytest.mark.parametrize("question,expected", [
    ("How many points and wins did Alonso get in 2012?", Intent.DRIVER_SEASON_PERFORMANCE),
    ("What was Pérez's points tally in 2023?", Intent.DRIVER_SEASON_PERFORMANCE),
    ("How many points did he score in 2019?", Intent.DRIVER_SEASON_PERFORMANCE),
    ("How many races did Leclerc win in 2022?", Intent.DRIVER_SEASON_PERFORMANCE),
    ("How many podiums did Norris achieve in 2024?", Intent.DRIVER_SEASON_PODIUMS),
    ("Count his top-three finishes in 2018.", Intent.DRIVER_SEASON_PODIUMS),
    ("How many podiums?", Intent.DRIVER_SEASON_PODIUMS),
    ("How many times did Vettel win at Monza before 2020?", Intent.DRIVER_CIRCUIT_WINS),
    ("How many races did Hamilton win at Silverstone before 2020?", Intent.DRIVER_CIRCUIT_WINS),
    ("How many wins at Silverstone before 2020?", Intent.DRIVER_CIRCUIT_WINS),
    ("How reliable was Mercedes between 2014 and 2021?", Intent.CONSTRUCTOR_RELIABILITY),
    ("What was redbull's classified finish rate in 2022?", Intent.CONSTRUCTOR_RELIABILITY),
    ("Who finished ahead more often, Norris or Ricciardo?", Intent.TEAMMATE_COMPARISON),
    ("Compare Alonso and Massa as teammates.", Intent.TEAMMATE_COMPARISON),
    ("Who won the 2023 Bahrain Grand Prix?", Intent.RACE_PODIUM),
    ("Who was on the podium at Miami in 2024?", Intent.RACE_PODIUM),
    ("Who finished first in the 2023 Bahrain GP?", Intent.RACE_PODIUM),
    ("How many pole positions did Leclerc achieve in 2022?", Intent.DRIVER_POLE_POSITIONS),
    ("How often did Hamilton qualify on pole in 2018?", Intent.DRIVER_POLE_POSITIONS),
    ("Who gained the most positions at the 2021 Italian Grand Prix?", Intent.GRID_POSITION_GAINS),
    ("Who made up the most places from the starting grid at Monaco?", Intent.GRID_POSITION_GAINS),
    ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", Intent.FASTEST_PIT_STOP),
    ("Who had the quickest stop in the pits at Qatar in 2023?", Intent.FASTEST_PIT_STOP),
    ("Which drivers competed in the 2007 season?", Intent.SEASON_DRIVERS),
    ("List all drivers who took part in 1998.", Intent.SEASON_DRIVERS),
    ("Predict Norris at the 2024 Miami GP.", Intent.PODIUM_PREDICTION),
    ("Will Norris finish on the podium at Miami?", Intent.PODIUM_PREDICTION),
    ("What are the podium chances for Leclerc?", Intent.PODIUM_PREDICTION),
    ("What was Verstappen's salary in 2024?", Intent.OUT_OF_SCOPE),
    ("What is the capital of Egypt?", Intent.OUT_OF_SCOPE),
    ("Who recorded the fastest lap at Monaco?", Intent.OUT_OF_SCOPE),
    ("How many career podiums did Alonso get?", Intent.OUT_OF_SCOPE),
    ("How many podiums did Norris get at Monza?", Intent.OUT_OF_SCOPE),
])
def test_classified_intents(classifier, question, expected):
    result = classifier.classify(question)
    assert result.intent == expected
    assert result.status == ClassificationStatus.CLASSIFIED
    assert result.method == ClassificationMethod.RULE_BASED
    assert result.reason


@pytest.mark.parametrize("question", ["And in 2020?", "What about Norris?", "2021?", "At Monza?", "Norris in 2020?", "Between 2014 and 2021?", "How about redbull?"])
def test_follow_up(classifier, question):
    result = classifier.classify(question)
    assert result.status == ClassificationStatus.FOLLOW_UP
    assert result.intent is None


@pytest.mark.parametrize("question", ["", "Tell me about F1", "Something else please", "How many podiums and pole positions did Norris get?"])
def test_uncertain(classifier, question):
    result = classifier.classify(question)
    assert result.status == ClassificationStatus.UNCERTAIN
    assert result.intent is None


def test_scope_gate_requires_positive_evidence():
    assert explicit_out_of_scope("What is the capital of Egypt?")
    assert explicit_out_of_scope("Something else please") is None
    assert explicit_out_of_scope("How many points did he score?") is None
