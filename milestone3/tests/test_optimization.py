import pytest
import numpy as np
from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.optimized_classifier import (
    ImprovedRuleClassifier, ImprovedEmbeddingClassifier, EntityMasker, HybridClassifier,
)
from milestone3.preprocessing.schemas import ClassificationResult, ClassificationStatus, ClassificationMethod
from milestone3.preprocessing.pipeline import PreprocessingPipeline
from milestone3.evaluation.evaluate_optimization import hybrid_labels, MARGINS
from milestone3.evaluation.evaluate_intents import label

@pytest.fixture(scope='module')
def catalog():
    return EntityCatalog()

@pytest.fixture(scope='module')
def rule(catalog):
    return ImprovedRuleClassifier(catalog)

@pytest.mark.parametrize('question,intent', [
    ('What is the minimum duration of a stop in the pits at the 2019 French GP?', Intent.FASTEST_PIT_STOP),
    ('How dependable was Renault from 2005 to 2009 in terms of classified results?', Intent.CONSTRUCTOR_RELIABILITY),
    ('Which driver made the largest climb from their starting slot at the 2022 Monaco GP?', Intent.GRID_POSITION_GAINS),
    ('Who was the victorious driver at the 2017 Malaysian Grand Prix?', Intent.RACE_PODIUM),
    ('How frequently did Kimi Raikkonen finish first at Spa?', Intent.DRIVER_CIRCUIT_WINS),
    ('How many times did Jenson Button top qualifying in 2009?', Intent.DRIVER_POLE_POSITIONS),
    ('Give me the driver entry roster for 1978.', Intent.SEASON_DRIVERS),
    ('What is the price of a hotel room near Monaco?', Intent.OUT_OF_SCOPE),
    ('What ingredients are needed for lasagna?', Intent.OUT_OF_SCOPE),
    ('Predict Alonso at the 2024 Bahrain GP.', Intent.PODIUM_PREDICTION),
])
def test_extended_patterns(rule,question,intent):
    assert rule.classify(question).intent == intent


def test_masking(catalog):
    mask=EntityMasker(catalog)
    assert mask('How many wins did Charles Leclerc get in 2022?') == mask('How many wins did Lando Norris get in 2024?')
    assert 'race' in mask('Who won the Bahrain Grand Prix in 2010?')
    assert 'how many wins' in mask('How many wins did Charles Leclerc get in 2022?')


class FakeEncoder:
    def __init__(self): self.calls=[]
    def encode(self,texts,**kwargs):
        self.calls.append(texts)
        return np.ones((len(texts),3))


def test_masking_applies_to_reference_and_query(catalog):
    encoder=FakeEncoder()
    model=ImprovedEmbeddingClassifier(catalog,masked=True,encoder=encoder)
    model.classify('How many wins did Charles Leclerc get in 2022?')
    assert len(encoder.calls[0])==72
    assert encoder.calls[1]==[model.masker('How many wins did Charles Leclerc get in 2022?')]
    assert model.classify('Some unrecognized wording').status==ClassificationStatus.UNCERTAIN
    assert model.classify('What are hotel room prices?').intent==Intent.OUT_OF_SCOPE


class Stub:
    def __init__(self,result): self.result=result; self.calls=0
    def classify(self,message): self.calls+=1; return self.result

@pytest.mark.parametrize('status,reason,intent,expected_calls',[
    (ClassificationStatus.CLASSIFIED,'match',Intent.RACE_PODIUM,0),
    (ClassificationStatus.CLASSIFIED,'scope',Intent.OUT_OF_SCOPE,0),
    (ClassificationStatus.FOLLOW_UP,'slot only',None,0),
    (ClassificationStatus.UNCERTAIN,'Conflicting extended rules',None,0),
    (ClassificationStatus.UNCERTAIN,'No match',None,1),
])
def test_hybrid_routing(status,reason,intent,expected_calls):
    r=ClassificationResult(ClassificationMethod.RULE_BASED,status,intent,reason=reason)
    e=ClassificationResult(ClassificationMethod.EMBEDDING,ClassificationStatus.CLASSIFIED,Intent.SEASON_DRIVERS)
    neural=Stub(e)
    result=HybridClassifier(Stub(r),neural).classify('question')
    assert neural.calls==expected_calls
    assert label(result)==hybrid_labels([r],[label(e)])[0]


def test_positive_margin_grid():
    assert min(MARGINS)>0


def test_reversed_range_contract(catalog,rule):
    result=PreprocessingPipeline(catalog,classifier=rule).process('How reliable was Williams from 2022 to 2018?')
    assert result.status.value=='NEEDS_CLARIFICATION'
    assert result.entities['end_year']==2018
    assert 'start_year' not in result.entities
    assert [(i.slot,i.type.value) for i in result.issues]==[('start_year','INVALID')]
