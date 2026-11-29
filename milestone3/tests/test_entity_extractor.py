"""Regression tests using the original Milestone 2 CSV catalogue."""
import pytest
from milestone3.preprocessing.entity_extractor import EntityExtractor
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import EntityIssueType

@pytest.fixture(scope='module')
def extractor():
    return EntityExtractor()

@pytest.mark.parametrize('message,driver_id,year', [
    ('How many podiums did Leclerc get in 2022?',844,2022),
    ('Sergio Pérez in 2021',815,2021),
    ('Sergio Perez in 2021',815,2021),
    ('Lewis Hamilton in 2018',1,2018),
    ('Norris in 2024',846,2024),
])
def test_driver_and_season(extractor,message,driver_id,year):
    r=extractor.extract(message,Intent.DRIVER_SEASON_PODIUMS)
    assert r.entities['driver'].id==driver_id
    assert r.entities['season']==year
    assert not r.issues

@pytest.mark.parametrize('name,ids', [('Hamilton',{1,708}),('Schumacher',{23,30,854}),('Verstappen',{50,830})])
def test_ambiguous_driver(extractor,name,ids):
    r=extractor.extract(f'How many podiums did {name} get in 2002?',Intent.DRIVER_SEASON_PODIUMS)
    assert 'driver' not in r.entities
    assert r.issues[0].type==EntityIssueType.AMBIGUOUS
    assert {c.id for c in r.issues[0].candidates}==ids

@pytest.mark.parametrize('phrase,bounds', [('between 2014 and 2021',(2014,2021)),('2014–2021',(2014,2021)),('from 2014 to 2021',(2014,2021)),('before 2020',(None,2019)),('after 2020',(2021,None)),('since 2014',(2014,None)),('in 2022',(2022,2022)),('through 2021',(None,2021))])
def test_year_ranges(extractor,phrase,bounds):
    r=extractor.extract(f'How reliable was redbull {phrase}?',Intent.CONSTRUCTOR_RELIABILITY)
    assert r.entities['constructor'].id==9
    assert (r.entities['start_year'],r.entities['end_year'])==bounds
    assert not r.issues

@pytest.mark.parametrize('phrase', ['between 2021 and 2014','2014 and 2021','before 2020 and after 2014'])
def test_invalid_temporal_request(extractor,phrase):
    r=extractor.extract(f'Mercedes {phrase}',Intent.CONSTRUCTOR_RELIABILITY)
    assert any(i.type==EntityIssueType.INVALID for i in r.issues)

@pytest.mark.parametrize('message,race_id', [('Who won the 2024 Miami GP?',1126),('Who won the 2019 German Grand Prix?',1020),('Miami GP 2024',1126),('Who won at Silverstone in 2020?',None)])
def test_race_resolution(extractor,message,race_id):
    r=extractor.extract(message,Intent.RACE_PODIUM)
    if race_id is None:
        assert {c.id for c in r.issues[0].candidates}=={1034,1035}
    else:
        assert r.entities['race'].id==race_id
        assert not r.issues

def test_race_without_year(extractor):
    r=extractor.extract('Who won the Miami GP?',Intent.RACE_PODIUM)
    assert r.entities=={'race':'miami gp'}
    assert not r.issues

def test_race_unavailable(extractor):
    r=extractor.extract('Who won the Miami GP in 2025?',Intent.RACE_PODIUM)
    assert r.entities['season']==2025
    assert r.issues[0].type==EntityIssueType.UNRECOGNIZED
    assert 'race' not in r.entities

def test_circuit_and_driver(extractor):
    r=extractor.extract('How many wins did Vettel have at Monza before 2020?',Intent.DRIVER_CIRCUIT_WINS)
    assert r.entities['driver'].id==20
    assert r.entities['circuit'].id==14
    assert r.entities['end_year']==2019
    assert not r.issues

def test_teammates_with_constructor(extractor):
    r=extractor.extract('Who finished ahead more often, Norris or Ricciardo at McLaren?',Intent.TEAMMATE_COMPARISON)
    assert [r.entities[s].id for s in ('driver','second_driver','constructor')]==[846,817,1]
    assert not r.issues

def test_teammates_full_names(extractor):
    r=extractor.extract('Compare Lewis Hamilton and Valtteri Bottas at Mercedes',Intent.TEAMMATE_COMPARISON)
    assert [r.entities[s].id for s in ('driver','second_driver','constructor')]==[1,822,131]
    assert not r.issues

def test_prediction_prefill(extractor):
    r=extractor.extract('Predict Norris at the 2024 Miami GP with grid P3 and qualifying position 2, recent five-race podium rate 60%',Intent.PODIUM_PREDICTION)
    assert r.entities['driver'].id==846
    assert r.entities['race'].id==1126
    assert r.prediction_features=={'grid_position':3,'qualifying_position':2,'driver_recent5_podium_rate':0.6}
    assert not r.issues

def test_prediction_feature_year_distinction(extractor):
    r=extractor.extract('Predict Norris at Miami GP 2024, constructor previous starts 2000',Intent.PODIUM_PREDICTION)
    assert r.entities['season']==2024
    assert r.prediction_features['constructor_previous_starts']==2000
    assert not r.issues

def test_prediction_constructor_podiums_not_driver_podiums(extractor):
    r=extractor.extract('Predict Norris, constructor previous podiums 50',Intent.PODIUM_PREDICTION)
    assert r.prediction_features=={'constructor_previous_podiums':50}

def test_conflicting_prediction_features(extractor):
    r=extractor.extract('Predict Norris with grid 3 and grid 5',Intent.PODIUM_PREDICTION)
    assert 'grid_position' not in r.prediction_features
    assert any(i.slot=='grid_position' and i.type==EntityIssueType.INVALID for i in r.issues)

def test_follow_up_only_year(extractor):
    assert extractor.extract('And in 2020?',Intent.DRIVER_SEASON_PODIUMS).entities=={'season':2020}

def test_follow_up_only_driver(extractor):
    r=extractor.extract('What about Norris?',Intent.DRIVER_SEASON_PODIUMS)
    assert set(r.entities)=={'driver'} and r.entities['driver'].id==846

def test_no_guess_for_unknown_name(extractor):
    r=extractor.extract('How many podiums did Zzzunknown get in 2022?',Intent.DRIVER_SEASON_PODIUMS)
    assert r.entities=={'season':2022}

def test_refusal_does_not_extract(extractor):
    r=extractor.extract('What was Norris salary in 2024?',Intent.OUT_OF_SCOPE)
    assert not r.entities and not r.issues and not r.prediction_features
