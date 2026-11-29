"""Optional READ-ONLY private-style verification against your running Neo4j Aura graph.

Place alongside Create_kg.py + nine CSVs + private config.txt and run:
    python deep_graph_checks.py

This script never writes to Neo4j. It is NOT a Milestone 2 deliverable.
"""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from Create_kg import BASE_DIR, SPECS, RELATIONSHIPS, ID_PROPERTY, load_inputs, read_config


def _equals(expected, actual):
    if hasattr(actual, 'to_native'):
        actual = actual.to_native()
    return type(actual) == type(expected) and actual == expected


def _scalar(session, statement, **params):
    record = session.run(statement, **params).single(strict=True)
    return record['value']


def audit(session, directory: Path):
    rows = load_inputs(directory)
    label_names = set(rows)
    labels = set(_scalar(session, "MATCH (n) UNWIND labels(n) AS l RETURN collect(DISTINCT l) AS value"))
    assert labels == label_names, f"Unexpected node labels: {labels ^ label_names}"
    rel_names = {rel for edges in RELATIONSHIPS.values() for rel, _, _ in edges}
    rel_types = set(_scalar(session, "MATCH ()-[r]->() RETURN collect(DISTINCT type(r)) AS value"))
    assert rel_types == rel_names, f"Unexpected relationship types: {rel_types ^ rel_names}"
    print("PASS: no unexpected labels or relationship types")

    expected_nodes=sum(map(len,rows.values()))
    actual_nodes=_scalar(session,"MATCH (n) RETURN count(n) AS value")
    assert actual_nodes==expected_nodes,(expected_nodes,actual_nodes)
    rel_expected=sum(len(rows[source])*len(edges) for source,edges in RELATIONSHIPS.items())
    rel_actual=_scalar(session,"MATCH ()-[r]->() RETURN count(r) AS value")
    assert rel_actual==rel_expected,(rel_expected,rel_actual)
    print(f"PASS: overall cardinalities ({actual_nodes:,} nodes, {rel_actual:,} relationships)")

    for ts in SPECS:
        label=ts.label
        expect={x['key']:x for x in rows[label]}
        identifier=ts.id_property
        assert _scalar(session, f"MATCH (n:{label}) RETURN count(n) AS value") == len(expect)
        allowed={name for _,name,_ in ts.fields}
        if label=='PitStop':allowed.add('eventId')
        observed=set(_scalar(session,
            f"MATCH (n:{label}) UNWIND keys(n) AS k RETURN collect(DISTINCT k) AS value"))
        assert observed==allowed,(label, observed^allowed)
        # Include first/last, evenly spaced, and early missing-property samples.
        full=list(expect)
        sample_ids=list(dict.fromkeys(full[i] for i in {0,len(full)-1,*range(0,len(full),max(1,len(full)//30))}))
        fetched=session.run(
            f"UNWIND $ids AS id MATCH (n:{label} {{{identifier}:id}}) "
            "RETURN id AS id, properties(n) AS props",
            ids=sample_ids
        ).data()
        byid={r['id']:r['props'] for r in fetched}
        assert len(byid)==len(sample_ids),(label,len(byid),len(sample_ids))
        for id in sample_ids:
            expected=expect[id]['props']; actual=byid[id]
            assert set(actual)==set(expected),(label,id,set(actual)^set(expected))
            for prop,value in expected.items():
                assert _equals(value,actual[prop]),(label,id,prop,value,actual[prop])
        print(f"PASS: {label:<11} labels, exact properties/types/values on {len(sample_ids)} samples")

    for source, links in RELATIONSHIPS.items():
        source_ids=[r['key'] for r in rows[source]]
        samples={r['key']:r for r in rows[source]}
        sample_ids=list(dict.fromkeys(source_ids[i]
                         for i in {0,len(source_ids)-1,*range(0,len(source_ids),max(1,len(source_ids)//30))}))
        for rel,dest,source_key in links:
            src_id=ID_PROPERTY[source]; dest_id=ID_PROPERTY[dest]
            got=session.run(
                f"UNWIND $ids AS id MATCH (n:{source} {{{src_id}:id}}) "
                f"OPTIONAL MATCH (n)-[:{rel}]->(p:{dest}) "
                f"RETURN id AS id, collect(p.{dest_id}) AS parents",
                ids=sample_ids
            ).data()
            assert len(got)==len(sample_ids),(source,rel,len(got),len(sample_ids))
            for r in got:
                assert r['parents']==[samples[r['id']][source_key]],(
                    source,rel,r['id'],r['parents'],samples[r['id']][source_key])
            # A global per-node test catches missing or duplicate edges even if the
            # total number of relationships happens to be correct.
            wrong=_scalar(session,
                f"MATCH (n:{source}) OPTIONAL MATCH (n)-[r:{rel}]->(:{dest}) "
                "WITH n, count(r) AS degree WHERE degree <> 1 "
                "RETURN count(n) AS value")
            assert wrong==0,(source,rel,"nodes with incorrect edge counts",wrong)
            print(f"PASS: {source}-[:{rel}]->{dest}: cardinality + sampled targets")

    # Five additional questions not found in the public queries.
    def source_rows(filename):
        with (directory / filename).open(encoding='utf-8-sig', newline='') as fp:
            return list(csv.DictReader(fp))
    races=source_rows('races.csv');results=source_rows('results.csv')
    qualifying=source_rows('qualifying.csv');pit_stops=source_rows('pit_stops.csv')
    race_year={r['raceId']:r['year'] for r in races}
    probes=[
        ('2024 races',
         "MATCH (r:Race {year:2024}) RETURN count(r) AS value",
         sum(r['year']=='2024' for r in races)),
        ('Hamilton 2019 Result entries',
         "MATCH (r:Result)-[:BY_DRIVER]->(:Driver {driverId:1}) "
         "MATCH (r)-[:FOR_RACE]->(:Race {year:2019}) RETURN count(r) AS value",
         sum(r['driverId']=='1' and race_year[r['raceId']]=='2019' for r in results)),
        ('qualifying records with q3',
         "MATCH (q:Qualifying) WHERE q.q3 IS NOT NULL RETURN count(q) AS value",
         sum(row['q3'].strip() not in ('',r'\N') for row in qualifying)),
        ('2011 pitstop events',
         "MATCH (p:PitStop)-[:FOR_RACE]->(:Race {year:2011}) RETURN count(p) AS value",
         sum(race_year[p['raceId']]=='2011' for p in pit_stops)),
        ('Ferrari 2022 GP points',
         "MATCH (r:Result)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId:6}) "
         "MATCH (r)-[:FOR_RACE]->(:Race {year:2022}) "
         "RETURN sum(r.points) AS value",
         sum(float(r['points']) for r in results
             if r['constructorId']=='6' and race_year[r['raceId']]=='2022')),
    ]
    for label, query, expected in probes:
        actual=_scalar(session,query)
        assert abs(actual-expected) < 1e-7,(label,expected,actual)
        print(f"PASS: private-style query: {label} = {actual}")
    print("PASS: all read-only private-style Neo4j probes passed")


def main():
    from neo4j import GraphDatabase
    config=read_config(BASE_DIR)
    with GraphDatabase.driver(config['URI'], auth=(config['USERNAME'],config['PASSWORD'])) as driver:
        driver.verify_connectivity()
        session_kw={'database':config['DATABASE']} if config.get('DATABASE') else {}
        with driver.session(**session_kw) as session:
            audit(session,BASE_DIR)


if __name__=='__main__':
    main()
