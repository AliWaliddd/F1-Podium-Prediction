"""Adversarial local checks for the CSEN903 F1 KG milestone.

Run inside the project folder: python audit_private_cases.py
This DOES NOT connect to Neo4j or modify the database.
NOT a submission deliverable.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import re
import sys
import tempfile
import types
import unittest
from collections import Counter
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("kg_adversarial", ROOT / "Create_kg.py")
kg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = kg
spec.loader.exec_module(kg)

# Requirements transcribed independently from pages 2-3 of the Milestone 2 PDF.
EXPECTED_PROPERTIES = {
    "Driver": {"driverId":"int","driverRef":"str","number":"int","code":"str","forename":"str","surname":"str","dob":"date","nationality":"str"},
    "Constructor": {"constructorId":"int","constructorRef":"str","constructor_name":"str","constructor_nationality":"str"},
    "Circuit": {"circuitId":"int","circuitRef":"str","circuit_name":"str","circuit_loc":"str","circuit_country":"str","lat":"float","lng":"float","alt":"int"},
    "Season": {"year":"int"},
    "Status": {"statusId":"int","status":"str"},
    "Race": {"raceId":"int","year":"int","round":"int","name":"str","date":"date","time":"str"},
    "Result": {"resultId":"int","number":"int","grid":"int","position":"int","positionText":"str","positionOrder":"int","points":"float","laps":"int","time":"str","milliseconds":"int","fastestLap":"int","rank":"int","fastestLapTime":"str","fastestLapSpeed":"float"},
    "Qualifying": {"qualifyId":"int","number":"int","position":"int","q1":"str","q2":"str","q3":"str"},
    "PitStop": {"eventId":"str","stop":"int","lap":"int","time":"str","duration":"str","milliseconds":"int"},
}
EXPECTED_EDGES = {
    ("Race","AT_CIRCUIT","Circuit"),("Race","IN_SEASON","Season"),
    ("Result","FOR_RACE","Race"),("Result","BY_DRIVER","Driver"),
    ("Result","FOR_CONSTRUCTOR","Constructor"),("Result","HAS_STATUS","Status"),
    ("Qualifying","FOR_RACE","Race"),("Qualifying","BY_DRIVER","Driver"),
    ("Qualifying","FOR_CONSTRUCTOR","Constructor"),
    ("PitStop","FOR_RACE","Race"),("PitStop","BY_DRIVER","Driver")
}


def fixture_folder(path):
    for ts in kg.SPECS:
        columns = list(dict.fromkeys([f for f, _, _ in ts.fields] + [f for f, _ in ts.foreign_keys]))
        row = {src: {"int":"1", "float":"1.25", "date":"2021-01-31", "str":"Example"}[kind]
               for src, _, kind in ts.fields}
        for key, _ in ts.foreign_keys:
            row[key] = "1"
        if ts.label == "Season": row["year"] = "2021"
        if ts.label == "Race": row["year"] = "2021"
        with (path/ts.filename).open("w", encoding="utf-8", newline="") as fp:
            wr = csv.DictWriter(fp, fieldnames=columns)
            wr.writeheader(); wr.writerow(row)


def mutate_csv(path, change, add=False):
    with path.open(encoding="utf-8", newline="") as fp:
        rd = csv.DictReader(fp)
        columns = rd.fieldnames
        rows = list(rd)
    new = rows[-1].copy()
    change(new)
    if add: rows.append(new)
    else: rows[-1] = new
    with path.open("w", encoding="utf-8", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=columns)
        wr.writeheader(); wr.writerows(rows)


class SchemaAndRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = kg.load_inputs(ROOT)

    def test_exact_labels_properties_and_types(self):
        self.assertEqual(set(EXPECTED_PROPERTIES), {s.label for s in kg.SPECS})
        for ts in kg.SPECS:
            actual = {name:kind for _,name,kind in ts.fields}
            if ts.label == "PitStop": actual["eventId"] = "str"
            self.assertEqual(actual, EXPECTED_PROPERTIES[ts.label], ts.label)

    def test_exact_relationship_types_and_directions(self):
        actual = {(label, rel, dst) for label, edges in kg.RELATIONSHIPS.items()
                  for rel, dst, _ in edges}
        self.assertEqual(actual, EXPECTED_EDGES)

    def test_exact_expected_counts(self):
        self.assertEqual(sum(map(len,self.loaded.values())), 51113)
        rels = sum(len(self.loaded[label])*len(edges) for label, edges in kg.RELATIONSHIPS.items())
        self.assertEqual(rels, 163510)
        for ts in kg.SPECS:
            self.assertEqual(len(self.loaded[ts.label]),ts.expected_rows)

    def test_every_property_uses_neo4j_compatible_type(self):
        kinds = {label:dict(EXPECTED_PROPERTIES[label]) for label in EXPECTED_PROPERTIES}
        pytypes = {"int":int,"float":float,"str":str,"date":date}
        for label, rows in self.loaded.items():
            for row in rows:
                for name,val in row["props"].items():
                    self.assertIn(name,kinds[label],(label,name))
                    self.assertIs(type(val),pytypes[kinds[label][name]],(label,name,val))
                    self.assertNotEqual(val,r"\N")
                    self.assertNotEqual(val,"")

    def test_all_original_rows_have_exact_properties_except_missing(self):
        for ts in kg.SPECS:
            source = ROOT/ts.filename
            with source.open(encoding="utf-8-sig",newline="") as fp:
                raw = list(csv.DictReader(fp))
            for original,record in zip(raw,self.loaded[ts.label]):
                expected_names = {target for src,target,_ in ts.fields
                                  if original[src].strip() not in ("",r"\N")}
                if ts.label == "PitStop": expected_names.add("eventId")
                self.assertEqual(set(record["props"]),expected_names,ts.label)

    def test_all_foreign_keys_target_existing_parent(self):
        lookup = {k:{r["key"] for r in v} for k,v in self.loaded.items()}
        for ts in kg.SPECS:
            for row in self.loaded[ts.label]:
                for fk,dest in ts.foreign_keys:
                    self.assertIn(row[fk],lookup[dest],(ts.label,fk,row[fk]))

    def test_parent_keys_unique_and_pitstop_composite_ids(self):
        for label,rows in self.loaded.items():
            keys = [r["key"] for r in rows]
            self.assertEqual(len(keys),len(set(keys)),label)
        for row in self.loaded["PitStop"]:
            self.assertEqual(row["key"], f"{row['raceId']}:{row['driverId']}:{row['props']['stop']}")

    def test_shared_drives_not_accidentally_collapsed(self):
        with (ROOT/"results.csv").open(encoding="utf-8-sig",newline="") as fp:
            raw = list(csv.DictReader(fp))
        keys = [(r["raceId"],r["driverId"]) for r in raw]
        duplicate_entries = sum(count - 1 for count in Counter(keys).values() if count > 1)
        self.assertGreater(duplicate_entries,0)  # historically shared drives occur
        self.assertEqual(len(self.loaded["Result"]),len(raw))

    def test_parent_match_precedes_fact_merge(self):
        for ts in kg.SPECS:
            q = kg.cypher_for(ts)
            target = f"MERGE (n:{ts.label} {{{ts.id_property}: row.key}})"
            self.assertIn(target,q)
            for relation, parent, field in kg.RELATIONSHIPS.get(ts.label,()):
                self.assertIn(f"MATCH (parent_{field}:{parent} ",q)
                self.assertIn(f"MERGE (n)-[:{relation}]->(parent_{field})",q)
                self.assertLess(q.index(f"MATCH (parent_{field}:"),q.index(target))

    def test_batch_size_and_non_destructive_statements(self):
        self.assertGreater(kg.BATCH_SIZE,0)
        for ts in kg.SPECS:
            q=kg.cypher_for(ts).upper()
            self.assertNotIn("DELETE",q)
            self.assertNotIn("DETACH",q)
            self.assertNotIn("CREATE (",q)
            self.assertIn("MERGE (",q)

    def test_queries_are_not_precomputed_hardcoded_answers(self):
        text=(ROOT/"queries.txt").read_text(encoding="utf-8")
        parts=re.split(r"(?m)^//[1-5]\. Query [1-5]$",text)
        self.assertEqual(len(parts),6)
        for section in parts[1:]:
            self.assertIn("MATCH",section)
            self.assertIn("RETURN",section)
        self.assertIn("count(DISTINCT race.raceId)",parts[4])
        self.assertIn("entries DESC, constructorId ASC",parts[5])
        self.assertIn("size(seasons) = 2",parts[5])
        self.assertIn("STARTS WITH '+'",parts[2])
        self.assertIn("min(hr.positionOrder)",parts[3])
        self.assertIn("min(br.positionOrder)",parts[3])


class HostileSyntheticInputs(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.path=Path(self.t.name)
        fixture_folder(self.path)

    def tearDown(self):
        self.t.cleanup()

    def reject(self,table,modify,phrase):
        mutate_csv(self.path/(table+".csv"),modify)
        with self.assertRaisesRegex(kg.InputError,phrase):kg.load_inputs(self.path)

    def test_whitespace_sentinel_missing_instead_of_string(self):
        mutate_csv(self.path/"qualifying.csv",lambda r:r.update(q1=" ",q2=r"\N",q3="   "))
        p=kg.load_inputs(self.path)["Qualifying"][0]["props"]
        self.assertFalse(any(q in p for q in ("q1","q2","q3")))

    def test_missing_optional_numbers_are_omitted(self):
        mutate_csv(self.path/"results.csv",lambda r:r.update(position=r"\N",fastestLapSpeed=""))
        p=kg.load_inputs(self.path)["Result"][0]["props"]
        self.assertNotIn("position",p); self.assertNotIn("fastestLapSpeed",p)

    def test_duplicate_numeric_id_with_leading_zeros_is_rejected(self):
        mutate_csv(self.path/"results.csv",lambda r:r.update(resultId="0001"),add=True)
        with self.assertRaisesRegex(kg.InputError,"Duplicate Result.resultId"):kg.load_inputs(self.path)

    def test_shared_drive_same_race_driver_distinct_result_id_is_preserved(self):
        mutate_csv(self.path/"results.csv",lambda r:r.update(resultId="2"),add=True)
        self.assertEqual(len(kg.load_inputs(self.path)["Result"]),2)

    def test_pitstop_duplicate_composite_key_even_if_lap_differs_is_rejected(self):
        mutate_csv(self.path/"pit_stops.csv",lambda r:r.update(lap="97"),add=True)
        with self.assertRaisesRegex(kg.InputError,"Duplicate PitStop.eventId"):kg.load_inputs(self.path)

    def test_invalid_foreign_key_is_rejected(self):
        self.reject("qualifying",lambda r:r.update(constructorId="9000"),"Broken foreign key")

    def test_invalid_integer_decimal_is_rejected(self):
        self.reject("results",lambda r:r.update(grid="1.25"),"Invalid int")

    def test_nonfinite_float_nan_is_rejected(self):
        self.reject("results",lambda r:r.update(points="nan"),"Invalid float")

    def test_nonfinite_float_infinity_is_rejected(self):
        self.reject("circuits",lambda r:r.update(lat="inf"),"Invalid float")

    def test_invalid_date_is_rejected(self):
        self.reject("races",lambda r:r.update(date="2024-02-30"),"Invalid date")

    def test_missing_required_id_is_rejected(self):
        self.reject("drivers",lambda r:r.update(driverId=r"\N"),"Missing required")

    def test_missing_required_pitstop_stop_is_rejected(self):
        self.reject("pit_stops",lambda r:r.update(stop=""),"Missing required stop")

    def test_missing_required_csv_column_is_rejected(self):
        file=self.path/"drivers.csv"
        with file.open(encoding="utf-8",newline="") as fp:
            rd=csv.DictReader(fp)
            fields=[f for f in rd.fieldnames if f!="dob"]
            data=list(rd)
        with file.open("w",encoding="utf-8",newline="") as fp:
            wr=csv.DictWriter(fp,fieldnames=fields,extrasaction="ignore")
            wr.writeheader(); wr.writerows(data)
        with self.assertRaisesRegex(kg.InputError,"lacks columns"):kg.load_inputs(self.path)

    def test_extra_unexpected_columns_are_rejected(self):
        file=self.path/"drivers.csv"
        with file.open("a",encoding="utf-8") as fp:fp.write("extra,extra,extra,extra,extra,extra,extra,extra,extra\n")
        with self.assertRaisesRegex(kg.InputError,"Unexpected extra columns"):kg.load_inputs(self.path)

    def test_extra_unused_source_column_is_ignored(self):
        file=self.path/"drivers.csv"
        with file.open(encoding="utf-8",newline="") as fp:
            rd=csv.DictReader(fp); fields=rd.fieldnames+["url"]; data=list(rd)
        with file.open("w",encoding="utf-8",newline="") as fp:
            wr=csv.DictWriter(fp,fieldnames=fields)
            wr.writeheader(); wr.writerows([{**d,"url":"https://example.com"} for d in data])
        row=kg.load_inputs(self.path)["Driver"][0]["props"]
        self.assertNotIn("url",row)

    def test_config_key_order_comments_equals_and_database(self):
        (self.path/"config.txt").write_text(
            "# arbitrary order\nDATABASE=grader_db\nPASSWORD=secret=abc=123\n"
            "USERNAME=grader_user\nURI=neo4j+s://some.host\n",encoding="utf-8")
        c=kg.read_config(self.path)
        self.assertEqual(c["DATABASE"],"grader_db")
        self.assertEqual(c["PASSWORD"],"secret=abc=123")

    def test_config_with_utf8_bom_and_blank_database(self):
        (self.path/"config.txt").write_text(
            "\ufeffPASSWORD=abc\nURI=bolt://localhost:7687\nDATABASE=\nUSERNAME=neo4j\n",
            encoding="utf-8")
        c=kg.read_config(self.path)
        self.assertEqual(c["URI"],"bolt://localhost:7687")
        self.assertFalse(c["DATABASE"])

    def test_config_missing_credential_is_rejected(self):
        (self.path/"config.txt").write_text("URI=bolt://localhost:7687\nUSERNAME=neo4j\n")
        with self.assertRaisesRegex(kg.InputError,"PASSWORD"):kg.read_config(self.path)

    def test_config_duplicate_key_is_rejected(self):
        (self.path/"config.txt").write_text(
            "URI=bolt://localhost:7687\nUSERNAME=neo4j\nPASSWORD=x\nUSERNAME=y\n")
        with self.assertRaisesRegex(kg.InputError,"Duplicate"):kg.read_config(self.path)

    def test_database_sent_to_driver_not_hardcoded(self):
        (self.path/"config.txt").write_text(
            "DATABASE=private_db\nUSERNAME=grade_user\nPASSWORD=grade_pwd\n"
            "URI=neo4j+s://grader.neo4j.io\n")
        recorded={}
        class FakeSession:
            def __enter__(self):return self
            def __exit__(self,*args):return False
        class FakeDriver:
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def verify_connectivity(self):recorded["connected"]=True
            def session(self,**kwargs):recorded["session"]=kwargs; return FakeSession()
        class DriverClass:
            @staticmethod
            def driver(uri,auth):
                recorded["uri"]=uri; recorded["auth"]=auth
                return FakeDriver()
        with patch.object(kg,"BASE_DIR",self.path),\
             patch.object(kg,"load_inputs",return_value={s.label:[None] for s in kg.SPECS}),\
             patch.object(kg,"import_tables"),patch.object(kg,"verify_graph"),\
             patch.dict(sys.modules,{"neo4j":types.SimpleNamespace(GraphDatabase=DriverClass)}):
            self.assertEqual(kg.main([]),0)
        self.assertEqual(recorded["uri"],"neo4j+s://grader.neo4j.io")
        self.assertEqual(recorded["auth"],("grade_user","grade_pwd"))
        self.assertEqual(recorded["session"],{"database":"private_db"})
        self.assertTrue(recorded["connected"])


if __name__ == "__main__":
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print("\nPASS" if result.wasSuccessful() else "\nFAIL", "adversarial checks:",result.testsRun)
    sys.exit(0 if result.wasSuccessful() else 1)
