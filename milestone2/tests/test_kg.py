"""Unit and schema checks; no live Neo4j database required."""
from __future__ import annotations

import csv
import importlib.util
import re
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
module_spec = importlib.util.spec_from_file_location("Create_kg", ROOT / "Create_kg.py")
kg = importlib.util.module_from_spec(module_spec)
import sys
sys.modules[module_spec.name] = kg
module_spec.loader.exec_module(kg)


def make_fixtures(folder):
    """Build a minimal valid set of 9 files from the specified CSV columns."""
    for spec in kg.SPECS:
        columns = list(dict.fromkeys(
            [field for field, _, _ in spec.fields] +
            [field for field, _ in spec.foreign_keys]
        ))
        record = {}
        for source, target, dtype in spec.fields:
            record[source] = {"int": "1", "float": "2.75", "str": "Value",
                              "date": "2021-05-02"}[dtype]
        for source, parent in spec.foreign_keys:
            record[source] = "1"
        if spec.label == "Season":
            record["year"] = "2021"
        if spec.label == "Race":
            record["year"] = "2021"
        if spec.label == "Driver":
            record["number"] = r"\N"
            record["forename"] = "Test"
            record["surname"] = "Driver"
        if spec.label == "Qualifying":
            record["q2"] = ""
            record["q3"] = r"\N"
        if spec.label == "Result":
            record["fastestLapSpeed"] = r"\N"
        if spec.label == "Circuit":
            record["alt"] = r"\N"
        if spec.label == "Status":
            record["status"] = "Finished"
        with (folder / spec.filename).open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=columns)
            w.writeheader()
            w.writerow(record)
    # For Race.year=2021, require matching season 2021.


def test_schema_exact_types_and_relation_count():
    assert len(kg.SPECS) == 9
    assert sum(spec.expected_rows for spec in kg.SPECS) == 51113
    assert sum(len(v) for v in kg.RELATIONSHIPS.values()) == 11
    assert sum(len(kg.RELATIONSHIPS.get(spec.label, ())) * spec.expected_rows
               for spec in kg.SPECS) == 163510
    by_label = {spec.label: spec for spec in kg.SPECS}
    assert {dst for _, dst, _ in by_label["Constructor"].fields} == {
        "constructorId", "constructorRef", "constructor_name", "constructor_nationality"
    }
    assert {dst for _, dst, _ in by_label["Circuit"].fields} == {
        "circuitId", "circuitRef", "circuit_name", "circuit_loc", "circuit_country",
        "lat", "lng", "alt"
    }
    assert {dst for _, dst, _ in by_label["Result"].fields} == {
        "resultId", "number", "grid", "position", "positionText", "positionOrder",
        "points", "laps", "time", "milliseconds", "fastestLap", "rank",
        "fastestLapTime", "fastestLapSpeed"
    }
    assert "eventId" == by_label["PitStop"].id_property


def test_csv_preflight_typing_and_missing_values(tmp_path):
    make_fixtures(tmp_path)
    loaded = kg.load_inputs(tmp_path)
    assert set(loaded) == {spec.label for spec in kg.SPECS}
    assert loaded["Driver"][0]["props"]["dob"] == date(2021, 5, 2)
    assert "number" not in loaded["Driver"][0]["props"]
    assert loaded["Race"][0]["props"]["date"] == date(2021, 5, 2)
    assert isinstance(loaded["Race"][0]["props"]["time"], str)
    assert isinstance(loaded["Result"][0]["props"]["points"], float)
    assert "fastestLapSpeed" not in loaded["Result"][0]["props"]
    assert "alt" not in loaded["Circuit"][0]["props"]
    assert "q2" not in loaded["Qualifying"][0]["props"]
    assert "q3" not in loaded["Qualifying"][0]["props"]
    assert loaded["PitStop"][0]["key"] == "1:1:1"
    assert isinstance(loaded["PitStop"][0]["props"]["eventId"], str)
    for data in loaded.values():
        for record in data:
            assert all(v is not None and v != r"\N" for v in record["props"].values())


def edit_csv(path, modify, add_row=False):
    with path.open(encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        fields = reader.fieldnames
        rows = list(reader)
    candidate = rows[-1].copy()
    modify(candidate)
    if add_row:
        rows.append(candidate)
    else:
        rows[-1] = candidate
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_foreign_key_missing_is_rejected(tmp_path):
    make_fixtures(tmp_path)
    edit_csv(tmp_path / "results.csv", lambda r: r.update(driverId="9000"))
    with pytest.raises(kg.InputError, match="Broken foreign key"):
        kg.load_inputs(tmp_path)


def test_shared_drives_are_not_deduplicated(tmp_path):
    make_fixtures(tmp_path)
    edit_csv(tmp_path / "results.csv", lambda r: r.update(resultId="2"), add_row=True)
    # Same (raceId, driverId) but different resultId is ALLOWED for MS2.
    assert len(kg.load_inputs(tmp_path)["Result"]) == 2


def test_duplicate_pitstop_event_is_rejected(tmp_path):
    make_fixtures(tmp_path)
    edit_csv(tmp_path / "pit_stops.csv", lambda r: r.update(lap="2"), add_row=True)
    with pytest.raises(kg.InputError, match="Duplicate PitStop.eventId"):
        kg.load_inputs(tmp_path)


def test_bad_integer_is_rejected(tmp_path):
    make_fixtures(tmp_path)
    edit_csv(tmp_path / "races.csv", lambda r: r.update(round="1.4"))
    with pytest.raises(kg.InputError, match="Invalid int"):
        kg.load_inputs(tmp_path)


def test_config_reads_keys_not_positions(tmp_path):
    (tmp_path / "config.txt").write_text(
        "# arbitrary order, plus a database field\n"
        "DATABASE=assessment\nPASSWORD=p=assw=ord\nUSERNAME=neo4j\nURI=bolt://localhost:7687\n",
        encoding="utf-8"
    )
    parsed = kg.read_config(tmp_path)
    assert parsed["DATABASE"] == "assessment"
    assert parsed["PASSWORD"] == "p=assw=ord"
    assert parsed["URI"] == "bolt://localhost:7687"


def test_build_queries_only_merges_and_replaces_properties():
    for spec in kg.SPECS:
        cypher = kg.cypher_for(spec)
        assert f"MERGE (n:{spec.label} {{{spec.id_property}: row.key}})" in cypher
        assert "SET n = row.props" in cypher
        assert "CREATE (" not in cypher
        assert len(re.findall(r"MERGE \(n\)-\[:", cypher)) == len(
            kg.RELATIONSHIPS.get(spec.label, ())
        )


def test_autograder_query_numbering_and_columns():
    query_text = (ROOT / "queries.txt").read_text(encoding="utf-8")
    matches = list(re.finditer(r"(?m)^//(\d)\. Query (\d)$", query_text))
    assert [(int(m[1]), int(m[2])) for m in matches] == [(x, x) for x in range(1, 6)]
    expected_aliases = [
        ["Driver", "Points", "Wins"],
        ["Constructor", "Entries", "Classified", "Reliability"],
        ["Constructor", "Shared_Races", "Hamilton_Ahead", "Bottas_Ahead"],
        ["Driver", "Starts", "Avg_Finish", "Wins"],
        ["Drivers_Changed", "Drivers"],
    ]
    for i, match in enumerate(matches):
        block = query_text[match.end(): matches[i + 1].start() if i < 4 else None]
        assert "MATCH " in block
        assert "RETURN " in block
        returning = block.split("RETURN ")[-1].split("ORDER BY ")[0]
        aliases = re.findall(r"\bAS\s+(\w+)\b", returning)
        assert aliases == expected_aliases[i], (i + 1, aliases)


class FakeResult:
    def __init__(self, count=0):
        self.count = count

    def single(self):
        return {"total": self.count}

    def consume(self):
        return None


class FakeSession:
    def __init__(self, loaded):
        self.loaded = loaded
        self.writes = []

    def run(self, query, **kwargs):
        match_label = re.search(r"MATCH \(n:(\w+)\) RETURN count", query)
        if match_label:
            return FakeResult(len(self.loaded[match_label.group(1)]))
        match_pattern = re.search(r"MATCH \(:(\w+)\)-\[r:(\w+)\]->\(:(\w+)\)", query)
        if match_pattern:
            source, relation, target = match_pattern.groups()
            assert (relation, target) in [(r, t) for r, t, _ in kg.RELATIONSHIPS[source]]
            return FakeResult(len(self.loaded[source]))
        if "MATCH (n) RETURN count(n)" in query:
            return FakeResult(sum(map(len, self.loaded.values())))
        if "MATCH ()-[r]->() RETURN count(r)" in query:
            return FakeResult(sum(len(self.loaded[s]) * len(edges)
                                  for s, edges in kg.RELATIONSHIPS.items()))
        assert query.startswith("CREATE CONSTRAINT ")
        return FakeResult()

    def execute_write(self, fn, statement, rows):
        self.writes.append((statement, rows))


def test_all_labels_patterns_and_batched_import_without_database(tmp_path):
    make_fixtures(tmp_path)
    loaded = kg.load_inputs(tmp_path)
    fake = FakeSession(loaded)
    kg.import_tables(fake, loaded)
    kg.verify_graph(fake, loaded)
    assert len(fake.writes) == 9
    assert all("UNWIND $rows AS row" in statement for statement, _ in fake.writes)


def test_cli_check_inputs_needs_no_neo4j_driver(tmp_path):
    import shutil
    import subprocess
    import sys

    make_fixtures(tmp_path)
    shutil.copy2(ROOT / "Create_kg.py", tmp_path / "Create_kg.py")
    run = subprocess.run([sys.executable, str(tmp_path / "Create_kg.py"), "--check-inputs"],
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    assert "PASS: source data types" in run.stdout
    # This data is intentionally only 1 row per file; the script should warn
    # rather than pretend it matches the full dataset counts.
    assert "WARNING: PDF expects" in run.stdout


def test_query_sensitive_shared_drive_tiebreak_and_reliability_guards():
    text = (ROOT / "queries.txt").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^//\d\. Query \d\s*$", text)
    assert len(parts) == 6
    assert "r.position = 1" in parts[1]
    assert "s.status STARTS WITH '+'" in parts[2]
    assert "hr.positionOrder" in parts[3]
    assert "count(DISTINCT race.raceId)" in parts[4]
    assert "avg(toFloat(r.positionOrder))" in parts[4]
    assert "entries DESC, constructorId ASC" in parts[5]
    assert "size(seasons) = 2" in parts[5]
