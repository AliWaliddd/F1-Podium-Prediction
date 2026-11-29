"""Create the exact CSEN903 Milestone 2 Formula 1 knowledge graph.

Place the nine required 1950-2024 CSVs and config.txt beside this script.

Usage:
    python Create_kg.py --check-inputs  # CSV/type/reference preflight only
    python Create_kg.py                 # idempotent Neo4j import + verification

Requirements: Python 3.10+ and neo4j Python driver 5.x or 6.x.

This script never deletes existing data. Use a dedicated, initially empty
Neo4j database to meet the milestone's exact overall node/edge counts.
"""

from __future__ import annotations

import argparse
import csv
import sys
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
BATCH_SIZE = 500
MISSING = {"", r"\N"}

# The order matters: six entity parents first, then Race, then fact nodes.
# (source CSV column, required Neo4j property name, required property type)
@dataclass(frozen=True)
class TableSpec:
    filename: str
    label: str
    id_property: str
    fields: tuple[tuple[str, str, str], ...]
    foreign_keys: tuple[tuple[str, str], ...] = ()  # source field, parent node label
    expected_rows: int = 0


SPECS = (
    TableSpec("drivers.csv", "Driver", "driverId", (
        ("driverId", "driverId", "int"), ("driverRef", "driverRef", "str"),
        ("number", "number", "int"), ("code", "code", "str"),
        ("forename", "forename", "str"), ("surname", "surname", "str"),
        ("dob", "dob", "date"), ("nationality", "nationality", "str"),
    ), expected_rows=861),
    TableSpec("constructors.csv", "Constructor", "constructorId", (
        ("constructorId", "constructorId", "int"),
        ("constructorRef", "constructorRef", "str"),
        ("name", "constructor_name", "str"),
        ("nationality", "constructor_nationality", "str"),
    ), expected_rows=212),
    TableSpec("circuits.csv", "Circuit", "circuitId", (
        ("circuitId", "circuitId", "int"), ("circuitRef", "circuitRef", "str"),
        ("name", "circuit_name", "str"), ("location", "circuit_loc", "str"),
        ("country", "circuit_country", "str"), ("lat", "lat", "float"),
        ("lng", "lng", "float"), ("alt", "alt", "int"),
    ), expected_rows=77),
    TableSpec("seasons.csv", "Season", "year", (
        ("year", "year", "int"),
    ), expected_rows=75),
    TableSpec("status.csv", "Status", "statusId", (
        ("statusId", "statusId", "int"), ("status", "status", "str"),
    ), expected_rows=139),
    TableSpec("races.csv", "Race", "raceId", (
        ("raceId", "raceId", "int"), ("year", "year", "int"),
        ("round", "round", "int"), ("name", "name", "str"),
        ("date", "date", "date"), ("time", "time", "str"),
    ), (("circuitId", "Circuit"), ("year", "Season")), expected_rows=1125),
    TableSpec("results.csv", "Result", "resultId", (
        ("resultId", "resultId", "int"), ("number", "number", "int"),
        ("grid", "grid", "int"), ("position", "position", "int"),
        ("positionText", "positionText", "str"),
        ("positionOrder", "positionOrder", "int"),
        ("points", "points", "float"), ("laps", "laps", "int"),
        ("time", "time", "str"), ("milliseconds", "milliseconds", "int"),
        ("fastestLap", "fastestLap", "int"), ("rank", "rank", "int"),
        ("fastestLapTime", "fastestLapTime", "str"),
        ("fastestLapSpeed", "fastestLapSpeed", "float"),
    ), (("raceId", "Race"), ("driverId", "Driver"),
        ("constructorId", "Constructor"), ("statusId", "Status")),
        expected_rows=26759),
    TableSpec("qualifying.csv", "Qualifying", "qualifyId", (
        ("qualifyId", "qualifyId", "int"), ("number", "number", "int"),
        ("position", "position", "int"), ("q1", "q1", "str"),
        ("q2", "q2", "str"), ("q3", "q3", "str"),
    ), (("raceId", "Race"), ("driverId", "Driver"),
        ("constructorId", "Constructor")), expected_rows=10494),
    TableSpec("pit_stops.csv", "PitStop", "eventId", (
        ("stop", "stop", "int"), ("lap", "lap", "int"),
        ("time", "time", "str"), ("duration", "duration", "str"),
        ("milliseconds", "milliseconds", "int"),
    ), (("raceId", "Race"), ("driverId", "Driver")), expected_rows=11371),
)

ID_PROPERTY = {spec.label: spec.id_property for spec in SPECS}

# Exactly the 11 relationship patterns on page 3 of the description.
# (source label, relationship type, destination label, source foreign-key field)
RELATIONSHIPS = {
    "Race": (("AT_CIRCUIT", "Circuit", "circuitId"),
             ("IN_SEASON", "Season", "year")),
    "Result": (("FOR_RACE", "Race", "raceId"),
               ("BY_DRIVER", "Driver", "driverId"),
               ("FOR_CONSTRUCTOR", "Constructor", "constructorId"),
               ("HAS_STATUS", "Status", "statusId")),
    "Qualifying": (("FOR_RACE", "Race", "raceId"),
                   ("BY_DRIVER", "Driver", "driverId"),
                   ("FOR_CONSTRUCTOR", "Constructor", "constructorId")),
    "PitStop": (("FOR_RACE", "Race", "raceId"),
                ("BY_DRIVER", "Driver", "driverId")),
}


class InputError(ValueError):
    """A source CSV or config is not safe to import."""


def parse_property(raw: str | None, kind: str, context: str) -> Any | None:
    """Return None for missing values; never store \\N or blank properties."""
    value = "" if raw is None else raw.strip()
    if value in MISSING:
        return None
    try:
        if kind == "int":
            return int(value)
        if kind == "float":
            result = float(value)
            # Neo4j float accepts non-finite values; the source dataset does not.
            if not math.isfinite(result):
                raise ValueError("non-finite floating point value")
            return result
        if kind == "date":
            return date.fromisoformat(value)
        if kind == "str":
            return value
    except (ValueError, OverflowError) as exc:
        raise InputError(f"Invalid {kind} in {context}: {value!r}") from exc
    raise AssertionError(f"Unknown schema type: {kind}")


def require_int(row: dict[str, str], column: str, context: str) -> int:
    value = parse_property(row.get(column), "int", f"{context}.{column}")
    if value is None:
        raise InputError(f"Missing required identifier {context}.{column}")
    return value


def load_table(spec: TableSpec, directory: Path) -> list[dict[str, Any]]:
    path = directory / spec.filename
    if not path.is_file():
        raise InputError(f"Required CSV not found: {path}")

    output: list[dict[str, Any]] = []
    seen: set[int | str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or ())
        required_headers = {source for source, _, _ in spec.fields}
        required_headers.update(source for source, _ in spec.foreign_keys)
        missing_headers = required_headers - headers
        if missing_headers:
            raise InputError(f"{spec.filename} lacks columns: {sorted(missing_headers)}")

        for line_number, raw in enumerate(reader, start=2):
            if None in raw:
                raise InputError(f"Unexpected extra columns at {spec.filename}:{line_number}")
            context = f"{spec.filename}:{line_number}"
            props: dict[str, Any] = {}
            for source, target, kind in spec.fields:
                converted = parse_property(raw.get(source), kind, f"{context}.{source}")
                if converted is not None:
                    props[target] = converted

            refs = {fk: require_int(raw, fk, context)
                    for fk, _ in spec.foreign_keys}
            if spec.label == "PitStop":
                stop = props.get("stop")
                if stop is None:
                    raise InputError(f"Missing required stop in {context}")
                # IDs are integer components; eventId itself is a string.
                props["eventId"] = f"{refs['raceId']}:{refs['driverId']}:{stop}"

            identifier = props.get(spec.id_property)
            if identifier is None:
                raise InputError(f"Missing required {spec.id_property} in {context}")
            if identifier in seen:
                raise InputError(
                    f"Duplicate {spec.label}.{spec.id_property}={identifier!r} in {context}"
                )
            seen.add(identifier)
            output.append({"key": identifier, "props": props, **refs})
    return output


def load_inputs(directory: Path = BASE_DIR) -> dict[str, list[dict[str, Any]]]:
    """Read all nine CSVs and verify identifiers and cross-table references."""
    loaded = {spec.label: load_table(spec, directory) for spec in SPECS}
    parent_ids = {
        spec.label: {record["key"] for record in loaded[spec.label]}
        for spec in SPECS
    }
    for spec in SPECS:
        for source_field, parent_label in spec.foreign_keys:
            missing = {record[source_field] for record in loaded[spec.label]
                       if record[source_field] not in parent_ids[parent_label]}
            if missing:
                example = sorted(missing)[:5]
                raise InputError(
                    f"Broken foreign key: {spec.filename}.{source_field} -> "
                    f"{parent_label}.{ID_PROPERTY[parent_label]}; "
                    f"{len(missing)} unknown identifiers, examples: {example}"
                )
    return loaded


def read_config(directory: Path = BASE_DIR) -> dict[str, str]:
    """Read credentials by *key*, not line position; support optional DATABASE."""
    path = directory / "config.txt"
    if not path.is_file():
        raise InputError(f"Required config file not found: {path}")
    config: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise InputError(f"Invalid config.txt line {line_number}: expected KEY=value")
        key, value = stripped.split("=", 1)
        key = key.strip().upper()
        if key in config:
            raise InputError(f"Duplicate config.txt key: {key}")
        config[key] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if not config.get(key):
            raise InputError(f"config.txt must include a nonempty {key}=... entry")
    # No default name is hardcoded; omission uses the authenticated user's home DB.
    return config


def cypher_for(spec: TableSpec) -> str:
    """All labels, keys and relationship types come from fixed, trusted schema."""
    key = spec.id_property
    lines = ["UNWIND $rows AS row"]
    for relationship, parent_label, source_fk in RELATIONSHIPS.get(spec.label, ()):
        lines.append(
            f"MATCH (parent_{source_fk}:{parent_label} "
            f"{{{ID_PROPERTY[parent_label]}: row.{source_fk}}})"
        )
    lines.extend((f"MERGE (n:{spec.label} {{{key}: row.key}})",
                  "SET n = row.props"))
    for relationship, parent_label, source_fk in RELATIONSHIPS.get(spec.label, ()):
        lines.append(f"MERGE (n)-[:{relationship}]->(parent_{source_fk})")
    return "\n".join(lines)


def write_batch(tx: Any, statement: str, rows: list[dict[str, Any]]) -> None:
    tx.run(statement, rows=rows).consume()


def import_tables(session: Any, loaded: dict[str, list[dict[str, Any]]]) -> None:
    for spec in SPECS:
        statement = (
            f"CREATE CONSTRAINT {spec.label.lower()}_id_unique IF NOT EXISTS "
            f"FOR (n:{spec.label}) REQUIRE n.{spec.id_property} IS UNIQUE"
        )
        session.run(statement).consume()
    print("Unique identifier constraints verified for all nine labels.", flush=True)

    for spec in SPECS:
        data = loaded[spec.label]
        statement = cypher_for(spec)
        for offset in range(0, len(data), BATCH_SIZE):
            session.execute_write(write_batch, statement, data[offset:offset + BATCH_SIZE])
        print(f"Imported {spec.label:<12} {len(data):>7,} rows", flush=True)


def count_pattern(session: Any, source: str, relation: str, target: str) -> int:
    statement = (f"MATCH (:{source})-[r:{relation}]->(:{target}) "
                 "RETURN count(r) AS total")
    return session.run(statement).single()["total"]


def verify_graph(session: Any, loaded: dict[str, list[dict[str, Any]]]) -> None:
    """Verify imported label and relationship pattern cardinalities in Neo4j."""
    discrepancies: list[str] = []
    for spec in SPECS:
        actual = session.run(
            f"MATCH (n:{spec.label}) RETURN count(n) AS total"
        ).single()["total"]
        expected = len(loaded[spec.label])
        if actual != expected:
            discrepancies.append(f"{spec.label}: expected {expected}, got {actual}")

    expected_rels = 0
    for source_label, edges in RELATIONSHIPS.items():
        for relationship, target_label, _ in edges:
            expected = len(loaded[source_label])
            expected_rels += expected
            actual = count_pattern(session, source_label, relationship, target_label)
            if actual != expected:
                discrepancies.append(
                    f"{source_label}-[:{relationship}]->{target_label}: "
                    f"expected {expected}, got {actual}"
                )

    actual_nodes = session.run("MATCH (n) RETURN count(n) AS total").single()["total"]
    actual_rels = session.run("MATCH ()-[r]->() RETURN count(r) AS total").single()["total"]
    expected_nodes = sum(len(v) for v in loaded.values())
    if actual_nodes != expected_nodes:
        discrepancies.append(f"All nodes: expected {expected_nodes}, got {actual_nodes}")
    if actual_rels != expected_rels:
        discrepancies.append(f"All relationships: expected {expected_rels}, got {actual_rels}")

    print(f"Neo4j totals: {actual_nodes:,} nodes, {actual_rels:,} relationships")
    if expected_nodes == 51113 and expected_rels == 163510:
        print("CSV-derived expectations match the PDF: 51,113 nodes / 163,510 edges.")
    else:
        print("WARNING: Source CSV row counts differ from the reference PDF's edition.")
    if discrepancies:
        raise RuntimeError("Database verification failed:\n  " + "\n  ".join(discrepancies))
    print("PASS: all nine node labels and 11 relationship patterns have correct counts.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true",
                        help="Validate all 9 CSVs without connecting to Neo4j")
    args = parser.parse_args(argv)
    try:
        print(f"Reading the nine CSVs in {BASE_DIR}", flush=True)
        loaded = load_inputs(BASE_DIR)
        for spec in SPECS:
            count = len(loaded[spec.label])
            suffix = "" if count == spec.expected_rows else (
                f"  [WARNING: PDF expects {spec.expected_rows:,}]"
            )
            print(f"  {spec.filename:<18} {count:>7,} rows{suffix}")
        print("PASS: source data types, unique IDs, missing values and foreign keys.")
        if args.check_inputs:
            return 0

        config = read_config(BASE_DIR)
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise RuntimeError(
                "Neo4j Python driver not installed. Run: python -m pip install -r requirements.txt"
            ) from exc
        with GraphDatabase.driver(
            config["URI"], auth=(config["USERNAME"], config["PASSWORD"])
        ) as driver:
            driver.verify_connectivity()
            # In grading, config.txt may contain DATABASE on any line.
            # Without DATABASE, use the server's configured default database.
            session_args = {"database": config["DATABASE"]} if config.get("DATABASE") else {}
            with driver.session(**session_args) as session:
                import_tables(session, loaded)
                verify_graph(session, loaded)
        return 0
    except (InputError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Preserve driver/server errors without leaking the credential values.
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
