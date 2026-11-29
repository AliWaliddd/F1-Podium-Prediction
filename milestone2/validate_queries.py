"""Optional local validation of all five Milestone 2 Cypher verification queries.

Run only after a successful `python Create_kg.py` and with a running Neo4j DB.
This is an extra local helper, NOT an additional required submission file.
"""

import re
from pathlib import Path

from Create_kg import BASE_DIR, read_config

EXPECTED_COLUMNS = (
    ("Driver", "Points", "Wins"),
    ("Constructor", "Entries", "Classified", "Reliability"),
    ("Constructor", "Shared_Races", "Hamilton_Ahead", "Bottas_Ahead"),
    ("Driver", "Starts", "Avg_Finish", "Wins"),
    ("Drivers_Changed", "Drivers"),
)


def split_queries(path: Path) -> list[str]:
    content = path.read_text(encoding="utf-8-sig")
    found = list(re.finditer(r"(?m)^//([1-5])\. Query ([1-5])\s*$", content))
    if [(int(m[1]), int(m[2])) for m in found] != [(n, n) for n in range(1, 6)]:
        raise ValueError("queries.txt must have //1. Query 1 through //5. Query 5 in order")
    return [content[m.end():found[i + 1].start() if i < 4 else None].strip().rstrip(";")
            for i, m in enumerate(found)]


def check_rows(number, records):
    if number in (1, 2, 3, 4) and not records:
        raise AssertionError(f"Query {number} returned no rows on the supplied graph")
    if number == 1:
        for i in range(len(records) - 1):
            a, b = records[i:i + 2]
            assert (a["Points"], a["Wins"]) >= (b["Points"], b["Wins"])
    if number == 2:
        for row in records:
            assert row["Entries"] >= 100
            assert 0 <= row["Classified"] <= row["Entries"]
            assert 0 <= row["Reliability"] <= 1
        assert all(records[i]["Reliability"] >= records[i + 1]["Reliability"]
                   for i in range(len(records) - 1))
    if number == 3:
        for row in records:
            assert 0 <= row["Hamilton_Ahead"] + row["Bottas_Ahead"] <= row["Shared_Races"]
    if number == 4:
        for row in records:
            assert row["Starts"] >= 5 and row["Avg_Finish"] > 0
        assert all(records[i]["Avg_Finish"] <= records[i + 1]["Avg_Finish"]
                   for i in range(len(records) - 1))
    if number == 5:
        assert len(records) == 1
        assert records[0]["Drivers_Changed"] == len(records[0]["Drivers"])


def main():
    from neo4j import GraphDatabase
    config = read_config(BASE_DIR)
    queries = split_queries(BASE_DIR / "queries.txt")
    with GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"])) as driver:
        driver.verify_connectivity()
        database_args = {"database": config["DATABASE"]} if config.get("DATABASE") else {}
        with driver.session(**database_args) as session:
            for number, query in enumerate(queries, start=1):
                result = session.run(query)
                keys = tuple(result.keys())
                if keys != EXPECTED_COLUMNS[number - 1]:
                    raise AssertionError(
                        f"Query {number} columns {keys!r} != {EXPECTED_COLUMNS[number - 1]!r}"
                    )
                records = result.data()
                check_rows(number, records)
                print(f"PASS Query {number}: {len(records)} rows, columns={keys}")
                for record in records[:5]:
                    print("   ", record)
    print("PASS: all five queries executed and satisfied the available sanity checks.")


if __name__ == "__main__":
    main()
