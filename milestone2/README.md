# CSEN903 Milestone 2 — Formula 1 Knowledge Graph (macOS + Neo4j Aura)

Deadline in the instructor PDF: **Tuesday, 17 November 2026, 23:59**.

This bundle is **ready for macOS** and already includes all nine original, unmodified CSV files you supplied, the graph importer, the five Cypher queries, and the optional test utilities. There is **no need to upload CSVs through the Neo4j web interface**: the Python script imports them directly from your Mac into Aura via the official Neo4j driver.

**Before starting:** the Aura instance should be **new and empty**. The script is safe and does not delete existing data. An existing database with unrelated nodes may fail the exact graph-count verification. Never wipe another project.

## 1. Create the cloud database from your current Aura screen

1. In Neo4j Aura `Instances` (the screenshot shows `Aura (0)`), select **Create instance**.
2. Choose **AuraDB** (not AuraDS) and **Free** tier. Give the instance a clear name such as `F1-Milestone-2`.
3. Complete the creation screen. **Download the credentials file or copy the generated password**. Store it privately: Neo4j may not show the password again.
4. When the instance is ready, copy its **Connection URI** from its instance details. For Aura this normally starts `neo4j+s://` and ends `.databases.neo4j.io`.
5. Keep the credentials file private. **Do not send the password in screenshots, chat, a public repo or a submission archive**.

Neo4j AuraDB Free permits **up to 200,000 nodes and 400,000 relationships**, within the required 51,113 nodes / 163,510 relationships for this task. See Neo4j Aura's official **quotas and limits** page.

## 2. Open this folder in macOS Terminal

1. Download and extract the ZIP file, ideally in your **Downloads** folder using Finder (double-click the archive).
2. Open the **Terminal** app (Spotlight → Terminal).
3. If you extracted into Downloads without moving/renaming the inner folder, run:

   ```bash
   cd ~/Downloads/F1_Milestone_2
   ```

   If the folder lives somewhere else, type `cd ` (including a space), drag the **F1_Milestone_2** folder into Terminal, then press Return.

4. Verify the files are present and your Python version is recent enough:

   ```bash
   ls Create_kg.py config.txt queries.txt drivers.csv results.csv
   python3 --version
   ```

   The script requires Python **3.10 or newer**. If Terminal cannot find Python 3, or the version is too old, install a current Python 3 release from https://www.python.org/downloads/macos/.

## 3. Create a local Python environment

Type these commands in Terminal from inside the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

When the environment is active, your prompt may start with `(.venv)`. This environment isolates the Neo4j Python dependency from other Python projects. On later Terminal sessions, run `source .venv/bin/activate` again.

## 4. Set `config.txt` for Aura

On macOS, you can open the configuration file with:

```bash
open -e config.txt
```

Use the URI, username, and password from your **own** newly created Neo4j Aura instance:

```ini
URI=neo4j+s://YOUR_INSTANCE_ID.databases.neo4j.io
USERNAME=neo4j
PASSWORD=YOUR_ACTUAL_AURA_PASSWORD
```

The example URI is **not** a real endpoint; replace it with the exact URI from your Aura instance. The example username is typical but use the actual value in your credentials file. `DATABASE=...` is optional; if omitted, the importer uses the authenticated account's default database. The script never hardcodes a database name. When saved, close TextEdit and return to Terminal.

**Aura vs local difference:** do **not** leave `URI=neo4j://localhost:7687` in this cloud setup. Aura requires its own connection URI (`neo4j+s://...`).

**Confidentiality:** `config.txt` contains your actual password during local testing. Before sharing or submitting it, replace the password with `your_password` unless your instructor provides an explicitly secure/private credential-sharing procedure. The autograder will provide its own configuration file per the assignment PDF.

## 5. Validate your original nine CSV files

```bash
python Create_kg.py --check-inputs
```

Expect a `PASS: source data types, unique IDs, missing values and foreign keys.` message and all nine row counts matching the PDF. The checks have also passed against the actual CSVs in this bundle.

## 6. Import the graph into Aura

```bash
python Create_kg.py
```

The importer reads the local CSVs, makes uniqueness constraints, imports entity nodes before race/fact nodes, creates all 11 required relationship patterns, and verifies exact counts.

The expected end of the output is:

```text
Neo4j totals: 51,113 nodes, 163,510 relationships
CSV-derived expectations match the PDF: 51,113 nodes / 163,510 edges.
PASS: all nine node labels and 11 relationship patterns have correct counts.
```

**This end-to-end operation cannot be completed without an Aura instance and your private credentials.** The CSV preflight and 12 tests were already executed successfully; the real cloud import must be verified on your instance.

## 7. Execute all five verification queries

```bash
python validate_queries.py
```

The helper checks each query's output column names and basic invariants, and displays preview rows. All five must say `PASS`.

Alternatively open **Query** in the Aura console, connect to the new instance, and paste one whole Cypher query at a time from `queries.txt` (omit or retain its comment line, both work). Reference outcomes calculated independently from your raw CSVs are listed in `REFERENCE_RESULTS.md`.

## 8. Prove that re-running the importer does not create duplicates

```bash
python Create_kg.py
python validate_queries.py
```

After the second run, totals must **still** be 51,113 nodes and 163,510 relationships. Do not delete/reset the graph between runs, since the objective is to prove idempotency.

To check counts in Aura Query directly, run each separately:

```cypher
MATCH (n) RETURN count(n) AS Nodes
```

```cypher
MATCH ()-[r]->() RETURN count(r) AS Relationships
```

## 9. Submit only the mandatory three files

- `Create_kg.py`
- `config.txt` (no private password shared publicly)
- `queries.txt` (UTF-8, five queries in `//1. Query 1` through `//5. Query 5` order)

The instructor's PDF has **two different submission URLs** (pages 4 and 5). Ask the instructor/course staff to confirm the intended one. Follow any newer official course announcement.

## Optional local unit tests

```bash
python -m pip install pytest
python -m pytest -q
```

All **12 tests** passed in the development environment. These tests do not need Aura and do not replace a successful live graph import.

## Troubleshooting

- **`python3: command not found`**: install a current Python from python.org and reopen Terminal.
- **`No such file or directory`**: verify you're inside the `F1_Milestone_2` folder, and not in its parent.
- **`Required CSV not found`**: this ZIP already contains the files beside `Create_kg.py`; do not move the CSVs to another folder.
- **`ServiceUnavailable` or connectivity timeout**: verify your Aura instance shows Running, use the exact `neo4j+s://...` URI, and check whether your network blocks port 7687. See Neo4j Aura's official connection troubleshooting guidance.
- **`AuthError` / `Unauthorized`**: recheck the username/password saved in your private credentials file. Do not share that password in chat.
- **Graph count mismatch**: if the database was not initially empty, avoid deleting anything and instead report the error before changing the database.

## Implementation details

- `Create_kg.py` reads the nine CSVs **in the script's own directory**, independent of Terminal working directory.
- Fact nodes remain distinct; historical shared-drive result entries are **not removed**.
- Empty strings and `\\N` are **omitted** properties, not literal values.
- `PitStop.eventId` is a string of the form `raceId:driverId:stop`.
- Fields are assigned the exact integer/float/date/string types in the PDF.
- Fixed schema labels and relationship directions come directly from the assignment.
- Node/relationship identity is implemented with uniqueness constraints + `MERGE`. This enables safe reruns.

