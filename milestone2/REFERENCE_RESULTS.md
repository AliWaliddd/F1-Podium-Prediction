# Independent CSV-based verification values

These reference values were calculated from the **exact nine CSV files supplied for this milestone**, using Python data joins/aggregations **independent of Neo4j**. They are intended to help diagnose the five Cypher queries **after** you import data to Aura. They are *not* a substitute for actually executing the queries against Neo4j.

- **Query 1 (2021 Grand Prix results)**: 21 driver rows. Top five by GP points: Max Verstappen 388.5 / 10 wins; Lewis Hamilton 385.5 / 8 wins; Valtteri Bottas 219.0 / 1 win; Sergio Pérez 190.0 / 1 win; Carlos Sainz 163.5 / 0 wins. This deliberately excludes sprint points, as required.
- **Query 2 (constructor reliability, 2014–2021)**: 11 constructor rows meet 100-entry threshold. Highest: Mercedes 320 entries, 298 classified, reliability **0.93125**; Alfa Romeo 120 / 109 / **0.90833**; Ferrari 320 / 277 / **0.865625**.
- **Query 3 (Hamilton and Bottas, same constructor and race)**: 1 result row: Mercedes, **100 shared races**, **75 Hamilton ahead**, **25 Bottas ahead**.
- **Query 4 (Circuit de Monaco, pre-2020)**: 106 driver rows satisfy at least five distinct starts. Best: Ayrton Senna, 10 starts, average finish **3.8**, 6 wins; Lewis Hamilton, 13 starts, average finish **4.0**, 3 wins. The average uses *all eligible Result rows*, even if a driver had shared-drive result duplicates in a race.
- **Query 5 (primary constructor changed, 2020 vs 2021)**: one row, `Drivers_Changed = 6`, and the driver names list contains: **Carlos Sainz, Daniel Ricciardo, Esteban Ocon, Lance Stroll, Sebastian Vettel, Sergio Pérez** (alphabetical by first name).

Expected graph construction sizes: **51,113 nodes and 163,510 relationships**. CSV row identities and foreign keys have been validated. The real Neo4j result still must be checked on the user's Aura instance.
