"""Read-only F1 entity catalogue built from the existing Milestone 2 CSVs.

Lookup returns every matching canonical entity, never guesses a winner.
Extraction from free text and clarification are handled by later modules.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .schemas import EntityRef, EntityType
from .text_normalizer import compact_alias, normalize_alias

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "milestone2"

# Explicit aliases point to dataset references, not to guessed IDs or renamed teams.
_CONSTRUCTOR_ALIASES = {
    "red_bull": ("Red Bull Racing", "Oracle Red Bull Racing"),
    "mercedes": ("Mercedes AMG", "Mercedes AMG Petronas"),
    "ferrari": ("Scuderia Ferrari",),
    "alpine": ("Alpine",),
    "aston_martin": ("Aston Martin",),
    "haas": ("Haas",),
}
_CIRCUIT_ALIASES = {
    "interlagos": ("Interlagos",),
    "spa": ("Spa Francorchamps",),
    "americas": ("COTA",),
    "red_bull_ring": ("Red Bull Ring",),
    "losail": ("Lusail", "Lusail International Circuit"),
}


def _rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _present(value: str | None) -> bool:
    return value is not None and value.strip() not in ("", r"\N")


def _aliases(*values: str | None) -> set[str]:
    return {key for value in values if _present(value)
            if (key := normalize_alias(value))}


@dataclass(frozen=True)
class RaceRecord:
    entity: EntityRef
    year: int
    circuit_id: int
    date: str
    round: int
    grand_prix_name: str


class EntityCatalog:
    """Load canonical entities and normalized aliases once per application.

    `lookup` resolves whole aliases; use `alias_index` in a future span matcher.
    `lookup_races` optionally filters by year, while `races_at_circuit` is an
    explicit, separate lookup that can return multiple events in one year.
    """

    def __init__(self, data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self._entities: dict[EntityType, dict[int, EntityRef]] = {
            kind: {} for kind in EntityType
        }
        self._aliases: dict[EntityType, dict[str, set[int]]] = {
            kind: defaultdict(set) for kind in EntityType
        }
        self._compact: dict[EntityType, dict[str, set[int]]] = {
            kind: defaultdict(set) for kind in EntityType
        }
        self._races: dict[int, RaceRecord] = {}
        self._load()

    def _add(self, kind: EntityType, entity_id: int, name: str, aliases: set[str]) -> EntityRef:
        if entity_id in self._entities[kind]:
            raise ValueError(f"Duplicate {kind.value} ID: {entity_id}")
        entity = EntityRef(kind, entity_id, name)
        self._entities[kind][entity_id] = entity
        for alias in aliases:
            self._aliases[kind][alias].add(entity_id)
            # Compact lookup is intentionally limited to constructors.
            if kind == EntityType.CONSTRUCTOR:
                self._compact[kind][compact_alias(alias)].add(entity_id)
        return entity

    def _load(self) -> None:
        for row in _rows(self.data_dir / "drivers.csv"):
            full = f"{row['forename']} {row['surname']}"
            self._add(EntityType.DRIVER, int(row['driverId']), full,
                      _aliases(full, row['surname'], row['driverRef'], row['code']))

        for row in _rows(self.data_dir / "constructors.csv"):
            ref = row['constructorRef']
            self._add(EntityType.CONSTRUCTOR, int(row['constructorId']), row['name'],
                      _aliases(row['name'], ref, *_CONSTRUCTOR_ALIASES.get(ref, ())))

        for row in _rows(self.data_dir / "circuits.csv"):
            ref = row['circuitRef']
            self._add(EntityType.CIRCUIT, int(row['circuitId']), row['name'],
                      _aliases(row['name'], ref, row['location'], *_CIRCUIT_ALIASES.get(ref, ())))

        for row in _rows(self.data_dir / "races.csv"):
            race_id, year, circuit_id = int(row['raceId']), int(row['year']), int(row['circuitId'])
            if circuit_id not in self._entities[EntityType.CIRCUIT]:
                raise ValueError(f"Race {race_id} references unknown circuit {circuit_id}")
            name = row['name']
            base = normalize_alias(name).removesuffix(" grand prix")
            aliases = _aliases(name, base, f"{base} GP", f"{year} {name}",
                               f"{name} {year}", f"{year} {base} GP", f"{base} GP {year}")
            entity = self._add(EntityType.RACE, race_id, f"{year} {name}", aliases)
            self._races[race_id] = RaceRecord(entity, year, circuit_id, row['date'], int(row['round']), name)

    def count(self, kind: EntityType) -> int:
        return len(self._entities[kind])

    def get(self, kind: EntityType, entity_id: int) -> EntityRef | None:
        return self._entities[kind].get(entity_id)

    def _refs(self, kind: EntityType, ids) -> tuple[EntityRef, ...]:
        return tuple(self._entities[kind][i] for i in sorted(set(ids)))

    def alias_index(self, kind: EntityType) -> Mapping[str, tuple[EntityRef, ...]]:
        """Normalized whole aliases (including compact constructor variants)."""
        index = {alias: set(ids) for alias, ids in self._aliases[kind].items()}
        for alias, ids in self._compact[kind].items():
            index.setdefault(alias, set()).update(ids)
        return MappingProxyType({alias: self._refs(kind, ids) for alias, ids in index.items()})

    def lookup(self, kind: EntityType, mention: str) -> tuple[EntityRef, ...]:
        key = normalize_alias(mention)
        if not key:
            return ()
        ids = set(self._aliases[kind].get(key, ()))
        if kind == EntityType.CONSTRUCTOR:
            ids.update(self._compact[kind].get(compact_alias(key), ()))
        return self._refs(kind, ids)

    def lookup_races(self, mention: str, year: int | None = None) -> tuple[EntityRef, ...]:
        return tuple(ref for ref in self.lookup(EntityType.RACE, mention)
                     if year is None or self._races[ref.id].year == year)

    def race_record(self, race_id: int) -> RaceRecord | None:
        return self._races.get(race_id)

    def races_at_circuit(self, circuit_id: int, year: int | None = None) -> tuple[EntityRef, ...]:
        return self._refs(EntityType.RACE, (race.entity.id for race in self._races.values()
                          if race.circuit_id == circuit_id and (year is None or race.year == year)))
