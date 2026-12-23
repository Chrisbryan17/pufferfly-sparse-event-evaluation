from __future__ import annotations

from enum import IntFlag
import re
from collections.abc import Iterable, Mapping


class Role(IntFlag):
    NONE = 0
    ATTRACT_LEFT = 1 << 0
    ATTRACT_RIGHT = 1 << 1
    LOOM_LEFT = 1 << 2
    LOOM_RIGHT = 1 << 3
    DNA02_LEFT = 1 << 4
    DNA02_RIGHT = 1 << 5
    DNP01 = 1 << 6
    MOTOR_LEFT = 1 << 7
    MOTOR_RIGHT = 1 << 8
    DESCENDING_LEFT = 1 << 9
    DESCENDING_RIGHT = 1 << 10
    ORN_DM1_LEFT = 1 << 11
    ORN_DM1_RIGHT = 1 << 12
    ORN_VA2_LEFT = 1 << 13
    ORN_VA2_RIGHT = 1 << 14
    LC4_LEFT = 1 << 15
    LC4_RIGHT = 1 << 16
    LPLC2_LEFT = 1 << 17
    LPLC2_RIGHT = 1 << 18
    # Derived lateral steering readout: descending neurons excluding DNp01.
    # The legacy DNA02 bits remain preserved for biological provenance and
    # historical artifacts; the GPU interface uses these derived populations.
    STEERING_LEFT = 1 << 19
    STEERING_RIGHT = 1 << 20


def _text(row: Mapping[str, object]) -> str:
    values = []
    for key in (
        "type", "cell_type", "class", "cell_class", "superclass", "super_class",
        "subclass", "hemibrain_type", "hemibrainType", "flywireType",
        "description", "group", "region",
    ):
        value = row.get(key)
        if value not in (None, ""):
            values.append(str(value))
    return " ".join(values).lower()


def _side(row: Mapping[str, object]) -> str:
    raw = ""
    for key in ("side", "rootSide", "soma_side", "somaSide"):
        if row.get(key) not in (None, ""):
            raw = str(row[key]).strip().lower()
            break
    return {"l": "left", "r": "right"}.get(raw, raw)


def classify_roles(
    row: Mapping[str, object],
    explicit: Iterable[str] | None = None,
) -> Role:
    """Map reviewed annotations to the small set of v0.1 experimental roles.

    Explicit role names are authoritative and are intended for a reviewed override
    CSV when official annotations are insufficiently specific.
    """
    if explicit is not None:
        flags = Role.NONE
        for name in explicit:
            name = str(name).strip()
            if not name:
                continue
            try:
                flags |= Role[name]
            except KeyError as exc:
                raise ValueError(f"Unknown role override {name!r}") from exc
        return flags

    text = _text(row)
    side = _side(row)
    flags = Role.NONE

    # The synthetic attractive odor channel is assigned to annotated ORN
    # populations, not the second-order Dm1/VA2 projection-neuron classes.
    # Keep subtype flags so controls can ablate or audit them independently.
    dm1_orn = "or42b" in text or bool(re.search(r"\born[_\-\s]*dm1\b", text))
    va2_orn = "or92a" in text or bool(re.search(r"\born[_\-\s]*va2\b", text))
    if dm1_orn or va2_orn:
        if side == "left":
            flags |= Role.ATTRACT_LEFT
            if dm1_orn:
                flags |= Role.ORN_DM1_LEFT
            if va2_orn:
                flags |= Role.ORN_VA2_LEFT
        elif side == "right":
            flags |= Role.ATTRACT_RIGHT
            if dm1_orn:
                flags |= Role.ORN_DM1_RIGHT
            if va2_orn:
                flags |= Role.ORN_VA2_RIGHT

    lc4 = bool(re.search(r"\blc4\b", text))
    lplc2 = "lplc2" in text
    if lc4 or lplc2:
        if side == "left":
            flags |= Role.LOOM_LEFT
            if lc4:
                flags |= Role.LC4_LEFT
            if lplc2:
                flags |= Role.LPLC2_LEFT
        elif side == "right":
            flags |= Role.LOOM_RIGHT
            if lc4:
                flags |= Role.LC4_RIGHT
            if lplc2:
                flags |= Role.LPLC2_RIGHT
        else:
            flags |= Role.LOOM_LEFT | Role.LOOM_RIGHT
            if lc4:
                flags |= Role.LC4_LEFT | Role.LC4_RIGHT
            if lplc2:
                flags |= Role.LPLC2_LEFT | Role.LPLC2_RIGHT

    if "dna02" in text:
        if side == "left":
            flags |= Role.DNA02_LEFT
        elif side == "right":
            flags |= Role.DNA02_RIGHT

    if "dnp01" in text or "giant fiber" in text or "giant fibre" in text:
        flags |= Role.DNP01

    is_descending = "descending" in text or bool(re.search(r"\bdn[a-z0-9]", text))
    if is_descending:
        if side == "left":
            flags |= Role.DESCENDING_LEFT
        elif side == "right":
            flags |= Role.DESCENDING_RIGHT

    is_motor = (
        "motor neuron" in text
        or "motor_neuron" in text
        or "leg motor" in text
        or "motor" in text and ("vnc" in text or "leg" in text or "neuron" in text)
        or bool(re.search(r"\bmn(?:\b|[_-])", text))
    )
    if is_motor:
        if side == "left":
            flags |= Role.MOTOR_LEFT
        elif side == "right":
            flags |= Role.MOTOR_RIGHT

    return flags
