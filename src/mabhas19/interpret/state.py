"""The typed conversation state (design section 2): what the user has said so far, per slot,
with where each value came from.

Rules
- a validated slot persists for the rest of the conversation (a city is never asked again);
- a new validated value for the same slot replaces the old one; readers that disagree mark the
  slot ``conflict`` (the system asks, the old value is kept as the alternative);
- an ``ai_proposed`` value never reaches the engine (:meth:`ConversationState.engine_slots`)
  until the user confirms it (:meth:`ConversationState.confirm`); a proposal that differs from
  a validated value makes the slot a ``conflict`` (asked; the old value is no longer used);
- a slot the message replaces with something no reader resolved (``Reading.cleared``) is
  dropped, never reused;
- a city's climate comes only from the certified lookup (:meth:`with_certified_climate`);
- a new quantity drops the family, variant and row that belonged to the old one; a new family
  drops the variant and row that belonged to the old one, a new variant its old row.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

from mabhas19.interpret import schema as S
from mabhas19.interpret.validate import FIELDS, Reading

STATE_VERSION = "interpret-state-2"
Source = Literal["user_text", "user_choice", "certified_lookup", "ai_proposed"]
SlotStatus = Literal["validated", "proposed", "conflict"]


@dataclass(frozen=True)
class Slot:
    value: str
    source: Source
    status: SlotStatus
    span: str = ""
    turn: int = 0
    alternative: str | None = None  # the other value of a conflict


@dataclass(frozen=True)
class ConversationState:
    version: str = STATE_VERSION
    turn: int = 0
    slots: dict[str, Slot] = field(default_factory=dict)
    unresolved_text: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()  # fields the engine still needs (filled by the caller)

    def get(self, name: str) -> Slot | None:
        return self.slots.get(name)

    def engine_slots(self) -> dict[str, str]:
        """The values the system may send to the engine: validated slots only."""
        return {k: s.value for k, s in self.slots.items() if s.status == "validated"}

    def confirm(self, name: str, value: str) -> ConversationState:
        """The user chose ``value`` for ``name`` (a proposal or one side of a conflict)."""
        slots = dict(self.slots)
        old = slots.get(name)
        slots[name] = Slot(value, "user_choice", "validated", old.span if old else "", self.turn)
        return replace(self, slots=_consistent(slots, name))

    def with_certified_climate(self, code: str) -> ConversationState:
        """The climate the certified city lookup returned for the state's city (one class)."""
        slots = dict(self.slots)
        current = slots.get("climate")
        if current is not None and current.source in ("user_text", "user_choice"):
            return self  # a written or chosen code is never overridden
        slots["climate"] = Slot(code, "certified_lookup", "validated", "", self.turn)
        return replace(self, slots=slots)


def _consistent(slots: dict[str, Slot], changed: str) -> dict[str, Slot]:
    """Drop the family / variant that no longer belong to the quantity / family."""
    q, fam, var = slots.get("quantity"), slots.get("family"), slots.get("variant")
    if (
        changed in ("quantity", "family")
        and fam
        and q
        and S.FAMILY_QUANTITY.get(fam.value) != q.value
    ):
        slots.pop("family", None)
        fam = None
    if var and (fam is None or S.variant(fam.value, var.value) is None):
        slots.pop("variant", None)
    return slots


def apply(state: ConversationState, reading: Reading) -> ConversationState:  # noqa: PLR0912
    """The state after one more user message."""
    turn = state.turn + 1
    slots = {k: v for k, v in state.slots.items() if k not in reading.cleared}
    changed = []
    for name in FIELDS:
        f = reading.fields.get(name)
        if f is None or f.status in ("absent", "rejected"):
            continue
        old = slots.get(name)
        if f.status == "validated":
            assert f.value is not None
            if old is None or old.value != f.value or old.status != "validated":
                slots[name] = Slot(f.value, "user_text", "validated", f.span, turn)
                changed.append(name)
        elif f.status == "proposed":
            assert f.value is not None
            if old is None or old.status != "validated":
                slots[name] = Slot(f.value, "ai_proposed", "proposed", f.span, turn)
            elif old.value != f.value:  # never keep using a value the user may have replaced
                slots[name] = Slot(f.value, "ai_proposed", "conflict", f.span, turn, old.value)
                changed.append(name)
        else:  # conflict: ask; keep what was validated before as the alternative
            first = f.ai or ""
            other = f.deterministic or (old.value if old else None)
            slots[name] = Slot(first, "ai_proposed", "conflict", f.span, turn, other)
            changed.append(name)
    # a new question about another quantity (or family): what belonged to the old one goes
    for parent, children in (
        ("quantity", ("family", "variant", "row")),
        ("family", ("variant", "row")),
        ("variant", ("row",)),  # the row of the old variant
    ):
        new, old_p = slots.get(parent), state.slots.get(parent)
        if new and old_p and (new.value != old_p.value or new.status != "validated"):
            for name in children:
                s = slots.get(name)
                if s is not None and s.turn < turn:
                    slots.pop(name)
    for name in changed:
        slots = _consistent(slots, name)
    # the climate of an earlier city does not belong to a new city
    c_new, c_old = slots.get("city"), state.slots.get("city")
    k = slots.get("climate")
    if c_new and c_old and c_new.value != c_old.value and k and k.source == "certified_lookup":
        slots.pop("climate")
    return replace(
        state, turn=turn, slots=slots, unresolved_text=reading.unresolved_text, pending=()
    )
