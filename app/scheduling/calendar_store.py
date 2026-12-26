"""
A real deployment would integrate with an actual EHR/scheduling system
(Epic, Cerner, etc. -- access you won't have as a portfolio project).
This mock stands in for that: an in-memory store of available slots per
procedure, with book/cancel operations. Same tool interface either way --
swapping this for a real EHR integration later means rewriting THIS file,
not touching graph.py, llm.py, or the agent logic at all.
"""

from datetime import datetime, timedelta

# procedure_name -> list of available slot datetimes (mock data)
_AVAILABLE_SLOTS = {
    "colonoscopy": [
        datetime(2026, 9, 15, 9, 0),
        datetime(2026, 9, 15, 11, 0),
        datetime(2026, 9, 17, 8, 30),
    ],
    "mri_with_contrast": [
        datetime(2026, 9, 16, 10, 0),
        datetime(2026, 9, 18, 14, 0),
    ],
    "ct_with_contrast": [
        datetime(2026, 9, 16, 13, 0),
        datetime(2026, 9, 19, 9, 0),
    ],
    "outpatient_surgery_general_anesthesia": [
        datetime(2026, 9, 22, 7, 0),
    ],
    "fasting_blood_work": [
        datetime(2026, 9, 15, 7, 30),
        datetime(2026, 9, 15, 8, 0),
        datetime(2026, 9, 16, 7, 30),
    ],
}

# List of confirmed bookings -- {procedure, slot, confirmation_id}
_BOOKINGS = []


def _normalize_procedure(name: str) -> str:
    """'Colonoscopy ' / 'MRI with contrast' / 'mri-with-contrast' -> store key.
    Formatting only: no aliases, so 'MRI' is NOT silently turned into a
    different procedure."""
    return "_".join(name.strip().lower().replace("-", " ").split())


def _parse_slot(slot_iso: str) -> datetime:
    """Parse the model's ISO string into a naive local datetime. A trailing
    'Z' or '+00:00' would otherwise make it timezone-aware and never equal
    to the naive slots in the store."""
    return datetime.fromisoformat(slot_iso.strip()).replace(tzinfo=None)


def get_available_slots(procedure: str) -> list[datetime]:
    return _AVAILABLE_SLOTS.get(_normalize_procedure(procedure), [])


def book_slot(procedure: str, slot_iso: str) -> dict:
    """
    Books a slot if it's still available. slot_iso is an ISO-format
    datetime string (e.g. "2026-09-15T09:00:00") -- this is the format
    the model will provide, since it can only pass strings/numbers as
    tool arguments, not real datetime objects.

    Idempotent: asking again for a slot that is already booked returns the
    SAME booking (success, "already_booked") instead of an error. Otherwise
    a repeated "yes, book it" makes the agent tell the patient the slot is
    gone when they actually hold it. (The mock has no patient identity; a
    real system would key this on patient id + an idempotency key.)
    """
    key = _normalize_procedure(procedure)
    try:
        slot = _parse_slot(slot_iso)
    except ValueError:
        return {"success": False, "reason": "invalid_slot_format"}

    for booking in _BOOKINGS:
        if booking["procedure"] == key and booking["slot"] == slot:
            return {"success": True, "booking": booking, "already_booked": True}

    available = _AVAILABLE_SLOTS.get(key, [])
    if slot not in available:
        return {"success": False, "reason": "slot_not_available"}

    available.remove(slot)
    confirmation_id = f"CONF-{len(_BOOKINGS) + 1000}"
    booking = {"procedure": key, "slot": slot, "confirmation_id": confirmation_id}
    _BOOKINGS.append(booking)
    return {"success": True, "booking": booking}
