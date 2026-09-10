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


def get_available_slots(procedure: str) -> list[datetime]:
    return _AVAILABLE_SLOTS.get(procedure, [])


def book_slot(procedure: str, slot_iso: str) -> dict:
    """
    Books a slot if it's still available. slot_iso is an ISO-format
    datetime string (e.g. "2026-09-15T09:00:00") -- this is the format
    the model will provide, since it can only pass strings/numbers as
    tool arguments, not real datetime objects.
    """
    slot = datetime.fromisoformat(slot_iso)
    available = _AVAILABLE_SLOTS.get(procedure, [])

    if slot not in available:
        return {"success": False, "reason": "slot_not_available"}

    available.remove(slot)
    confirmation_id = f"CONF-{len(_BOOKINGS) + 1000}"
    booking = {"procedure": procedure, "slot": slot, "confirmation_id": confirmation_id}
    _BOOKINGS.append(booking)
    return {"success": True, "booking": booking}
