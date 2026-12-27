"""CorollaryCU: biomimetic multi-clock computer-use runtime.

Principle:
    Narrate the past for intent; show only the present for location;
    discount what your own motor command predicted;
    bind coordinates at the last millisecond.
"""

__version__ = "0.1.0"

from .types import (
    Action,
    ActionOutcome,
    BBox,
    Candidate,
    CropEvidence,
    EvidenceLevel,
    Frame,
    ObservationPacket,
    Point,
    RiskClass,
)

__all__ = [
    "__version__",
    "Action",
    "ActionOutcome",
    "BBox",
    "Candidate",
    "CropEvidence",
    "EvidenceLevel",
    "Frame",
    "ObservationPacket",
    "Point",
    "RiskClass",
]
