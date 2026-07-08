"""Domain-agnostic adversarial non-stationarity layer (ComtradeBench → paper).

The prototype modules use flat imports (`from core import ...`) consistent with
the rest of the repo, so this __init__ puts the package dir on sys.path before
re-exporting, letting `import nonstationary` work as well.
"""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(__file__))

from core import (  # noqa: E402
    AdapterResult,
    AdversarialWrapper,
    AdversaryPolicy,
    AgentProgress,
    EnvironmentAdapter,
    EscalatingAdversary,
    LinearSchedule,
    NullAdversary,
    Perturbation,
    PlateauSchedule,
    Schedule,
    StepSchedule,
)
from adapters import ComtradeAdapter  # noqa: E402

__all__ = [
    "AgentProgress",
    "Perturbation",
    "Schedule",
    "LinearSchedule",
    "StepSchedule",
    "PlateauSchedule",
    "AdversaryPolicy",
    "NullAdversary",
    "EscalatingAdversary",
    "EnvironmentAdapter",
    "AdapterResult",
    "AdversarialWrapper",
    "ComtradeAdapter",
]
