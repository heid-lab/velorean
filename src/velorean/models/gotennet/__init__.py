"""GotenNet backbone, trimmed to what ``velorean`` needs.  See :mod:`.layers`."""

from velorean.models.gotennet.layers import EQFF, GATA, GotenNet

__all__ = ["EQFF", "GATA", "GotenNet"]
