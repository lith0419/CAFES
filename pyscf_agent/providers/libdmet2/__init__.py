"""Optional adapter; importing it does not import libdmet or libdmet2."""

from .availability import libdmet2_availability
from .contracts import normalize_periodic_dmet_options, validate_periodic_dmet_request
from .adapter import run_periodic_dmet
from .runtime import LibDMET2ExecutionError

__all__ = [
    'libdmet2_availability', 'normalize_periodic_dmet_options',
    'validate_periodic_dmet_request', 'LibDMET2ExecutionError', 'run_periodic_dmet',
]
