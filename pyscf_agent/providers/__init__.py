"""Optional numerical solver providers."""

from typing import Any


def close_temporary_scf_checkpoint(mean_field: Any) -> None:
    """Release the default scratch file of a provider-owned PySCF reference.

    PySCF creates a temporary handle even when the adapter later sets chkfile
    to a persistent path. Only the implicit handle belongs to this cleanup.
    """
    temporary = getattr(mean_field, '_chkfile', None)
    if getattr(temporary, 'closed', True):
        return
    if mean_field.chkfile == temporary.name:
        mean_field.chkfile = None
    temporary.close()
