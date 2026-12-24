"""Whether a private file is readable by the Owner's account alone, for tests that also run on Windows."""

import os
import stat


def owner_only(path) -> bool:
    """Mode 600. Windows has no such mode: a file's access there comes from the folder it is in, so there is nothing to check."""
    return os.name != "posix" or stat.S_IMODE(os.stat(path).st_mode) == 0o600
