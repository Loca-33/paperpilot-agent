"""Environment policy shared by local development and deployed runtimes."""

import os


LOCAL_DEVELOPMENT_VALUES = {"development", "dev", "local"}


def is_local_development() -> bool:
    """Return whether explicit local development mode was requested.

    The default is production so a deployed process never discovers and loads
    a neighboring ``.env`` file by accident.  Set ``PAPERPILOT_ENV`` in the
    shell or IDE to ``development``/``local`` when using a local ``.env``.
    """

    return (
        os.getenv("PAPERPILOT_ENV", "production").strip().casefold()
        in LOCAL_DEVELOPMENT_VALUES
    )
