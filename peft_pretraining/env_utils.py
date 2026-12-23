"""Loading of the repo-root ``.env`` file.

The W&B team and project (and anything else that varies per machine or per
experiment batch) live in ``<repo root>/.env`` instead of being hardcoded in
``pretrain.py`` and in every ``scripts/*.sh`` launcher.  ``load_env_file()``
copies those values into ``os.environ`` before ``parse_args()`` reads them as
argparse defaults; variables that are already in the environment are left alone,
so a shell ``export`` (or SLURM) still takes precedence.

The file is parsed as plain ``KEY=VALUE`` lines so that ``scripts/load_env.sh``
can ``source`` the very same file — keep comments on their own line.
"""

import os

# <repo root>/.env, resolved from this file so the working directory doesn't matter.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ENV_FILE = os.path.join(REPO_ROOT, ".env")


def load_env_file(path=None, override=False):
    """Load ``KEY=VALUE`` pairs from *path* into ``os.environ``.

    Args:
        path: env file to read. Defaults to ``$QSOAP_ENV_FILE`` when set,
            otherwise ``<repo root>/.env``. A missing file is not an error — the
            argparse defaults simply stay in effect.
        override: also replace variables that are already set in ``os.environ``.

    Returns:
        dict of the variables that were applied.
    """
    if path is None:
        path = os.environ.get("QSOAP_ENV_FILE", DEFAULT_ENV_FILE)

    applied = {}
    if not os.path.isfile(path):
        return applied

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()

            key, sep, value = line.partition("=")
            key = key.strip()
            if not sep or not key:
                continue

            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]

            if override or key not in os.environ:
                os.environ[key] = value
                applied[key] = value

    return applied
