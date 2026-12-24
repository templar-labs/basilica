"""Keep the SDK away from the real home directory during tests.

Without an API key the client reads the CLI login from the user's data
directory (and moves a pre-rename ``basilica`` directory to ``tplr``); point
the XDG base directories at a throwaway location for the whole session.
"""

import os
import tempfile

_HOME = tempfile.mkdtemp(prefix="tplr-sdk-tests-")
for _var, _sub in (("XDG_DATA_HOME", "data"), ("XDG_CONFIG_HOME", "config"), ("XDG_CACHE_HOME", "cache")):
    os.environ[_var] = os.path.join(_HOME, _sub)
    os.makedirs(os.environ[_var], exist_ok=True)
