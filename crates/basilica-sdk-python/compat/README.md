# basilica-sdk (renamed to tplr-sdk)

The Basilica Python SDK is now the **Templar SDK**, published on PyPI as
[`tplr-sdk`](https://pypi.org/project/tplr-sdk/) and imported as `tplr`.

This `basilica-sdk` package is a transition package: it contains no code and
only installs the matching version of `tplr-sdk`. Existing code keeps working:
`tplr-sdk` also ships the old `basilica` import name as a deprecated alias of
`tplr`, so `import basilica` and `from basilica.publisher import PolicyStorage`
behave exactly as before.

## Migrate

```bash
pip uninstall basilica-sdk
pip install tplr-sdk            # or: pip install 'tplr-sdk[publisher]'
```

```python
import tplr
from tplr import TemplarClient
```

Replace `basilica-sdk` with `tplr-sdk` in requirements files, and
`import basilica` / `from basilica...` with `import tplr` / `from tplr...`.
`BasilicaClient` / `BasilicaError` are now `TemplarClient` / `TemplarError`,
the CLI is `tplr` and environment variables are `TPLR_*` (`TPLR_API_TOKEN`, ...).
The old names keep working as deprecated aliases: the old classes are the same
objects, the `basilica` command still runs, and `BASILICA_*` variables are read
when the `TPLR_*` one is unset.

Uninstalling `basilica-sdk` does not remove `tplr-sdk`, so the code stays installed.

- Website: https://tplr.ai
- Documentation: https://docs.tplr.ai
