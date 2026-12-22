`scripts/verifier/build.sh --veritas-binaries DIR` copies the Veritas release
build into the public workspace's root `bin/` directory, which is the Docker
build context's `bin/`:

- `basilica-veritas-verifier`
- `basilica-veritas-executor`
- `SHA256SUMS`

`DIR` is the output of `.github/workflows/veritas-release.yml`. Both binaries
must be x86-64 ELF files whose SHA-256 matches `SHA256SUMS`, and `SHA256SUMS`
must list exactly those two files. The hashes must also be the ones pinned in
`stage-veritas.sh`; until a release is pinned, staging fails. `scripts/verifier/stage-veritas.sh` checks
this in `build.sh` and again inside the image build, then lays the binaries out
as `/opt/basilica/bin/basilica-veritas-verifier` and
`/opt/basilica/bin/basilica-veritas-executor`.

There is no download and no pinned public blob: the earlier public binaries
lack the pinned host keys and argv-only SSH of the current Veritas, so they are
never staged. An image built without these files runs and refuses verification
with `veritas_failed` until they are present.
