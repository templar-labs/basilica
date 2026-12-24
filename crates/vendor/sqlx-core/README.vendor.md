# Vendored sqlx-core 0.8.6

This is the unchanged package source from the crates.io `sqlx-core` 0.8.6
archive (SHA-256 `ee6798b1838b6a0f69c007c133b8df5866302197e404e8b6ee8ed3e3a5e68dc6`),
published from [this upstream source](https://github.com/launchbadge/sqlx/tree/bab1b022bd56a64f9a08b46b36b97c5cff19d77e/sqlx-core).
Both upstream license files are preserved.

The only upstream-file dependency change is in normalized `Cargo.toml`: every
`webpki-roots` dependency requirement changes from `0.26` to `1.0.10`.
This backports the dependency change in [the upstream fix](https://github.com/launchbadge/sqlx/commit/9645a9ad8ddc5041b94bee85287ad29dba8250d1)
while setting the minimum to the release that removes the distrusted emSign
root ([RUSTSEC-2026-0381](https://rustsec.org/advisories/RUSTSEC-2026-0381.html)
and [RUSTSEC-2026-0383](https://rustsec.org/advisories/RUSTSEC-2026-0383.html)).
The existing 0.26.11 compatibility crate re-exports the same 1.x API; this
backport selects the patched implementation directly without retaining the
advisory-matched compatibility package. Package version, features, runtime
source, tests and licenses remain upstream-identical. `Cargo.toml.orig`
remains the upstream original for provenance; Cargo uses the patched normalized
manifest. Any bundled upstream lockfile is provenance only; the independent
public workspace owns its supported resolved graph in `public/Cargo.lock`.

The normalized `Cargo.toml` also adds a packaging-only `package.exclude` for
`Cargo.toml.orig` and `.cargo_vcs_info.json`. Cargo reserves both names and
refuses to list a package source that contains them, which broke the Python
SDK sdist (maturin lists each path dependency with `cargo package --list`).
Both files stay in this directory for provenance; build behaviour is unchanged.

Remove the public patch and this directory when the selected parent dependencies
accept a released `sqlx-core` that directly resolves `webpki-roots` >=1.0.10.
Refresh both the public and backend lockfiles, verify no 0.26 compatibility
packages remain, and run locked metadata and dependency policy checks for both
workspaces before removing the backport.
