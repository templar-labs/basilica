# Vendored sqlx-sqlite 0.8.6

This is the unchanged package source from the crates.io `sqlx-sqlite` 0.8.6
archive (SHA-256 `c2d12fe70b2c1b4401038055f90f151b78208de1f9f89a7dbfd41587a10c3eea`),
published from [this upstream source](https://github.com/launchbadge/sqlx/tree/bab1b022bd56a64f9a08b46b36b97c5cff19d77e/sqlx-sqlite).
Both upstream license files are preserved.

The only upstream-file dependency change is in normalized `Cargo.toml`: the
`libsqlite3-sys` dependency requirement changes from `0.30.1` to `0.39.1`.
This backports the dependency widening in [the upstream fix](https://github.com/launchbadge/sqlx/commit/10462fa4414c6c7f1ed1d39bb31678e3b726878c)
(launchbadge/sqlx#4502, unreleased at the time of vendoring) while setting the
minimum to the release whose bundled SQLite (3.54.1) is not affected by
[RUSTSEC-2026-0459](https://rustsec.org/advisories/RUSTSEC-2026-0459.html);
0.30.1 bundles SQLite 3.46.0. The 0.8.6 runtime source compiles against the
0.39 bindings without modification, so package version, features, runtime
source, tests and licenses remain upstream-identical. `Cargo.toml.orig`
remains the upstream original for provenance; Cargo uses the patched normalized
manifest. The independent public workspace owns its supported resolved graph
in `public/Cargo.lock`.

The normalized `Cargo.toml` also adds a packaging-only `package.exclude` for
`Cargo.toml.orig` and `.cargo_vcs_info.json`. Cargo reserves both names and
refuses to list a package source that contains them, which broke the Python
SDK sdist (maturin lists each path dependency with `cargo package --list`).
Both files stay in this directory for provenance; build behaviour is unchanged.

Remove the public patch and this directory when the selected parent dependencies
accept a released `sqlx-sqlite` that resolves `libsqlite3-sys` >=0.39.1.
Refresh both the public and backend lockfiles, verify `libsqlite3-sys` 0.30.x
no longer resolves, and run locked metadata and dependency policy checks for
both workspaces before removing the backport.
