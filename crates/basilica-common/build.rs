//! Build script for basilica-common
//!
//! This script generates compile-time constants that can be overridden
//! by environment variables during the build process.
//! Supports reading from .env files in the project root.

use std::env;
use std::fs;
use std::path::Path;

fn main() {
    // Tell Cargo to rerun this build script if these environment variables
    // change, under either name (`TPLR_*` wins over `BASILICA_*`).
    for name in [
        "AUTH0_DOMAIN",
        "AUTH0_CLIENT_ID",
        "AUTH0_AUDIENCE",
        "AUTH0_ISSUER",
    ] {
        println!("cargo:rerun-if-env-changed=TPLR_{name}");
        println!("cargo:rerun-if-env-changed=BASILICA_{name}");
    }

    // Try to load .env file (searches current dir and parents).
    // If found, tell Cargo to rebuild when it changes.
    if let Ok(path) = dotenvy::dotenv() {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    // Default values (same as current hardcoded values)
    let defaults = [
        ("AUTH0_DOMAIN", "dev-ndynjuhl74mrh162.us.auth0.com"),
        ("AUTH0_CLIENT_ID", "CVwgCKL9MT5txAGRLCUQu89rvKXAwOVB"),
        ("AUTH0_AUDIENCE", "https://api.basilica.ai/"),
        ("AUTH0_ISSUER", "https://dev-ndynjuhl74mrh162.us.auth0.com/"),
    ];

    let out_dir = env::var_os("OUT_DIR").unwrap();
    let dest_path = Path::new(&out_dir).join("build_constants.rs");

    let mut content = String::new();
    content.push_str("// Generated compile-time constants\n\n");

    for (name, default_value) in &defaults {
        let value = env::var(format!("TPLR_{name}"))
            .or_else(|_| env::var(format!("BASILICA_{name}")))
            .unwrap_or_else(|_| default_value.to_string());

        content.push_str(&format!("pub const {}: &str = \"{}\";\n", name, value));
    }

    fs::write(&dest_path, content).unwrap();
}
