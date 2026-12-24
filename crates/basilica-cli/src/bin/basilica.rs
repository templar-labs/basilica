//! The pre-rename `basilica` command: the same CLI as `tplr`, kept so
//! `cargo install basilica-cli` users keep their `basilica` command. It prints
//! a one-line deprecation notice on interactive terminals (see
//! `basilica_cli::entry`).

fn main() -> color_eyre::eyre::Result<()> {
    basilica_cli::entry::main()
}
