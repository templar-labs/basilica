//! Per-user directories of the CLI and SDKs: `<base>/tplr`, migrated from the
//! pre-rename `<base>/basilica`.
//!
//! `<base>` is a platform base directory such as `~/.config` (CLI
//! configuration) or `~/.local/share` (login tokens). [`app_dir`] returns
//! `<base>/tplr`. When only the pre-rename `<base>/basilica` exists, it is
//! renamed to `<base>/tplr` and, on Unix, `<base>/basilica` is left as a
//! symlink to it, so nobody is logged out and an older CLI or SDK installed
//! next to this one keeps reading and writing the same files. If the move
//! is not possible (no permission, not Unix) the pre-rename directory keeps
//! being used where it is.

use std::path::{Path, PathBuf};

/// Directory name used under each base directory.
pub const DIR_NAME: &str = "tplr";

/// Pre-rename directory name.
pub const LEGACY_DIR_NAME: &str = "basilica";

/// `<base>/tplr`, after moving `<base>/basilica` there if only that exists.
/// The directory itself is not created.
pub fn app_dir(base: &Path) -> PathBuf {
    let new = base.join(DIR_NAME);
    let old = base.join(LEGACY_DIR_NAME);

    if std::fs::symlink_metadata(&new).is_ok() {
        return new;
    }
    match std::fs::symlink_metadata(&old) {
        // A real pre-rename directory: move it.
        Ok(meta) if meta.is_dir() => migrate(&old, &new),
        // Something else (for example a symlink someone set up): use it as is.
        Ok(_) => old,
        // Fresh install.
        Err(_) => new,
    }
}

#[cfg(unix)]
fn migrate(old: &Path, new: &Path) -> PathBuf {
    match std::fs::rename(old, new) {
        Ok(()) => {
            // Leave the old path working for older CLIs/SDKs. Relative, so the
            // link survives moving the base directory.
            if let Err(e) = std::os::unix::fs::symlink(DIR_NAME, old) {
                tracing::debug!(
                    "moved {} to {} but could not link the old path: {e}",
                    old.display(),
                    new.display()
                );
            }
            new.to_path_buf()
        }
        // Another process may have just moved it.
        Err(_) if new.exists() => new.to_path_buf(),
        Err(e) => {
            tracing::debug!(
                "could not move {} to {}: {e}; using it in place",
                old.display(),
                new.display()
            );
            old.to_path_buf()
        }
    }
}

/// Without symlinks an older CLI/SDK would lose the files, so they stay put.
#[cfg(not(unix))]
fn migrate(old: &Path, _new: &Path) -> PathBuf {
    old.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh, uniquely named directory removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
            }
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn tempdir() -> TempDir {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "basilica-sdk-paths-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    #[test]
    fn fresh_install_uses_the_new_directory_without_creating_it() {
        let base = tempdir();
        let dir = app_dir(base.path());
        assert_eq!(dir, base.path().join("tplr"));
        assert!(!dir.exists());
        assert!(!base.path().join("basilica").exists());
    }

    #[test]
    fn new_directory_wins_when_both_exist() {
        let base = tempdir();
        std::fs::create_dir(base.path().join("tplr")).unwrap();
        std::fs::create_dir(base.path().join("basilica")).unwrap();
        std::fs::write(base.path().join("basilica/auth.json"), "old").unwrap();
        assert_eq!(app_dir(base.path()), base.path().join("tplr"));
        // The old directory is left alone.
        assert_eq!(
            std::fs::read_to_string(base.path().join("basilica/auth.json")).unwrap(),
            "old"
        );
    }

    #[cfg(unix)]
    #[test]
    fn old_directory_is_moved_and_linked() {
        let base = tempdir();
        let old = base.path().join("basilica");
        std::fs::create_dir(&old).unwrap();
        std::fs::write(old.join("auth.json"), r#"{"access_token":"a"}"#).unwrap();

        let dir = app_dir(base.path());
        assert_eq!(dir, base.path().join("tplr"));
        assert_eq!(
            std::fs::read_to_string(dir.join("auth.json")).unwrap(),
            r#"{"access_token":"a"}"#
        );
        // The old path is a link to the new directory: same files both ways.
        assert!(std::fs::symlink_metadata(&old)
            .unwrap()
            .file_type()
            .is_symlink());
        std::fs::write(dir.join("auth.json"), "refreshed").unwrap();
        assert_eq!(
            std::fs::read_to_string(old.join("auth.json")).unwrap(),
            "refreshed"
        );

        // Idempotent.
        assert_eq!(app_dir(base.path()), base.path().join("tplr"));
    }

    #[cfg(unix)]
    #[test]
    fn old_path_that_is_not_a_directory_is_used_as_is() {
        let base = tempdir();
        let elsewhere = tempdir();
        std::os::unix::fs::symlink(elsewhere.path(), base.path().join("basilica")).unwrap();
        assert_eq!(app_dir(base.path()), base.path().join("basilica"));
        assert!(!base.path().join("tplr").exists());
    }

    #[cfg(unix)]
    #[test]
    fn unmovable_old_directory_is_used_in_place() {
        use std::os::unix::fs::PermissionsExt;

        let base = tempdir();
        std::fs::create_dir(base.path().join("basilica")).unwrap();
        // A read-only base directory: the rename fails.
        std::fs::set_permissions(base.path(), std::fs::Permissions::from_mode(0o555)).unwrap();
        let dir = app_dir(base.path());
        std::fs::set_permissions(base.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        // Root can rename anyway; then the move simply succeeded.
        assert!(
            dir == base.path().join("basilica") || dir == base.path().join("tplr"),
            "{}",
            dir.display()
        );
        assert!(dir.exists());
    }
}
