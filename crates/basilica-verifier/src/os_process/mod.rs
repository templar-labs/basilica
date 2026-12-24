//! Linux Process Management Module
//!
//! Provides simple, focused utilities for managing processes on Linux systems.
//! Designed specifically for Ubuntu/Linux environments.

use anyhow::{anyhow, Result};
use std::time::Duration;
use tracing::{debug, error, info, warn};

/// Manages Linux processes for proper cleanup
pub struct ProcessGroup;

impl ProcessGroup {
    /// Configure a command to run in a new process group
    pub fn configure_command(command: &mut tokio::process::Command) {
        // Create new process group when spawned (0 means use PID as PGID)
        command.process_group(0);
        debug!("Configured command for new process group");
    }
}

/// Simple process terminator for graceful shutdown
pub struct ProcessTerminator;

impl ProcessTerminator {
    /// Stop a child owned by this process and collect its exit status.
    /// Waiting on the child handle avoids reaping another task's child.
    pub async fn terminate_child(
        child: &mut tokio::process::Child,
        timeout: Duration,
    ) -> Result<()> {
        let pid = child
            .id()
            .ok_or_else(|| anyhow!("Child process has no PID"))?;
        let result = unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        if result != 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {
                return Err(error.into());
            }
        }

        match tokio::time::timeout(timeout, child.wait()).await {
            Ok(status) => {
                status?;
                Ok(())
            }
            Err(_) => {
                warn!(
                    "Process {} did not exit after SIGTERM; sending SIGKILL",
                    pid
                );
                child.kill().await?;
                Ok(())
            }
        }
    }

    /// Terminate a process with timeout
    pub async fn terminate(pid: i32, timeout: Duration) -> Result<()> {
        info!("Terminating process {} with timeout {:?}", pid, timeout);

        if !ProcessUtils::process_exists(pid as u32) {
            debug!("Process {} already terminated", pid);
            return Ok(());
        }

        // Try graceful termination with SIGTERM
        let term_result = unsafe { libc::kill(pid, libc::SIGTERM) };
        if term_result != 0 {
            let errno = std::io::Error::last_os_error();
            if errno.raw_os_error() == Some(libc::ESRCH) {
                debug!("Process {} not found (already terminated)", pid);
                return Ok(());
            }
            debug!("SIGTERM failed: {}", errno);
        }

        // Wait for graceful shutdown
        tokio::time::sleep(timeout).await;

        // Check if still alive and force kill if needed
        if ProcessUtils::process_exists(pid as u32) {
            warn!("Process {} still alive, sending SIGKILL", pid);

            let kill_result = unsafe { libc::kill(pid, libc::SIGKILL) };
            if kill_result != 0 {
                let errno = std::io::Error::last_os_error();
                if errno.raw_os_error() != Some(libc::ESRCH) {
                    warn!("SIGKILL failed: {}", errno);
                }
            }

            // Wait for SIGKILL to take effect
            tokio::time::sleep(Duration::from_millis(200)).await;

            // Final check
            if ProcessUtils::process_exists(pid as u32) {
                error!("Process {} still exists after SIGKILL", pid);
                return Err(anyhow!("Failed to terminate process {}", pid));
            }
        }

        info!("Process {} terminated", pid);
        Ok(())
    }
}

/// Simple process utilities
pub struct ProcessUtils;

impl ProcessUtils {
    /// Check if a process exists
    pub fn process_exists(pid: u32) -> bool {
        use sysinfo::{Pid, ProcessesToUpdate, System};

        // sysinfo cannot list processes on an unsupported platform; report the
        // process as absent there, as sysinfo 0.39's empty snapshot did.
        let Ok(mut system) = System::new_all() else {
            return false;
        };
        system.refresh_processes(ProcessesToUpdate::All, true);
        system.process(Pid::from_u32(pid)).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::process::Command;

    #[tokio::test]
    async fn test_process_group_configuration() {
        let mut command = Command::new("/bin/echo");
        command.arg("test");

        ProcessGroup::configure_command(&mut command);

        let output = command
            .output()
            .await
            .expect("spawn /bin/echo in a new process group");
        assert!(output.status.success());
        assert_eq!(output.stdout, b"test\n");
    }

    #[test]
    fn test_process_exists() {
        // Current process should exist
        let current_pid = std::process::id();
        assert!(ProcessUtils::process_exists(current_pid));

        // Non-existent PID
        let fake_pid = 99999999;
        assert!(!ProcessUtils::process_exists(fake_pid));
    }

    #[tokio::test]
    async fn test_terminate_child_reaps_only_its_own_process() {
        let mut unrelated = std::process::Command::new("/usr/bin/true")
            .spawn()
            .expect("spawn unrelated child");
        let mut child = Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn child");

        ProcessTerminator::terminate_child(&mut child, Duration::from_secs(1))
            .await
            .expect("terminate and reap child");
        assert!(child.try_wait().expect("inspect child status").is_some());
        assert!(unrelated
            .wait()
            .expect("unrelated child remains waitable")
            .success());
    }
}
