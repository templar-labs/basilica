"""Hermetic checks for the Veritas build-context staging contract."""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).with_name("stage-veritas.sh")
DOCKERFILE = SCRIPT.with_name("Dockerfile")
DEPLOY_SCRIPT = SCRIPT.with_name("deploy.sh")
VERIFIER = "basilica-veritas-verifier"
EXECUTOR = "basilica-veritas-executor"
NAMES = (EXECUTOR, VERIFIER)
# The staged layout is flat, under the binaries' own names
STAGED = {
    EXECUTOR: pathlib.Path(EXECUTOR),
    VERIFIER: pathlib.Path(VERIFIER),
}


def write_elf_fixture(path: pathlib.Path, marker: bytes = b"") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4:6] = b"\x02\x01"  # 64-bit, little-endian
    header[18:20] = b"\x3e\x00"  # x86-64
    body = bytes(header) + marker
    path.write_bytes(body + bytes(65536 - len(body)))


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_sums(directory: pathlib.Path, names=NAMES, **overrides: str) -> pathlib.Path:
    lines = [f"{overrides.get(name, sha256(directory / name))}  {name}" for name in names]
    sums = directory / "SHA256SUMS"
    sums.write_text("\n".join(lines) + "\n")
    return sums


class StageVeritasTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.source = self.root / "source"
        self.destination = self.root / "staged"
        self.script = self.root / SCRIPT.name
        shutil.copy2(SCRIPT, self.script)

    def make_release(self) -> None:
        """A release whose hashes a reviewed change has pinned"""
        for name in NAMES:
            write_elf_fixture(self.source / name, name.encode())
        write_sums(self.source)
        text = SCRIPT.read_text()
        for variable, name in (("VERIFIER", VERIFIER), ("EXECUTOR", EXECUTOR)):
            text, count = re.subn(
                rf'(?m)^{variable}_SHA256="[0-9a-f]*"$',
                f'{variable}_SHA256="{sha256(self.source / name)}"',
                text,
            )
            self.assertEqual(count, 1, variable)
        self.script.write_text(text)

    def run_stage(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.script), "--destination", str(self.destination), *args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def assert_nothing_staged(self) -> None:
        for staged in STAGED.values():
            self.assertFalse((self.destination / staged).exists())
        self.assertFalse((self.destination / "SHA256SUMS").exists())

    def test_verified_release_is_staged_in_the_expected_layout(self) -> None:
        self.make_release()

        result = self.run_stage("--source-dir", str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, staged_path in STAGED.items():
            staged = self.destination / staged_path
            self.assertEqual(staged.read_bytes(), (self.source / name).read_bytes())
            self.assertTrue(staged.stat().st_mode & stat.S_IXUSR)
        self.assertEqual(
            (self.destination / "SHA256SUMS").read_text(), (self.source / "SHA256SUMS").read_text()
        )
        # No stage directory is left behind
        self.assertEqual(
            [p.name for p in self.destination.iterdir() if p.name.startswith(".veritas-stage")], []
        )

    def test_modified_binary_is_rejected_and_nothing_is_staged(self) -> None:
        self.make_release()
        tampered = self.source / VERIFIER
        write_elf_fixture(tampered, b"tampered")

        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assert_nothing_staged()

    def test_a_replaced_binary_with_its_own_checksums_is_rejected(self) -> None:
        self.make_release()
        write_elf_fixture(self.source / VERIFIER, b"replaced")
        write_sums(self.source)

        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("the pinned release is", result.stderr)
        self.assert_nothing_staged()

    def test_nothing_is_staged_until_both_binaries_are_pinned(self) -> None:
        for variable in ("VERIFIER", "EXECUTOR"):
            self.make_release()
            unpinned = re.sub(
                rf"(?m)^{variable}_SHA256=.*$", f'{variable}_SHA256=""', self.script.read_text()
            )
            self.script.write_text(unpinned)
            result = self.run_stage("--source-dir", str(self.source))
            self.assertNotEqual(result.returncode, 0, variable)
            self.assertIn("No Veritas release is pinned", result.stderr)
            self.assert_nothing_staged()

    def test_a_bad_second_binary_leaves_the_first_unstaged(self) -> None:
        self.make_release()
        # The executor verifies first; break the verifier only
        write_elf_fixture(self.source / VERIFIER, b"other")

        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assert_nothing_staged()

    def test_missing_checksums_or_binary_is_rejected(self) -> None:
        self.make_release()
        (self.source / "SHA256SUMS").unlink()
        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing SHA256SUMS", result.stderr)
        self.assert_nothing_staged()

        self.make_release()
        (self.source / EXECUTOR).unlink()
        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing Veritas binary", result.stderr)
        self.assert_nothing_staged()

    def test_checksum_file_must_list_exactly_the_two_binaries_once(self) -> None:
        for names in ([EXECUTOR], [VERIFIER], [EXECUTOR, EXECUTOR, VERIFIER]):
            self.make_release()
            write_sums(self.source, names)
            result = self.run_stage("--source-dir", str(self.source))
            self.assertNotEqual(result.returncode, 0, names)
            self.assertIn("exactly once", result.stderr)
            self.assert_nothing_staged()

        self.make_release()
        write_elf_fixture(self.source / "extra", b"x")
        write_sums(self.source, [EXECUTOR, VERIFIER, "extra"])
        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unexpected file", result.stderr)
        self.assert_nothing_staged()

    def test_malformed_checksum_lines_are_rejected(self) -> None:
        good = sha256(self.source / EXECUTOR) if (self.source / EXECUTOR).exists() else "0" * 64
        for line in (
            "not a checksum line",
            f"{good[:63]}  {EXECUTOR}",
            f"{good} {EXECUTOR}; touch pwned",
            f"{good}  ../{EXECUTOR}",
            f"{good}  {EXECUTOR} extra",
        ):
            self.make_release()
            (self.source / "SHA256SUMS").write_text(line + "\n")
            result = self.run_stage("--source-dir", str(self.source))
            self.assertNotEqual(result.returncode, 0, line)
            self.assert_nothing_staged()
            self.assertFalse((self.root / "pwned").exists())

    def test_binary_mode_marker_and_uppercase_hashes_are_accepted(self) -> None:
        self.make_release()
        lines = [f"{sha256(self.source / n).upper()} *{n}" for n in NAMES]
        (self.source / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        result = self.run_stage("--source-dir", str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_non_elf_and_wrong_architecture_are_rejected(self) -> None:
        self.make_release()
        (self.source / EXECUTOR).write_bytes(b"#!/bin/sh\necho hi\n" + bytes(70000))
        write_sums(self.source)
        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a complete x86-64 ELF", result.stderr)

        self.make_release()
        arm = bytearray((self.source / VERIFIER).read_bytes())
        arm[18:20] = b"\xb7\x00"  # aarch64
        (self.source / VERIFIER).write_bytes(bytes(arm))
        write_sums(self.source)
        result = self.run_stage("--source-dir", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assert_nothing_staged()

    def test_pinned_public_blob_mode_is_gone(self) -> None:
        # No source directory: the old behaviour downloaded pinned blobs
        mock_bin = self.root / "mock-bin"
        mock_bin.mkdir()
        called = self.root / "network-used"
        for tool in ("curl", "wget"):
            mock = mock_bin / tool
            mock.write_text(f"#!/bin/sh\ntouch {called}\nexit 1\n")
            mock.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{mock_bin}:{env['PATH']}"

        result = self.run_stage(env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Usage", result.stderr)
        self.assertFalse(called.exists())

        # The removed --custom switch is refused, not ignored
        self.make_release()
        result = self.run_stage("--source-dir", str(self.source), "--custom")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unknown option", result.stderr)
        self.assertFalse(called.exists())
        self.assertNotIn("raw.githubusercontent.com", SCRIPT.read_text())

    def test_build_script_verifies_and_stages_into_the_docker_context(self) -> None:
        self.make_release()
        workspace = self.root / "workspace"
        scripts = workspace / "scripts" / "verifier"
        scripts.mkdir(parents=True)
        shutil.copy2(self.script, scripts / SCRIPT.name)
        shutil.copy2(SCRIPT.with_name("build.sh"), scripts / "build.sh")
        mock_bin = self.root / "mock-bin"
        mock_bin.mkdir()
        docker_log = self.root / "docker-args"
        mock_docker = mock_bin / "docker"
        mock_docker.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$MOCK_DOCKER_LOG\"\n")
        mock_docker.chmod(0o755)
        env = os.environ.copy()
        env.update(PATH=f"{mock_bin}:{env['PATH']}", MOCK_DOCKER_LOG=str(docker_log))

        def build(*extra: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["bash", str(scripts / "build.sh"), "--no-extract", *extra],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )

        result = build("--veritas-binaries", str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in (*NAMES, "SHA256SUMS"):
            self.assertTrue((workspace / "bin" / name).is_file(), name)
        self.assertNotIn("VERITAS_BINARY_SOURCE", docker_log.read_text())

        # A tampered release never reaches the Docker context
        shutil.rmtree(workspace / "bin")
        write_elf_fixture(self.source / EXECUTOR, b"tampered")
        result = build("--veritas-binaries", str(self.source))
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((workspace / "bin" / EXECUTOR).exists())

        # Without binaries the image still builds, with a warning, and nothing stale is left
        (workspace / "bin").mkdir(exist_ok=True)
        (workspace / "bin" / VERIFIER).write_bytes(b"stale")
        result = build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("veritas_failed", result.stderr)
        self.assertFalse((workspace / "bin" / VERIFIER).exists())

    def test_dockerfile_stages_only_verified_input_and_never_downloads(self) -> None:
        dockerfile = DOCKERFILE.read_text()
        self.assertIn("stage-veritas --destination /opt/basilica/bin", dockerfile)
        self.assertIn("--source-dir /tmp/veritas-input", dockerfile)
        self.assertNotIn("--custom", dockerfile)
        self.assertNotIn("VERITAS_BINARY_SOURCE", dockerfile)
        # Missing binaries are tolerated: the image runs and refuses verification
        self.assertIn("veritas_failed", dockerfile)

    def test_ssh_deploy_uses_flat_paths_for_staged_files(self) -> None:
        deploy_source = DEPLOY_SCRIPT.read_text()
        deploy_function = "deploy_veritas_binaries() {" + deploy_source.split(
            "deploy_veritas_binaries() {", 1
        )[1].split("\ndeploy_binary() {", 1)[0]

        for directory, override in ((self.root / "bin", False), (self.root / "custom", True)):
            for name in NAMES:
                binary = directory / name
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_bytes(b"test binary")
            script = (
                "set -euo pipefail\n"
                f"VERITAS_BINARIES_DIR={shlex.quote(str(directory)) if override else ''}\n"
                "log() { :; }\n"
                "ssh_cmd() { printf 'ssh:%s\\n' \"$1\"; }\n"
                "scp_file() { printf 'scp:%s=>%s\\n' \"$1\" \"$2\"; }\n"
                f"{deploy_function}\n"
                "deploy_veritas_binaries\n"
            )
            result = subprocess.run(
                ["bash", "-c", script],
                cwd=self.root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in NAMES:
                source_path = str(directory) if override else "./bin"
                self.assertIn(
                    f"scp:{source_path}/{name}=>/opt/basilica/bin/{name}",
                    result.stdout,
                )


if __name__ == "__main__":
    unittest.main()
