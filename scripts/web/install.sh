#!/bin/bash
set -e

# Templar CLI installation script
# Usage: curl -sSL https://tplr.ai/install.sh | bash
#
# Installs the `tplr` command to ~/.tplr/bin (TPLR_DIR overrides it) with the
# pre-rename names `basilica` and `bs` as links to it, so scripts that call
# `basilica` keep working. An install made by an earlier version of this script
# (~/.basilica/bin/basilica) is moved over: its `basilica` and `bs` become links
# to the new `tplr`, and ~/.basilica/env forwards to ~/.tplr/env, so existing
# shell profiles keep working unchanged.

BINARY_NAME="tplr"
# Pre-rename command names, installed as links to $BINARY_NAME.
LEGACY_NAMES="basilica bs"
GITHUB_REPO="templar-labs/basilica"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --repo)
            GITHUB_REPO="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--repo owner/repo]"
            exit 1
            ;;
    esac
done

TEMP_DIR=$(mktemp -d)
TEMP_BINARY="$TEMP_DIR/$BINARY_NAME"

# Determine install directory (TPLR_DIR, else the pre-rename BASILICA_DIR, else ~/.tplr)
TPLR_DIR="${TPLR_DIR:-${BASILICA_DIR:-$HOME/.tplr}}"
INSTALL_DIR="$TPLR_DIR/bin"
# Where earlier versions of this script installed `basilica`.
LEGACY_DIR="$HOME/.basilica"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Show ASCII art
show_logo() {
    echo -e "${CYAN}"
    cat << 'EOF'
   /$$                         /$$
  | $$                        | $$
 /$$$$$$    /$$$$$$   /$$$$$$ | $$  /$$$$$$
|_  $$_/   /$$__  $$ /$$__  $$| $$ /$$__  $$
  | $$    | $$  \ $$| $$  \ $$| $$| $$  \__/
  | $$ /$$| $$  | $$| $$  | $$| $$| $$
  |  $$$$/| $$$$$$$/| $$$$$$$/| $$| $$
   \___/  | $$____/ | $$____/ |__/|__/
          | $$      | $$
          | $$      | $$
          |__/      |__/

EOF
    echo -e "${NC}"
}

# Print colored output
print_info() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_step() {
    echo -e "${BLUE}→${NC} $1"
}

# Open the controlling terminal for prompts, including during `curl | bash`.
open_interactive_terminal() {
    if [ -n "${TPLR_NON_INTERACTIVE:-}" ] || [ -n "${BASILICA_NON_INTERACTIVE:-}" ]; then
        return 1
    fi

    { exec 3<>/dev/tty; } 2>/dev/null
}

# Cleanup function
cleanup() {
    rm -rf "$TEMP_DIR"
}
trap cleanup EXIT

# Check and setup installation directory
setup_install_dir() {
    mkdir -p "$INSTALL_DIR"
}

# Remove binaries left by the oldest install layout (before ~/.basilica).
# Old locations: ~/.local/bin or /usr/local/bin.
# Does NOT modify shell profiles — the new env file appended by setup_shells()
# naturally overrides the old PATH/completion lines.
migrate_from_old_install() {
    for old_dir in "$HOME/.local/bin" "/usr/local/bin"; do
        if [ -f "$old_dir/basilica" ]; then
            print_step "Removing old binary from $old_dir..."
            rm -f "$old_dir/basilica" 2>/dev/null || true
            rm -f "$old_dir/bs" 2>/dev/null || true
            print_info "Cleaned up old install location"
        fi
    done
}

# Detect all installed shells on the system
detect_installed_shells() {
    local shells=""
    if command -v bash >/dev/null 2>&1; then
        shells="bash"
    fi
    if command -v zsh >/dev/null 2>&1; then
        shells="${shells:+$shells }zsh"
    fi
    if command -v fish >/dev/null 2>&1; then
        shells="${shells:+$shells }fish"
    fi
    echo "$shells"
}

# Get profile file for a given shell type
get_profile_for_shell() {
    local shell_type="$1"

    case "$shell_type" in
        zsh)
            echo "$HOME/.zshrc"
            ;;
        fish)
            echo "$HOME/.config/fish/config.fish"
            ;;
        bash|*)
            if [ -f "$HOME/.bashrc" ]; then
                echo "$HOME/.bashrc"
            elif [ -f "$HOME/.bash_profile" ]; then
                echo "$HOME/.bash_profile"
            else
                echo "$HOME/.profile"
            fi
            ;;
    esac
}

# Create env files in TPLR_DIR for shell setup
# These are self-contained files that handle PATH and completions,
# following the pattern used by cargo (~/.cargo/env) and deno (~/.deno/env).
create_env_files() {
    # $TPLR_DIR/env (sh-compatible, sourced by bash & zsh)
    cat > "$TPLR_DIR/env" << ENVEOF
#!/bin/sh
# tplr shell setup (sourced by bash and zsh)

# Add to PATH if not already present (cargo-style dedup)
case ":\${PATH}:" in
    *:"$INSTALL_DIR":*)
        ;;
    *)
        export PATH="$INSTALL_DIR:\$PATH"
        ;;
esac

# tplr completions, also for the pre-rename names basilica and bs
if [ -n "\$BASH_VERSION" ]; then
    eval "\$(COMPLETE=bash tplr)" 2>/dev/null
    eval "\$(complete -p tplr 2>/dev/null | sed 's/ tplr\$/ basilica/')" 2>/dev/null
    eval "\$(complete -p tplr 2>/dev/null | sed 's/ tplr\$/ bs/')" 2>/dev/null
elif [ -n "\$ZSH_VERSION" ]; then
    eval "\$(COMPLETE=zsh tplr)" 2>/dev/null
    compdef basilica=tplr bs=tplr 2>/dev/null
fi
ENVEOF

    # $TPLR_DIR/env.fish
    cat > "$TPLR_DIR/env.fish" << FISHEOF
# tplr shell setup (sourced by fish)

# Add to PATH if not already present
if not contains "$INSTALL_DIR" \$PATH
    set -x PATH "$INSTALL_DIR" \$PATH
end

# tplr completions, also for the pre-rename names basilica and bs
COMPLETE=fish tplr | source 2>/dev/null
complete -c basilica -w tplr 2>/dev/null
complete -c bs -w tplr 2>/dev/null
FISHEOF

    print_info "Created shell env files in $TPLR_DIR"
}

# Point an install made by an earlier version of this script (~/.basilica) at
# the new one: its `basilica` and `bs` become links to the new `tplr`, and its
# env files forward to the new ones, so shell profiles that source
# ~/.basilica/env keep working.
migrate_legacy_install() {
    if [ ! -d "$LEGACY_DIR" ] || [ "$LEGACY_DIR" = "$TPLR_DIR" ]; then
        return 0
    fi

    print_step "Moving the earlier install in $LEGACY_DIR to $TPLR_DIR..."

    if [ -d "$LEGACY_DIR/bin" ]; then
        for name in $LEGACY_NAMES; do
            if [ -e "$LEGACY_DIR/bin/$name" ] || [ -L "$LEGACY_DIR/bin/$name" ]; then
                ln -sf "$INSTALL_DIR/$BINARY_NAME" "$LEGACY_DIR/bin/$name" 2>/dev/null || \
                    print_warning "Could not replace $LEGACY_DIR/bin/$name"
            fi
        done
    fi

    if [ -f "$LEGACY_DIR/env" ]; then
        cat > "$LEGACY_DIR/env" << ENVEOF
#!/bin/sh
# basilica is now tplr: this file forwards to the tplr shell setup.
[ -f "$TPLR_DIR/env" ] && . "$TPLR_DIR/env"
ENVEOF
    fi
    if [ -f "$LEGACY_DIR/env.fish" ]; then
        cat > "$LEGACY_DIR/env.fish" << FISHEOF
# basilica is now tplr: this file forwards to the tplr shell setup.
test -f "$TPLR_DIR/env.fish"; and source "$TPLR_DIR/env.fish"
FISHEOF
    fi

    print_info "Earlier install now points at $INSTALL_DIR/$BINARY_NAME"
}

# Add a source line to a shell's profile file
add_source_to_profile() {
    local shell_type="$1"
    local profile_file="$2"
    local source_line

    if [ "$shell_type" = "fish" ]; then
        source_line="source \"$TPLR_DIR/env.fish\""
    else
        source_line=". \"$TPLR_DIR/env\""
    fi

    # Ensure profile directory exists (important for fish where ~/.config/fish/ may not exist)
    mkdir -p "$(dirname "$profile_file")" 2>/dev/null || true

    # Already set up: this install's env file, or the pre-rename
    # ~/.basilica/env, which migrate_legacy_install() made forward here.
    if [ -f "$profile_file" ] && grep -qF "$TPLR_DIR/env" "$profile_file" 2>/dev/null; then
        return 0
    fi
    if [ -f "$profile_file" ] && [ -f "$LEGACY_DIR/env" ] && grep -qF ".basilica/env" "$profile_file" 2>/dev/null; then
        return 0
    fi

    if echo "$source_line" >> "$profile_file" 2>/dev/null; then
        print_info "Added tplr env to $profile_file"
    else
        print_warning "Could not update $profile_file automatically"
        print_info "Please add this to your $profile_file: $source_line"
    fi
}

# Detect architecture
detect_arch() {
    local arch
    arch=$(uname -m)
    case $arch in
        x86_64)
            echo "amd64"
            ;;
        aarch64|arm64)
            echo "arm64"
            ;;
        *)
            print_error "Unsupported architecture: $arch"
            print_info "Supported architectures: x86_64, aarch64"
            exit 1
            ;;
    esac
}

# Detect operating system
detect_os() {
    local os
    os=$(uname -s | tr '[:upper:]' '[:lower:]')
    case $os in
        linux)
            echo "linux"
            ;;
        darwin)
            echo "darwin"
            ;;
        *)
            print_error "Unsupported OS: $os"
            print_info "Supported operating systems: Linux, macOS"
            exit 1
            ;;
    esac
}

# Get Rust target triple for the current platform
get_rust_target() {
    local os
    local arch
    os=$(detect_os)
    arch=$(detect_arch)

    case "${os}-${arch}" in
        linux-amd64)
            echo "x86_64-unknown-linux-musl"
            ;;
        linux-arm64)
            echo "aarch64-unknown-linux-musl"
            ;;
        darwin-amd64)
            echo "x86_64-apple-darwin"
            ;;
        darwin-arm64)
            echo "aarch64-apple-darwin"
            ;;
        *)
            print_error "Unsupported platform: ${os}-${arch}"
            exit 1
            ;;
    esac
}

# Check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Get latest CLI release tag from GitHub (tags keep the pre-rename
# `basilica-cli-v*` form so older CLIs and installers keep finding releases)
get_latest_cli_release() {
    local releases_json

    print_step "Fetching latest release information from GitHub..." >&2

    # Fetch releases from GitHub API
    if command_exists curl; then
        releases_json=$(curl -fsSL "https://api.github.com/repos/$GITHUB_REPO/releases" 2>/dev/null)
    elif command_exists wget; then
        releases_json=$(wget -qO- "https://api.github.com/repos/$GITHUB_REPO/releases" 2>/dev/null)
    else
        print_error "Neither curl nor wget found" >&2
        return 1
    fi

    # Check if API call was successful
    if [ -z "$releases_json" ]; then
        print_error "Failed to fetch releases from GitHub" >&2
        print_info "Please check your internet connection or try again later" >&2
        return 1
    fi

    # Check for rate limiting
    if echo "$releases_json" | grep -q "API rate limit exceeded"; then
        print_error "GitHub API rate limit exceeded" >&2
        print_info "Please try again later or download manually from:" >&2
        print_info "  https://github.com/$GITHUB_REPO/releases" >&2
        return 1
    fi

    # Parse JSON to find latest non-prerelease basilica-cli-v* tag
    # Pipeline explanation:
    # 1. grep -E '"tag_name"|"prerelease"' - Extract only tag_name and prerelease lines
    # 2. grep -B1 '"prerelease": false' - Find non-prerelease entries and include 1 line before (the tag_name)
    # 3. grep 'tag_name' - Filter to only tag_name lines from the previous output
    # 4. grep 'basilica-cli-v' - Keep only tags starting with basilica-cli-v
    # 5. cut -d '"' -f 4 - Extract the tag value between quotes
    # 6. sort -V -r - Sort by version number (descending)
    # 7. head -1 - Take the highest version
    local latest_tag
    latest_tag=$(echo "$releases_json" | \
        grep -E '"tag_name"|"prerelease"' | \
        grep -B1 '"prerelease": false' | \
        grep 'tag_name' | \
        grep 'basilica-cli-v' | \
        cut -d '"' -f 4 | \
        sort -V -r | \
        head -1)

    if [ -z "$latest_tag" ]; then
        print_error "No stable basilica-cli releases found" >&2
        print_info "Please check https://github.com/$GITHUB_REPO/releases" >&2
        return 1
    fi

    echo "$latest_tag"
    return 0
}

# Install dependencies
check_dependencies() {
    if ! command_exists curl && ! command_exists wget; then
        print_error "Please install curl or wget first"
        exit 1
    fi
}

# Download binary
download_binary() {
    local arch
    local os
    local target
    local latest_tag

    # Get latest release tag first (this will print "Fetching latest release information...")
    latest_tag=$(get_latest_cli_release 2>/dev/null || true)
    if [ -z "$latest_tag" ]; then
        print_error "Unable to fetch latest version (rate limited). Try again in a few minutes."
        exit 1
    fi

    # Extract version number for display
    local version
    version="${latest_tag#basilica-cli-v}"
    print_info "Found latest version: v$version"

    # Detect platform
    arch=$(detect_arch)
    os=$(detect_os)
    target=$(get_rust_target)

    print_step "Checking availability for ${os}-${arch} (${target})..."

    # Releases since the rename ship tplr-<version>-<target>.tar.gz; earlier ones
    # only basilica-<version>-<target>.tar.gz (holding a `basilica` binary).
    local archive_prefix=""
    local download_url=""
    local http_status=""
    local prefix
    for prefix in "$BINARY_NAME" basilica; do
        download_url="https://github.com/${GITHUB_REPO}/releases/download/${latest_tag}/${prefix}-${version}-${target}.tar.gz"
        if command_exists curl; then
            http_status=$(curl -o /dev/null -s -w "%{http_code}" -I -L "$download_url" 2>/dev/null)
        elif command_exists wget; then
            http_status=$(wget --spider -S "$download_url" 2>&1 | grep "HTTP/" | awk '{print $2}' | tail -1)
        else
            http_status="000"
        fi
        if [ "$http_status" != "404" ]; then
            archive_prefix="$prefix"
            break
        fi
    done
    local temp_archive="$TEMP_DIR/archive.tar.gz"

    if [ -z "$archive_prefix" ]; then
        print_error "Archive not found for your platform: ${target}"
        print_info "This combination may not be supported in release $latest_tag"
        print_info "Check available archives at: https://github.com/$GITHUB_REPO/releases/tag/$latest_tag"
        exit 1
    elif [ "$http_status" = "403" ]; then
        print_error "Access denied to archive (HTTP 403)"
        print_info "The release may be private or access may be restricted"
        print_info "URL attempted: $download_url"
        exit 1
    elif [ "$http_status" != "200" ] && [ "$http_status" != "302" ] && [ "$http_status" != "301" ]; then
        print_warning "Unexpected response from GitHub (HTTP $http_status)"
        print_info "Attempting download anyway..."
    fi

    print_step "Downloading Templar CLI v$version..."

    if command_exists curl; then
        if ! curl -fsSL -L "$download_url" -o "$temp_archive" 2>/dev/null; then
            local curl_exit_code=$?
            if [ $curl_exit_code -eq 22 ]; then
                print_error "HTTP error from GitHub (likely 403 or 404)"
                print_info "The archive may not be available for ${target} in release $latest_tag"
                exit 1
            else
                print_error "Download failed"
                print_info "URL attempted: $download_url"
                print_info "Please check your network connection and try again"
                exit 1
            fi
        fi
    elif command_exists wget; then
        if ! wget -q "$download_url" -O "$temp_archive" 2>/dev/null; then
            print_error "Download failed"
            print_info "URL attempted: $download_url"
            print_info "Please check your network connection and try again"
            exit 1
        fi
    fi

    if [ ! -f "$temp_archive" ] || [ ! -s "$temp_archive" ]; then
        print_error "Download failed - archive is missing or empty"
        print_info "URL attempted: $download_url"
        print_info "Please verify the archive is available for your platform at:"
        print_info "  https://github.com/$GITHUB_REPO/releases/tag/$latest_tag"
        exit 1
    fi

    verify_checksum "$download_url" "$temp_archive"

    print_step "Extracting binary from archive..."

    # Extract the binary from the tarball
    if ! tar -xzf "$temp_archive" -C "$TEMP_DIR" 2>/dev/null; then
        print_error "Failed to extract archive"
        print_info "The downloaded archive may be corrupted"
        exit 1
    fi

    # A pre-rename archive holds `basilica`: it is the same CLI, installed as tplr.
    if [ ! -f "$TEMP_BINARY" ] && [ -f "$TEMP_DIR/$archive_prefix" ]; then
        mv -f "$TEMP_DIR/$archive_prefix" "$TEMP_BINARY"
    fi

    # Verify the extracted binary exists
    if [ ! -f "$TEMP_BINARY" ]; then
        print_error "Binary not found in archive"
        print_info "Expected to find '$archive_prefix' in the archive"
        exit 1
    fi
}

# Print the SHA-256 of a file, with whichever tool the system has.
sha256_of() {
    if command_exists sha256sum; then
        sha256sum "$1" | awk '{print $1}'
    elif command_exists shasum; then
        shasum -a 256 "$1" | awk '{print $1}'
    elif command_exists openssl; then
        openssl dgst -sha256 "$1" | awk '{print $NF}'
    fi
}

# Check a downloaded archive against the .sha256 file published next to it in the
# release, before anything is extracted or installed. Fails closed: a missing
# checksum file, no hashing tool, or a mismatch stops the install.
verify_checksum() {
    local url="$1"
    local archive="$2"
    local sum_file="$TEMP_DIR/archive.sha256"

    print_step "Verifying checksum..."
    if command_exists curl; then
        curl -fsSL "${url}.sha256" -o "$sum_file" 2>/dev/null || true
    elif command_exists wget; then
        wget -q "${url}.sha256" -O "$sum_file" 2>/dev/null || true
    fi
    if [ ! -s "$sum_file" ]; then
        print_error "No checksum published for this archive: ${url}.sha256"
        print_info "Not installing an archive that cannot be verified"
        exit 1
    fi

    local expected actual
    expected=$(awk 'NR==1 {print tolower($1)}' "$sum_file")
    actual=$(sha256_of "$archive" | tr 'A-F' 'a-f')
    if [ -z "$actual" ]; then
        print_error "No SHA-256 tool found (need sha256sum, shasum or openssl)"
        exit 1
    fi
    if [ "${#expected}" -ne 64 ] || [ "$expected" != "$actual" ]; then
        print_error "Checksum mismatch: the download does not match the published SHA-256"
        print_info "Expected: $expected"
        print_info "Got:      $actual"
        exit 1
    fi
    print_info "Checksum verified (SHA-256 $actual)"
}

# Verify binary
verify_binary() {
    chmod +x "$TEMP_BINARY"

    if ! "$TEMP_BINARY" --help >/dev/null 2>&1; then
        print_error "Binary verification failed"
        exit 1
    fi
}

# Check if binary already exists and prompt user
check_existing_installation() {
    # Find existing binary: check new location first, then the pre-rename ones
    local existing_binary=""
    for candidate in "$INSTALL_DIR/$BINARY_NAME" "$LEGACY_DIR/bin/basilica" "$HOME/.local/bin/basilica" "/usr/local/bin/basilica"; do
        if [ -f "$candidate" ]; then
            existing_binary="$candidate"
            break
        fi
    done

    if [ -n "$existing_binary" ]; then
        echo
        print_warning "The CLI is already installed at $existing_binary"

        # Try to get current version
        local current_version
        local current_version_clean
        if current_version=$("$existing_binary" --version 2>/dev/null | head -n1); then
            # Extract just the version number (e.g., "tplr 0.1.0" -> "0.1.0")
            current_version_clean="${current_version#"${current_version%%[0-9]*}"}"
            current_version_clean="${current_version_clean%%[!0-9.]*}"
        else
            current_version_clean="unknown"
        fi

        # Try to fetch latest version
        local latest_tag
        local latest_version_clean
        print_step "Checking for latest version..."

        # Suppress the "Fetching latest release information..." message from get_latest_cli_release
        latest_tag=$(get_latest_cli_release 2>/dev/null || true)

        if [ -n "$latest_tag" ]; then
            # Extract version from tag (e.g., "basilica-cli-v0.2.0" -> "0.2.0")
            latest_version_clean="${latest_tag#basilica-cli-v}"
        else
            latest_version_clean="unable to fetch"
        fi

        # Display version comparison
        if [ "$latest_version_clean" != "unable to fetch" ]; then
            echo
            if [ "$current_version_clean" != "unknown" ]; then
                print_info "Current version: v$current_version_clean"
            else
                print_info "Current version: unable to determine"
            fi

            print_info "Latest version:  v$latest_version_clean"

            # An install under the pre-rename name moves to tplr whatever its version.
            if [ "$existing_binary" != "$INSTALL_DIR/$BINARY_NAME" ]; then
                print_info "Installing it as 'tplr' ('basilica' keeps working)."
                return 0
            fi

            # Check if versions match
            if [ "$current_version_clean" = "$latest_version_clean" ]; then
                print_info "You already have the latest version!"
                exit 0
            elif [ "$current_version_clean" != "unknown" ]; then
                print_warning "Update available!"
            fi
        else
            echo
            print_warning "Unable to check for updates (rate limited). Try again in a few minutes."
            exit 0
        fi

        echo
        if ! open_interactive_terminal; then
            print_info "Skipping update in non-interactive mode."
            print_info "To update later, run: tplr upgrade"
            exit 0
        fi

        # Prompt for update
        printf "Do you want to update? [y/N]: " >&3

        if read -r response <&3; then
            exec 3>&-
            case "$response" in
                [yY][eE][sS]|[yY])
                    print_info "Proceeding with installation..."
                    return 0
                    ;;
                *)
                    print_info "Installation cancelled."
                    exit 0
                    ;;
            esac
        else
            exec 3>&-
            print_info "Cannot read user input; skipping update."
            print_info "To update later, run: tplr upgrade"
            exit 0
        fi
    fi
}

# Clean up old backups
cleanup_old_backups() {
    # Clean up old binary backups silently
    for backup in "$INSTALL_DIR/$BINARY_NAME.backup."*; do
        if [ -f "$backup" ]; then
            rm -f "$backup" 2>/dev/null
        fi
    done

    # Clean up old config backups silently
    local config_dir
    for config_dir in "$HOME/.config/tplr" "$HOME/.config/basilica"; do
        for config_backup in "$config_dir/config.toml.bak."*; do
            if [ -f "$config_backup" ]; then
                rm -f "$config_backup" 2>/dev/null
            fi
        done
    done
}

# Install binary
install_binary() {
    print_step "Installing to $INSTALL_DIR..."

    # Directly overwrite existing binary
    mv -f "$TEMP_BINARY" "$INSTALL_DIR/$BINARY_NAME"
    chmod +x "$INSTALL_DIR/$BINARY_NAME"

    # Pre-rename names as links (relative, so they survive directory moves)
    local name
    for name in $LEGACY_NAMES; do
        if (cd "$INSTALL_DIR" && ln -sf "$BINARY_NAME" "$name") 2>/dev/null; then
            print_info "'$name' (pre-rename name) links to '$BINARY_NAME'"
        else
            print_warning "Failed to create the '$name' link"
        fi
    done
}

# Setup shells: create env files and add source lines to profiles
setup_shells() {
    create_env_files
    migrate_legacy_install

    local installed_shells
    installed_shells="$(detect_installed_shells)"

    print_step "Configuring shells: $installed_shells"

    for shell in $installed_shells; do
        local profile
        profile="$(get_profile_for_shell "$shell")"
        add_source_to_profile "$shell" "$profile"
    done
}

# Offer to install Templar skills when a controlling terminal is available.
prompt_install_skills() {
    if ! open_interactive_terminal; then
        echo
        print_info "Skipping Templar skills installation in non-interactive mode."
        print_info "To install Templar skills later, run: tplr skills install"
        return 0
    fi

    echo
    printf "Would you like to install Templar skills for your AI coding tools? [y/N]: " >&3

    local response
    if ! read -r response <&3; then
        exec 3>&-
        print_info "Cannot read user input; skipping Templar skills installation."
        print_info "To install Templar skills later, run: tplr skills install"
        return 0
    fi

    case "$response" in
        [yY][eE][sS]|[yY])
            print_step "Installing Templar skills..."
            if ! "$INSTALL_DIR/$BINARY_NAME" skills install <&3; then
                print_warning "The Templar CLI was installed, but Templar skills installation failed"
                print_info "Retry with: tplr skills install"
            fi
            ;;
        *)
            print_info "Skipping Templar skills installation"
            ;;
    esac

    exec 3>&-
}

# Show completion message
show_completion() {
    local installed_shells
    installed_shells="$(detect_installed_shells)"

    echo
    print_info "Templar CLI installed successfully!"
    print_info "The command is 'tplr'; the earlier names 'basilica' and 'bs' still work"
    echo

    print_info "PATH and completions configured for: $installed_shells"
    print_info "Please restart your terminal or run:"
    echo -e "  ${CYAN}source \"$TPLR_DIR/env\"${NC}      (bash/zsh)"
    echo -e "  ${CYAN}source \"$TPLR_DIR/env.fish\"${NC}  (fish)"
    echo

    echo "Get started:"
    echo "  tplr login                    # Log in to Templar"
    echo "  tplr ls                       # List available GPUs"
    echo "  tplr up                       # Start a GPU rental"
    echo "  tplr exec \"python train.py\" --target <uid>  # Run your code"
    echo "  tplr down <uid>               # Terminate rental"
    echo
    echo "Use TAB to autocomplete commands and options!"
    echo
}

# Main installation flow
main() {
    show_logo
    echo "Welcome to the Templar CLI installer!"
    echo

    setup_install_dir
    migrate_from_old_install
    check_existing_installation
    check_dependencies
    cleanup_old_backups
    download_binary
    verify_binary
    install_binary
    setup_shells
    show_completion
    prompt_install_skills
}

# Run main function
main "$@"
