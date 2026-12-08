#!/bin/bash
# AcademicPDFCleaner installer for macOS (Apple Silicon and Intel). Safe to run again to update or repair.
#
#   ./install_mac.sh                     asks whether to add the app to Applications
#   ./install_mac.sh --applications      add it without asking
#   ./install_mac.sh --no-applications   keep it in this folder only
set -euo pipefail

cd "$(dirname "$0")"
PROJECT_DIR="$(pwd -P)"
ADD_TO_APPS=""
for arg in "$@"; do
  case "$arg" in
    --applications) ADD_TO_APPS="yes" ;;
    --no-applications) ADD_TO_APPS="no" ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$1"; }
fail() { printf '\nHATA / ERROR: %s\n' "$1" >&2; exit 1; }
trap 'printf "\nKurulum tamamlanamadı / Installation did not finish. Yukarıdaki mesaja bakın / see the message above.\n" >&2' ERR

[ "$(uname -s)" = "Darwin" ] || fail "This installer is for macOS only."

# 1. Command Line Tools (compiler used to build the app launcher)
if ! xcode-select -p >/dev/null 2>&1; then
  xcode-select --install >/dev/null 2>&1 || true
  fail "Apple'ın Komut Satırı Araçları gerekli. Açılan pencerede 'Yükle'ye basın, bitince bu kurulumu tekrar çalıştırın.
Apple Command Line Tools are required. Click 'Install' in the window that opened, then run this installer again."
fi

# 2. Homebrew
find_brew() {
  command -v brew 2>/dev/null && return 0
  for candidate in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    [ -x "$candidate" ] && { echo "$candidate"; return 0; }
  done
  return 1
}

step "Homebrew kontrol ediliyor / Checking Homebrew"
if ! BREW="$(find_brew)"; then
  HOMEBREW_CMD='/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
  printf 'Homebrew bulunamadı / Homebrew is not installed. Official install command (https://brew.sh):\n  %s\n' "$HOMEBREW_CMD"
  [ -t 0 ] || fail "Install Homebrew with the command above, then run this installer again."
  read -r -p "Şimdi kurulsun mu? / Install it now? [y/N] " reply
  case "$reply" in
    [yYeE]*) /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" ;;
    *) fail "Install Homebrew with the command above, then run this installer again." ;;
  esac
  BREW="$(find_brew)" || fail "Homebrew was not found after installation."
  # Make 'brew' available in new Terminal windows too
  if ! grep -qs 'brew shellenv' "$HOME/.zprofile"; then
    printf '\neval "$(%s shellenv)"\n' "$BREW" >> "$HOME/.zprofile"
  fi
fi
eval "$("$BREW" shellenv)"
BREW_PREFIX="$("$BREW" --prefix)"

# 3. System tools
step "Gerekli araçlar kuruluyor / Installing required tools"
missing=()
for formula in python@3.12 ocrmypdf tesseract tesseract-lang jbig2enc qpdf; do
  "$BREW" list --formula "$formula" >/dev/null 2>&1 || missing+=("$formula")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "Installing: ${missing[*]} (this can take several minutes)"
  "$BREW" install "${missing[@]}"
else
  echo "All tools are already installed."
fi

# 4. Python environment (rebuilt if it is broken, e.g. after the folder was moved)
step "Python ortamı hazırlanıyor / Preparing the Python environment"
if [ -e .venv ] && ! { .venv/bin/python -c 'import sys' >/dev/null 2>&1 && grep -qF "$PROJECT_DIR/.venv" .venv/pyvenv.cfg; }; then
  echo "Removing the old, unusable .venv"
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  PYTHON="$BREW_PREFIX/opt/python@3.12/bin/python3.12"
  [ -x "$PYTHON" ] || fail "Python 3.12 was not found at $PYTHON"
  "$PYTHON" -m venv "$PROJECT_DIR/.venv"
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt

# 5. Build the app (the builder records this folder in the app, clears quarantine and signs it)
step "Uygulama oluşturuluyor / Building AcademicPDFCleaner.app"
if [ -z "$ADD_TO_APPS" ]; then
  ADD_TO_APPS="yes"
  if [ -t 0 ]; then
    read -r -p "Applications klasörüne de eklensin mi? / Also add it to Applications? [Y/n] " reply
    case "$reply" in [nNhH]*) ADD_TO_APPS="no" ;; esac
  fi
fi
if [ "$ADD_TO_APPS" = "yes" ]; then
  .venv/bin/python scripts/build_macos_app.py --install
  WHERE="Spotlight (⌘ + Boşluk / Space) → AcademicPDFCleaner, veya / or Applications klasörü"
else
  .venv/bin/python scripts/build_macos_app.py
  WHERE="$PROJECT_DIR/AcademicPDFCleaner.app (çift tıklayın / double-click)"
fi

printf '\n✅ Kurulum tamam / Installed successfully.\n'
printf '   Açmak için / To open: %s\n' "$WHERE"
printf '   Temizlenen PDF’ler / Cleaned PDFs: %s/output\n' "$PROJECT_DIR"
printf '   Bu klasörü silmeyin veya taşımayın / Do not delete or move this folder: %s\n' "$PROJECT_DIR"
printf '   (Taşırsanız kurulumu tekrar çalıştırın / If you move it, run the installer again.)\n'
