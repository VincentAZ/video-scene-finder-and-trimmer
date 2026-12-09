#!/usr/bin/env bash
# Adds Scene Finder & Trimmer to the desktop's application menu.
#
#   ./install-launcher.sh             app menu only
#   ./install-launcher.sh --desktop   also put an icon on the desktop
#   ./install-launcher.sh --dock      also pin it to the dock / dash
#   ./install-launcher.sh --remove    undo all of the above
set -euo pipefail

here="$(dirname "$(readlink -f "$0")")"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
entry="$data/applications/scenetrim.desktop"
icons="$data/icons/hicolor"
icon="$icons/scalable/apps/scenetrim.svg"
desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
shortcut="$desktop_dir/scenetrim.desktop"

want_desktop=0 want_dock=0 remove=0
for arg in "$@"; do
    case "$arg" in
        --desktop) want_desktop=1 ;;
        --dock) want_dock=1 ;;
        --remove) remove=1 ;;
        -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done

# Pins or unpins the launcher in GNOME's favourites (the Ubuntu dock / GNOME dash).
dock() {
    command -v gsettings >/dev/null || { echo "gsettings not found; skipping the dock." >&2; return 0; }
    gsettings list-keys org.gnome.shell 2>/dev/null | grep -qx favorite-apps \
        || { echo "Not a GNOME desktop; skipping the dock." >&2; return 0; }
    local current updated
    current="$(gsettings get org.gnome.shell favorite-apps)"
    updated="$(python3 - "$1" "$current" <<'PY'
import ast, sys
action, raw = sys.argv[1], sys.argv[2].removeprefix("@as ")
apps = [app for app in ast.literal_eval(raw) if app != "scenetrim.desktop"]
if action == "add":
    apps.append("scenetrim.desktop")
print(repr(apps))
PY
)"
    [ "$updated" = "$current" ] || gsettings set org.gnome.shell favorite-apps "$updated"
}

refresh() {
    update-desktop-database "$data/applications" 2>/dev/null || true
    if [ -f "$icons/icon-theme.cache" ]; then
        gtk-update-icon-cache -q -f -t "$icons" 2>/dev/null || true
    fi
}

if [ "$remove" = 1 ]; then
    dock remove
    rm -f "$entry" "$icon" "$shortcut"
    refresh
    echo "Removed the app menu entry, icon, desktop icon and dock pin."
    exit 0
fi

mkdir -p "$(dirname "$entry")" "$(dirname "$icon")"
install -m 644 "$here/scenetrim/assets/icon.svg" "$icon"
cat > "$entry" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Scene Finder & Trimmer
GenericName=Training Clip Cutter
Comment=Find scenes in local videos and trim them into MiniMax-H3 training clips
Exec="$here/run.sh"
TryExec=$here/run.sh
Icon=scenetrim
Terminal=false
Categories=AudioVideo;Video;AudioVideoEditing;
Keywords=video;scene;trim;clip;dataset;training;unsloth;minimax;lora;
StartupNotify=true
StartupWMClass=scenetrim
DESKTOP
chmod +x "$here/run.sh"
refresh
echo "App menu: $entry"

if [ "$want_desktop" = 1 ]; then
    mkdir -p "$desktop_dir"
    install -m 755 "$entry" "$shortcut"
    # GNOME's desktop icons only launch files marked as trusted ("Allow Launching").
    gio set "$shortcut" metadata::trusted true 2>/dev/null || true
    echo "Desktop:  $shortcut"
fi

if [ "$want_dock" = 1 ]; then
    dock add
    echo "Dock:     pinned"
fi
