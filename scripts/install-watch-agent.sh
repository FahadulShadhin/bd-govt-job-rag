#!/usr/bin/env bash
# Manage the macOS LaunchAgent that runs `jobrag watch documents --crawl teletalk`
# in the background: it crawls new circular PDFs, OCRs new/changed files, and
# refreshes the ChromaDB index.  No terminal needed.
#
#   scripts/install-watch-agent.sh              # install + start now
#   scripts/install-watch-agent.sh --start      # start (if installed)
#   scripts/install-watch-agent.sh --stop       # stop now (starts at login again)
#   scripts/install-watch-agent.sh --restart    # stop + start
#   scripts/install-watch-agent.sh --status     # running or not
#   scripts/install-watch-agent.sh --logs       # follow the log
#   scripts/install-watch-agent.sh --uninstall  # stop + remove (off after reboot too)
#
# Logs: ~/Library/Logs/jobrag/watch.log

set -euo pipefail

LABEL="com.jobrag.watch"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBRAG="$ROOT/.venv/bin/jobrag"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG_DIR="$HOME/Library/Logs/jobrag"
LOG="$LOG_DIR/watch.log"
DOMAIN="gui/$(id -u)"

usage() {
    sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

is_loaded() {
    launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1
}

wait_unloaded() {
    # `launchctl bootout` returns before launchd has forgotten the job;
    # wait so an immediate `bootstrap` does not fail as "already loaded".
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
        is_loaded || return 0
        sleep 0.25
    done
    return 0
}

do_stop() {
    if ! is_loaded; then
        echo "$LABEL is not running"
        return 0
    fi
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null \
        || launchctl unload "$PLIST" 2>/dev/null \
        || true
    wait_unloaded
    echo "stopped $LABEL"
}

do_start() {
    if [[ ! -f "$PLIST" ]]; then
        echo "not installed — run $0 once to install it" >&2
        return 1
    fi
    if is_loaded; then
        echo "$LABEL is already running"
        return 0
    fi
    if ! launchctl bootstrap "$DOMAIN" "$PLIST" 2>/dev/null; then
        launchctl load "$PLIST"
    fi
    echo "started $LABEL"
}

case "${1:-}" in
    --help|-h)
        usage
        exit 0
        ;;
    --stop)
        do_stop
        exit 0
        ;;
    --start)
        do_start
        exit 0
        ;;
    --restart)
        do_stop
        do_start
        exit 0
        ;;
    --status)
        if is_loaded; then
            echo "$LABEL: running"
            launchctl print "$DOMAIN/$LABEL" \
                | grep -E '^[[:space:]]+(pid|state) =' \
                | head -n 2 \
                | sed 's/^[[:space:]]*/  /'
        else
            echo "$LABEL: stopped"
            if [[ -f "$PLIST" ]]; then
                echo "  (installed at $PLIST — starts again at login)"
            fi
        fi
        exit 0
        ;;
    --logs)
        mkdir -p "$LOG_DIR"
        touch "$LOG"
        exec tail -n "${2:-100}" -f "$LOG"
        ;;
    --uninstall)
        launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null \
            || launchctl unload "$PLIST" 2>/dev/null \
            || true
        wait_unloaded
        rm -f "$PLIST"
        echo "removed $LABEL"
        exit 0
        ;;
    "")
        ;;
    *)
        echo "unknown option: $1" >&2
        usage >&2
        exit 2
        ;;
esac

if [[ ! -x "$JOBRAG" ]]; then
    echo "missing $JOBRAG" >&2
    echo "install the package first: uv pip install -e ." >&2
    exit 1
fi

mkdir -p "$(dirname "$PLIST")" "$LOG_DIR"

cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$JOBRAG</string>
        <string>watch</string>
        <string>documents</string>
        <string>--crawl</string>
        <string>teletalk</string>
    </array>
    <key>WorkingDirectory</key>
    <string>$ROOT</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>$ROOT/.venv/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>JOBRAG_NO_PROGRESS</key>
        <string>1</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ProcessType</key>
    <string>Background</string>
    <key>ThrottleInterval</key>
    <integer>30</integer>
    <key>StandardOutPath</key>
    <string>$LOG</string>
    <key>StandardErrorPath</key>
    <string>$LOG</string>
</dict>
</plist>
PLIST

plutil -lint "$PLIST" >/dev/null

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
wait_unloaded
if ! launchctl bootstrap "$DOMAIN" "$PLIST" 2>/dev/null; then
    launchctl unload "$PLIST"
    launchctl load "$PLIST"
fi

echo "installed $LABEL"
echo "  watching : $ROOT/documents"
echo "  output   : $ROOT/output"
echo "  logs     : $LOG  (follow: $0 --logs)"
echo "  stop     : $0 --stop        (remove: $0 --uninstall)"
