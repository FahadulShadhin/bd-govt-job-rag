#!/usr/bin/env bash
# Manage the macOS LaunchAgents that keep circulars flowing in the background:
# OCR/indexing of new PDFs and (in combined mode or split mode) crawling new
# circulars from the job site. No terminal needed.
#
#   scripts/install-watch-agent.sh              # one agent: watch --crawl teletalk
#   scripts/install-watch-agent.sh --split      # two agents: crawler + watcher
#   scripts/install-watch-agent.sh --split --crawl-interval 900
#   scripts/install-watch-agent.sh --start      # start (if installed)
#   scripts/install-watch-agent.sh --stop       # stop now (starts at login again)
#   scripts/install-watch-agent.sh --restart    # stop + start
#   scripts/install-watch-agent.sh --status     # running or not
#   scripts/install-watch-agent.sh --logs [watch|crawl] [LINES]
#   scripts/install-watch-agent.sh --uninstall  # stop + remove (off after reboot too)
#
# Split mode runs two independent jobs so downloading and OCR/indexing happen
# in parallel:
#   com.jobrag.crawl  -> jobrag crawl --loop --interval N  (N defaults to 900s)
#   com.jobrag.watch  -> jobrag watch documents            (no crawling)
#
# Logs: ~/Library/Logs/jobrag/watch.log and (split mode) crawl.log

set -euo pipefail

WATCH_LABEL="com.jobrag.watch"
CRAWL_LABEL="com.jobrag.crawl"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBRAG="$ROOT/.venv/bin/jobrag"
AGENTS_DIR="$HOME/Library/LaunchAgents"
WATCH_PLIST="$AGENTS_DIR/$WATCH_LABEL.plist"
CRAWL_PLIST="$AGENTS_DIR/$CRAWL_LABEL.plist"
LOG_DIR="$HOME/Library/Logs/jobrag"
WATCH_LOG="$LOG_DIR/watch.log"
CRAWL_LOG="$LOG_DIR/crawl.log"
DOMAIN="gui/$(id -u)"

SPLIT=0
CRAWL_INTERVAL=900
ACTION=""
LOG_TARGET=""
LOG_LINES=""

usage() {
    sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

is_loaded() {
    launchctl print "$DOMAIN/$1" >/dev/null 2>&1
}

wait_unloaded() {
    # `launchctl bootout` returns before launchd has forgotten the job;
    # wait so an immediate `bootstrap` does not fail as "already loaded".
    local label="$1"
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
        is_loaded "$label" || return 0
        sleep 0.25
    done
    return 0
}

stop_label() {
    local label="$1"
    local plist="$2"
    if ! is_loaded "$label"; then
        echo "$label is not running"
        return 0
    fi
    launchctl bootout "$DOMAIN/$label" 2>/dev/null \
        || launchctl unload "$plist" 2>/dev/null \
        || true
    wait_unloaded "$label"
    echo "stopped $label"
}

start_label() {
    local label="$1"
    local plist="$2"
    if [[ ! -f "$plist" ]]; then
        echo "$label is not installed — run $0 once to install it" >&2
        return 1
    fi
    if is_loaded "$label"; then
        echo "$label is already running"
        return 0
    fi
    if ! launchctl bootstrap "$DOMAIN" "$plist" 2>/dev/null; then
        launchctl load "$plist"
    fi
    echo "started $label"
}

crawl_installed() {
    [[ -f "$CRAWL_PLIST" ]]
}

do_stop() {
    stop_label "$WATCH_LABEL" "$WATCH_PLIST"
    if crawl_installed || is_loaded "$CRAWL_LABEL"; then
        stop_label "$CRAWL_LABEL" "$CRAWL_PLIST"
    fi
}

do_start() {
    local failed=0
    start_label "$WATCH_LABEL" "$WATCH_PLIST" || failed=1
    if crawl_installed; then
        start_label "$CRAWL_LABEL" "$CRAWL_PLIST" || failed=1
    fi
    return "$failed"
}

show_status_label() {
    local label="$1"
    if is_loaded "$label"; then
        echo "$label: running"
        launchctl print "$DOMAIN/$label" \
            | grep -E '^[[:space:]]+(pid|state) =' \
            | head -n 2 \
            | sed 's/^[[:space:]]*/  /'
    else
        echo "$label: stopped"
    fi
}

do_status() {
    local plist
    show_status_label "$WATCH_LABEL"
    if crawl_installed || is_loaded "$CRAWL_LABEL"; then
        show_status_label "$CRAWL_LABEL"
    fi
    plist="$WATCH_PLIST"
    if [[ -f "$plist" ]]; then
        echo "  (installed at $plist — starts again at login)"
    fi
}

do_logs() {
    local lines="${LOG_LINES:-100}"
    mkdir -p "$LOG_DIR"
    touch "$WATCH_LOG" "$CRAWL_LOG"
    case "$LOG_TARGET" in
        watch)
            exec tail -n "$lines" -f "$WATCH_LOG"
            ;;
        crawl)
            exec tail -n "$lines" -f "$CRAWL_LOG"
            ;;
        *)
            if crawl_installed; then
                exec tail -n "$lines" -f "$WATCH_LOG" "$CRAWL_LOG"
            fi
            exec tail -n "$lines" -f "$WATCH_LOG"
            ;;
    esac
}

do_uninstall() {
    stop_label "$WATCH_LABEL" "$WATCH_PLIST" >/dev/null 2>&1 || true
    stop_label "$CRAWL_LABEL" "$CRAWL_PLIST" >/dev/null 2>&1 || true
    if [[ -f "$WATCH_PLIST" || -f "$CRAWL_PLIST" ]]; then
        rm -f "$WATCH_PLIST" "$CRAWL_PLIST"
        echo "removed $WATCH_LABEL"
        if crawl_installed_plist_was_present; then
            echo "removed $CRAWL_LABEL"
        fi
    else
        echo "no jobrag agents installed"
    fi
}

# Track whether the crawl plist existed before uninstall removes it.
CRAWL_WAS_INSTALLED=0
crawl_installed_plist_was_present() {
    [[ "$CRAWL_WAS_INSTALLED" -eq 1 ]]
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            usage
            exit 0
            ;;
        --split)
            SPLIT=1
            shift
            ;;
        --crawl-interval)
            if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "--crawl-interval needs a positive integer (seconds)" >&2
                exit 2
            fi
            CRAWL_INTERVAL="$2"
            shift 2
            ;;
        --stop|--start|--restart|--status|--uninstall)
            if [[ -n "$ACTION" ]]; then
                echo "only one action at a time" >&2
                exit 2
            fi
            ACTION="${1#--}"
            shift
            ;;
        --logs)
            if [[ -n "$ACTION" && "$ACTION" != "logs" ]]; then
                echo "only one action at a time" >&2
                exit 2
            fi
            ACTION="logs"
            shift
            if [[ $# -gt 0 ]]; then
                case "$1" in
                    watch|crawl)
                        LOG_TARGET="$1"
                        shift
                        ;;
                esac
            fi
            if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
                LOG_LINES="$1"
                shift
            fi
            ;;
        *)
            echo "unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$ACTION" in
    stop)
        do_stop
        exit 0
        ;;
    start)
        do_start
        exit 0
        ;;
    restart)
        do_stop
        do_start
        exit 0
        ;;
    status)
        do_status
        exit 0
        ;;
    logs)
        do_logs
        ;;
    uninstall)
        [[ -f "$CRAWL_PLIST" ]] && CRAWL_WAS_INSTALLED=1
        do_uninstall
        exit 0
        ;;
    "")
        ;;
esac

if [[ ! -x "$JOBRAG" ]]; then
    echo "missing $JOBRAG" >&2
    echo "install the package first: uv pip install -e ." >&2
    exit 1
fi

mkdir -p "$AGENTS_DIR" "$LOG_DIR"

write_watch_plist() {
    local crawl_args=""
    if [[ "$SPLIT" -eq 0 ]]; then
        crawl_args='        <string>--crawl</string>
        <string>teletalk</string>'
    fi
    cat > "$WATCH_PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$WATCH_LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$JOBRAG</string>
        <string>watch</string>
        <string>documents</string>
$crawl_args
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
    <string>$WATCH_LOG</string>
    <key>StandardErrorPath</key>
    <string>$WATCH_LOG</string>
</dict>
</plist>
PLIST
}

write_crawl_plist() {
    cat > "$CRAWL_PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$CRAWL_LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$JOBRAG</string>
        <string>crawl</string>
        <string>--loop</string>
        <string>--interval</string>
        <string>$CRAWL_INTERVAL</string>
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
    <key>StandardOutPath</key>
    <string>$CRAWL_LOG</string>
    <key>StandardErrorPath</key>
    <string>$CRAWL_LOG</string>
</dict>
</plist>
PLIST
}

write_watch_plist
plutil -lint "$WATCH_PLIST" >/dev/null

if [[ "$SPLIT" -eq 1 ]]; then
    write_crawl_plist
    plutil -lint "$CRAWL_PLIST" >/dev/null
else
    # Switching back to combined mode: remove any leftover split crawler so
    # only one crawler runs.
    if is_loaded "$CRAWL_LABEL"; then
        launchctl bootout "$DOMAIN/$CRAWL_LABEL" 2>/dev/null || true
        wait_unloaded "$CRAWL_LABEL"
    fi
    rm -f "$CRAWL_PLIST"
fi

# Reload both jobs so a mode switch (combined <-> split) takes effect.
for label in "$WATCH_LABEL" "$CRAWL_LABEL"; do
    if is_loaded "$label"; then
        launchctl bootout "$DOMAIN/$label" 2>/dev/null || true
        wait_unloaded "$label"
    fi
done

if ! launchctl bootstrap "$DOMAIN" "$WATCH_PLIST" 2>/dev/null; then
    launchctl unload "$WATCH_PLIST"
    launchctl load "$WATCH_PLIST"
fi
echo "installed $WATCH_LABEL"

if [[ "$SPLIT" -eq 1 ]]; then
    if ! launchctl bootstrap "$DOMAIN" "$CRAWL_PLIST" 2>/dev/null; then
        launchctl unload "$CRAWL_PLIST"
        launchctl load "$CRAWL_PLIST"
    fi
    echo "installed $CRAWL_LABEL"
    echo "  watching : $ROOT/documents  (continuous OCR + indexing)"
    echo "  crawling : teletalk every ${CRAWL_INTERVAL}s"
    echo "  output   : $ROOT/output"
    echo "  logs     : $WATCH_LOG  (watch)"
    echo "             $CRAWL_LOG  (crawl)"
    echo "  follow   : $0 --logs watch | --logs crawl"
    echo "  stop     : $0 --stop        (remove: $0 --uninstall)"
else
    echo "  watching : $ROOT/documents"
    echo "  output   : $ROOT/output"
    echo "  logs     : $WATCH_LOG  (follow: $0 --logs)"
    echo "  stop     : $0 --stop        (remove: $0 --uninstall)"
fi
