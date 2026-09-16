#!/bin/sh
set -eu

if [ "$(id -u)" -ne 0 ]; then
    echo "Run this installer as root: sudo ./install-desktop-app.sh" >&2
    exit 2
fi

SOURCE_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
TARGET_DIR=/usr/libexec/rtx-power-limiting
WORKLOAD=$SOURCE_DIR/workloads/gemm_workload

if [ ! -x "$WORKLOAD" ]; then
    echo "Native benchmark is not built. Run 'make' before installing." >&2
    exit 2
fi

install -d -o root -g root -m 0755 "$TARGET_DIR"
install -o root -g root -m 0644 "$SOURCE_DIR/desktop/power_limit_common.py" "$TARGET_DIR/power_limit_common.py"
install -o root -g root -m 0644 "$SOURCE_DIR/desktop/telemetry_history.py" "$TARGET_DIR/telemetry_history.py"
install -o root -g root -m 0644 "$SOURCE_DIR/gpu_power_test.py" "$TARGET_DIR/gpu_power_test.py"
install -o root -g root -m 0755 "$WORKLOAD" "$TARGET_DIR/gemm_workload"
install -o root -g root -m 0755 "$SOURCE_DIR/desktop/power_limit_helper.py" "$TARGET_DIR/power_limit_helper.py"
install -o root -g root -m 0644 "$SOURCE_DIR/desktop/org.dylan.rtx-power-limiter.policy" \
    /usr/share/polkit-1/actions/org.dylan.rtx-power-limiter.policy
install -o root -g root -m 0644 "$SOURCE_DIR/desktop/rtx-power-limiter.desktop" \
    /usr/share/applications/rtx-power-limiter.desktop
install -o root -g root -m 0755 "$SOURCE_DIR/desktop/power_limit_ui.py" "$TARGET_DIR/power_limit_ui.py"

echo "Installed RTX Power Limiter. Launch it from the desktop application menu."
