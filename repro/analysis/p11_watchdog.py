#!/usr/bin/env python
"""P11 progress watchdog: logs status every 30 min until the timing run ends.

Writes paper2/results/p11/watchdog.log with a timestamped line each check, so a
12-hour unattended window has a durable record. When the timing process exits,
it prints the final timing.json content and exits, which the caller can chain.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PID = int(sys.argv[1])
LOG = os.path.join(ROOT, 'paper2', 'results', 'p11', 'watchdog.log')
INTERVAL = 1800  # 30 min


def main():
    start = time.time()
    while True:
        alive = os.path.exists('/proc/%d' % PID) or _win_alive(PID)
        el = (time.time() - start) / 60.0
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write('%s  elapsed=%.1fmin  pid_alive=%s\n'
                    % (time.strftime('%Y-%m-%d %H:%M:%S'), el, alive))
        if not alive:
            with open(LOG, 'a', encoding='utf-8') as f:
                f.write('%s  === timing process exited ===\n'
                        % time.strftime('%Y-%m-%d %H:%M:%S'))
            return
        time.sleep(INTERVAL)


def _win_alive(pid):
    """Windows has no /proc; use tasklist."""
    import subprocess
    try:
        out = subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid],
                             capture_output=True, text=True).stdout
        return 'python' in out.lower() or str(pid) in out
    except Exception:
        return True


if __name__ == '__main__':
    main()
