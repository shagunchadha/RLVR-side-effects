#!/usr/bin/env bash
# M4-I again (Dec 4): the first run finished DPO, then its RL smoke failed twice (the smoke folder had lost DPO's directions)
# and the queue skipped M4. Same job; DPO is done and is not repeated.
exec bash "$(dirname "$0")/M4.sh" "$@"
