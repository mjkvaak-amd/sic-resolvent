#!/usr/bin/env bash
# One dimension in two passes:
#   1. a pass at 40 digits that stops once it knows how many digits the rounding needs
#      (the group and the keys of the label orbits are cached for the second pass);
#   2. the run at that many digits plus 12.
# Writes out/sic_D.json; check it with: python verify.py --dir out D
#
#   ./run.sh D [WORKERS] [GPUS]        e.g.  ./run.sh 197 64        (CPU only)
#                                            ./run.sh 419 128 0,1,2,3
set -uo pipefail
cd "$(dirname "$0")"
D="$1"; W="${2:-1}"; G="${3:-}"
PY="${PYTHON:-python3}"
gpu=(); [ -n "$G" ] && gpu=(--gpus "$G")
mkdir -p cache
log="cache/first_$D.log"
"$PY" -u resolvent.py "$D" 40 2000 --workers "$W" --cache cache "${gpu[@]}" --estimate | tee "$log"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
need="$(grep -a 'largest rounding will need about' "$log" | tail -n 1 | sed 's/.*about \([0-9]*\) digits.*/\1/')"
[ -n "$need" ] || { echo "no estimate"; exit 1; }
rm -f "cache/values_${D}_40.pkl"
echo "=== run at $((need + 12)) digits"
exec "$PY" -u resolvent.py "$D" "$((need + 12))" 2000 --workers "$W" --cache cache "${gpu[@]}"
