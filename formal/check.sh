#!/usr/bin/env bash
# Compile and check all Lean files of the formal verification, in dependency order.
#
# Purpose : machine-check the mathematical statements of the paper (see README.md).
# Input   : environment variable MATHLIB_PROJECT = directory of a built Lake
#           project that depends on Mathlib (same Lean toolchain as `lean`).
# Output  : exit status 0 when every file compiles, no `sorry` or custom axiom is
#           present, and the axioms of the main theorems are the standard three.
# Run     : MATHLIB_PROJECT=/path/to/project formal/check.sh
set -euo pipefail
: "${MATHLIB_PROJECT:?set MATHLIB_PROJECT to a built Lake project that requires Mathlib}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
modules=(LossCurve ThresholdRule DelayedAci LowerBound GappedSubblocks PathCollision CorridorReachability CalibrationInvariance JointThreshold JointGuarantee JointGuaranteeData DataDependentCandidates ShiftBound AnnotationOmission Counterexamples SelectionStability LttOrdering LttValidity Summary)

# `sorry` and new axioms are failures, whatever the compiler says.
if grep -nE '^\s*(sorry|axiom)\b|\bsorry\b' "$here"/CmrFormal/*.lean | grep -v '^\S*:[0-9]*:\s*--' ; then
  echo "FAIL: sorry or axiom found" >&2; exit 1
fi

lean_path="$(cd "$MATHLIB_PROJECT" && lake env printenv LEAN_PATH):$out"
for m in "${modules[@]}"; do
  mkdir -p "$out/CmrFormal"
  echo "== $m"
  (cd "$MATHLIB_PROJECT" && LEAN_PATH="$lean_path" lake env lean -R "$here" \
      -o "$out/CmrFormal/$m.olean" "$here/CmrFormal/$m.lean") | tee "$out/$m.log"
  if grep -E '^\S.*error' "$out/$m.log"; then echo "FAIL: $m" >&2; exit 1; fi
done
# Axioms of the headline theorems must be the standard three.
if cat "$out"/*.log | grep -E "depends on axioms" | grep -vE "\[propext, Classical.choice, Quot.sound\]|\[propext, Quot.sound\]|\[propext\]|\[Classical.choice, Quot.sound\]|\[propext, Classical.choice\]"; then
  echo "FAIL: non-standard axiom" >&2; exit 1
fi
echo "PASS: all ${#modules[@]} files compile; no sorry; standard axioms only"
