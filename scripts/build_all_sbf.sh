#!/usr/bin/env bash
# Builds all DAUNTLESS production sBPFv3 (--arch v3) Solana programs AND both
# standalone mock CPI test fixtures into target/deploy/ so `cargo test --workspace`
# runs cleanly out of the box on any host with the Solana SBF toolchain installed.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/target/deploy"
mkdir -p "${OUT_DIR}"

export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.cargo/bin:${PATH}"

if ! command -v cargo-build-sbf >/dev/null 2>&1; then
  echo "ERROR: cargo-build-sbf not found in PATH. Install Solana/Agave CLI + SBF toolchain first." >&2
  exit 1
fi

echo "==> Building production sBPFv3 programs..."
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-manifest-prog/Cargo.toml" --sbf-out-dir "${OUT_DIR}" --arch v3
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-reflex-prog/Cargo.toml"   --sbf-out-dir "${OUT_DIR}" --arch v3
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-oracle-prog/Cargo.toml"   --sbf-out-dir "${OUT_DIR}" --arch v3
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-propamm-prog/Cargo.toml"  --sbf-out-dir "${OUT_DIR}" --arch v3
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-vminfer-prog/Cargo.toml"  --sbf-out-dir "${OUT_DIR}" --arch v3
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-compute-court-prog/sbf/Cargo.toml" --sbf-out-dir "${OUT_DIR}" --arch v3 --lto

echo "==> Building standalone mock CPI test fixtures..."
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-reflex-prog/tests/mock-defi-caller/Cargo.toml"     --sbf-out-dir "${OUT_DIR}" --arch v3
cargo build-sbf --manifest-path "${ROOT_DIR}/crates/unbound-oracle-prog/tests/mock-oracle-consumer/Cargo.toml" --sbf-out-dir "${OUT_DIR}" --arch v3

echo "==> Verifying ELF sBPFv3 headers (Flags: 0x3)..."
for f in \
  "${OUT_DIR}/unbound_manifest_prog.so" \
  "${OUT_DIR}/unbound_reflex_prog.so" \
  "${OUT_DIR}/unbound_oracle_prog.so" \
  "${OUT_DIR}/unbound_propamm_prog.so" \
  "${OUT_DIR}/unbound_vminfer_prog.so" \
  "${OUT_DIR}/unbound_compute_court_prog.so" \
  "${OUT_DIR}/mock_defi_caller.so" \
  "${OUT_DIR}/mock_oracle_consumer.so"; do
  printf "  %-42s " "$(basename "$f")"
  readelf -h "$f" | awk '/Flags:/ {print $2, $3, $4, $5}'
done
