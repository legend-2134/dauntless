// Exact TypeScript port of the DAUNTLESS-PROPAMM quoter (crates/unbound-common/src/propamm.rs).
// Pure functions, no I/O: callers pass pool bytes, brain bytes and the slot.

export * from "./constants";
export * from "./layout";
export * from "./kernel";
export * from "./math";
export * from "./quote";
export { syntheticWeights } from "./synthetic";
