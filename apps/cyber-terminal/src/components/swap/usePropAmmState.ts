"use client";

// Reads the PoolStatePDA, the active BrainSlot and the current slot over JSON-RPC, or serves
// the fixture preview state when no pool is configured. All pricing happens in the browser.

import { useCallback, useEffect, useRef, useState } from "react";
import { PublicKey } from "@solana/web3.js";
import {
  BRAIN_HEADER_SIZE,
  BRAIN_PDA_SIZE,
  activeBrain,
  decodeBrainHeader,
  decodePool,
  prepareBrain,
  syntheticWeights,
  type BrainHeader,
  type PoolState,
  type PreparedBrain,
} from "@/lib/propamm";
import {
  PREVIEW_BRAIN_SEED,
  PREVIEW_SLOT_SOL,
  PREVIEW_SLOT_USDC,
  previewPoolBytes,
} from "@/lib/propamm/preview";
import { base64ToBytes } from "./format";
import { IS_PREVIEW, PROGRAM_ID, RPC_URL, poolAddressFor, type QuoteAsset } from "./config";

export interface LoadedBrain {
  address: string;
  header: BrainHeader | null;
  brain: PreparedBrain;
}

export interface PropAmmState {
  preview: boolean;
  loading: boolean;
  error: string | null;
  poolAddress: string;
  programId: string;
  pool: PoolState | null;
  brain: LoadedBrain | null;
  slot: bigint | null;
  updatedAt: number | null;
  refresh: () => void;
}

const POLL_MS = 8_000;

interface RpcAccount {
  data: [string, string];
  owner: string;
}

async function rpc<T>(method: string, params: unknown[]): Promise<T> {
  const res = await fetch(RPC_URL, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
    signal: AbortSignal.timeout(15_000),
  });
  const body = (await res.json()) as { result?: T; error?: { message?: string } };
  if (body.error) throw new Error(body.error.message || `${method} failed`);
  return body.result as T;
}

async function getAccounts(addresses: string[]): Promise<(RpcAccount | null)[]> {
  const r = await rpc<{ value: (RpcAccount | null)[] }>("getMultipleAccounts", [
    addresses,
    { encoding: "base64", commitment: "confirmed" },
  ]);
  return r.value;
}

let previewBrainCache: PreparedBrain | null = null;
function previewBrain(): PreparedBrain {
  if (!previewBrainCache) previewBrainCache = prepareBrain(syntheticWeights(PREVIEW_BRAIN_SEED));
  return previewBrainCache;
}

export function usePropAmmState(asset: QuoteAsset): PropAmmState {
  const poolAddress = poolAddressFor(asset);
  const preview = IS_PREVIEW;
  const [pool, setPool] = useState<PoolState | null>(null);
  const [brain, setBrain] = useState<LoadedBrain | null>(null);
  const [slot, setSlot] = useState<bigint | null>(null);
  const [programId, setProgramId] = useState(PROGRAM_ID);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [updatedAt, setUpdatedAt] = useState<number | null>(null);
  const brainRef = useRef<{ key: string; value: LoadedBrain } | null>(null);
  const [tick, setTick] = useState(0);

  const refresh = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    let cancelled = false;
    setError(null);

    if (preview) {
      setPool(decodePool(previewPoolBytes(asset)));
      setBrain({ address: "preview (synthetic_weights(11))", header: null, brain: previewBrain() });
      setSlot(asset === "SOL" ? PREVIEW_SLOT_SOL : PREVIEW_SLOT_USDC);
      setProgramId("");
      setLoading(false);
      setUpdatedAt(Date.now());
      return;
    }
    if (!poolAddress) {
      setPool(null);
      setBrain(null);
      setLoading(false);
      setError(`No ${asset} pool is configured for this deployment.`);
      return;
    }

    async function load() {
      try {
        const [accounts, currentSlot] = await Promise.all([
          getAccounts([poolAddress]),
          rpc<number>("getSlot", [{ commitment: "confirmed" }]),
        ]);
        const acc = accounts[0];
        if (!acc) throw new Error("Pool account not found on this RPC.");
        if (PROGRAM_ID && acc.owner !== PROGRAM_ID) {
          throw new Error(`Pool is owned by ${acc.owner}, expected ${PROGRAM_ID}.`);
        }
        const owner = acc.owner;
        const p = decodePool(base64ToBytes(acc.data[0]));
        const brainAddress = new PublicKey(activeBrain(p)).toBase58();
        const key = `${brainAddress}:${p.activeGeneration}`;
        let loaded = brainRef.current?.key === key ? brainRef.current.value : null;
        if (!loaded) {
          const [b] = await getAccounts([brainAddress]);
          if (!b) throw new Error("Active brain account not found.");
          if (b.owner !== owner) throw new Error("Active brain is not owned by the pool program.");
          const bytes = base64ToBytes(b.data[0]);
          if (bytes.length !== BRAIN_PDA_SIZE) {
            throw new Error(`Brain account is ${bytes.length} bytes, expected ${BRAIN_PDA_SIZE}.`);
          }
          const header = decodeBrainHeader(bytes);
          if (header.sealed !== 1) throw new Error("Active brain is not sealed.");
          if (header.generation !== p.activeGeneration) {
            throw new Error(
              `Brain generation ${header.generation} does not match pool generation ${p.activeGeneration}.`
            );
          }
          loaded = { address: brainAddress, header, brain: prepareBrain(bytes.slice(BRAIN_HEADER_SIZE)) };
          brainRef.current = { key, value: loaded };
        }
        if (cancelled) return;
        setPool(p);
        setBrain(loaded);
        setSlot(BigInt(currentSlot));
        setProgramId(owner);
        setUpdatedAt(Date.now());
        setError(null);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    setPool(null);
    setBrain(null);
    setLoading(true);
    void load();
    const id = window.setInterval(() => void load(), POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [asset, poolAddress, preview, tick]);

  return { preview, loading, error, poolAddress, programId, pool, brain, slot, updatedAt, refresh };
}
