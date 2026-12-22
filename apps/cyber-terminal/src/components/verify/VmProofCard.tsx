"use client";

import { COMPUTE_COURT_STATUS, MAINNET_VM_PROOF } from "@/lib/reproduce";

/**
 * Proof 2 on `/verify`: Truthful display of the live Mainnet `sBPFv3` VM inference receipt
 * (`wfpDbkSXH...` / `E99jHcH1...`) and the `ComputeCourt` single-step bisection contract status.
 */
export function VmProofCard() {
  return (
    <section
      id="vm-proof"
      className="mt-14 scroll-mt-6 border-t border-[#1e2630] pt-8 text-xs font-mono-raw"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-bold tracking-widest text-[#00ff66]">
          PROOF 2 // MAINNET sBPFv3 VM PROOF &amp; BISECTION COURT
        </h2>
        <span className="border border-[#00ff66] bg-[#00ff66]/10 px-2 py-0.5 text-[10px] font-bold tracking-widest text-[#00ff66]">
          ON-CHAIN RECEIPT VERIFIED
        </span>
      </div>
      <p className="mt-2 text-[#7f8d9c]">
        Independent deterministic Q4_K_M execution proved directly inside Solana&apos;s{" "}
        <code className="text-[#e4ebf1]">sBPFv3</code> VM, plus the single-step fraud-proof
        bisection court used only when two bonded operators disagree.
      </p>

      <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="border border-[#1e2630] bg-[#0b0d10] p-4 space-y-2.5 min-w-0">
          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-[#e4ebf1]">
              LIVE MAINNET sBPFv3 VM EXECUTION RECEIPT
            </span>
            <span className="text-[10px] text-[#00ff66]">LIVE ON MAINNET</span>
          </div>
          <dl className="space-y-1.5 text-[11px] break-all">
            <div>
              <dt className="text-[#7f8d9c]">PROGRAM (sBPFv3)</dt>
              <dd className="text-[#e4ebf1]">
                <a
                  href={`https://solscan.io/account/${MAINNET_VM_PROOF.programId}`}
                  target="_blank"
                  rel="noreferrer"
                  className="text-cyan-300 hover:underline"
                >
                  {MAINNET_VM_PROOF.programId}
                </a>{" "}
                <span className="text-[#7f8d9c]">
                  ({MAINNET_VM_PROOF.elfBytes.toLocaleString()} B, {MAINNET_VM_PROOF.elfFlags})
                </span>
              </dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">INFERENCE RECEIPT PDA</dt>
              <dd className="text-[#e4ebf1]">
                <a
                  href={`https://solscan.io/account/${MAINNET_VM_PROOF.receiptPda}`}
                  target="_blank"
                  rel="noreferrer"
                  className="text-cyan-300 hover:underline"
                >
                  {MAINNET_VM_PROOF.receiptPda}
                </a>
              </dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">RESULT</dt>
              <dd className="text-[#00ff66]">
                &quot;{MAINNET_VM_PROOF.promptText}&quot; ({MAINNET_VM_PROOF.promptTokens.join(", ")})
                {" -> "}
                &quot;{MAINNET_VM_PROOF.outputText}&quot; ({MAINNET_VM_PROOF.outputToken}) •{" "}
                {MAINNET_VM_PROOF.tilesVerified.toLocaleString()} Q4_K tiles verified
              </dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">LOGITS SHA-256</dt>
              <dd className="text-[#e4ebf1]">{MAINNET_VM_PROOF.logitsSha256}</dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">SLOTS</dt>
              <dd className="text-[#7f8d9c]">{MAINNET_VM_PROOF.slotRange}</dd>
            </div>
          </dl>
        </div>

        <div className="border border-[#1e2630] bg-[#0b0d10] p-4 space-y-2.5 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-bold text-[#e4ebf1]">
              COMPUTECOURT SINGLE-STEP BISECTION CONTRACT
            </span>
            <span className="text-[10px] text-[#00ff66]">
              {COMPUTE_COURT_STATUS.mainnetStatusLabel}
            </span>
          </div>
          <dl className="space-y-1.5 text-[11px] break-all">
            <div>
              <dt className="text-[#7f8d9c]">MAINNET PROGRAM ID (sBPFv3)</dt>
              <dd className="text-[#e4ebf1]">
                <a
                  href={`https://solscan.io/account/${COMPUTE_COURT_STATUS.mainnetProgramId}`}
                  target="_blank"
                  rel="noreferrer"
                  className="text-cyan-300 hover:underline"
                >
                  {COMPUTE_COURT_STATUS.mainnetProgramId}
                </a>{" "}
                <span className="text-[#7f8d9c]">
                  ({COMPUTE_COURT_STATUS.elfBytes.toLocaleString()} B)
                </span>
              </dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">MAINNET V2 UPGRADE TX</dt>
              <dd className="text-[#e4ebf1]">
                <a
                  href={`https://solscan.io/tx/${COMPUTE_COURT_STATUS.mainnetUpgradeTx}`}
                  target="_blank"
                  rel="noreferrer"
                  className="text-cyan-300 hover:underline"
                >
                  {COMPUTE_COURT_STATUS.mainnetUpgradeTx}
                </a>
              </dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">GENESIS NODE #1 BOND PDA</dt>
              <dd className="text-[#e4ebf1]">{COMPUTE_COURT_STATUS.genesisBondPda}</dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">UPGRADE STATUS</dt>
              <dd className="text-[#00ff66]">
                {COMPUTE_COURT_STATUS.branchUpgradeStatusLabel}
              </dd>
            </div>
            <div>
              <dt className="text-[#7f8d9c]">SUPPORTED BISECTION SCALES (LIVE ON MAINNET)</dt>
              <dd className="text-[#7f8d9c]">
                <ul className="mt-1 list-disc pl-4 space-y-0.5">
                  {COMPUTE_COURT_STATUS.supportedScales.map((s) => (
                    <li key={s}>{s}</li>
                  ))}
                </ul>
              </dd>
            </div>
          </dl>
        </div>
      </div>

      <p className="mt-3 border border-[#1e2630] bg-[#070a0f] px-3 py-2 text-[11px] text-[#7f8d9c]">
        <span className="font-bold text-[#e4ebf1]">GOVERNANCE DISCLOSURE: </span>
        {MAINNET_VM_PROOF.governanceNote}
      </p>
    </section>
  );
}
