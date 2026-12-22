/-!
# Dauntless Unlinkable Blind-Credit Pool — Nullifier & Conservation Invariants

Formally verifies the accounting and anti-double-spend invariants of the Chaumian
blind-signed prepaid credit pool (`crates/unbound-compute-node/src/blind_credits.rs`):
1. `no_double_spend_nullifiers`: Once a credit nullifier is redeemed, it remains permanently
   recorded in `spentNullifiers` across all subsequent `mint`, `redeem`, and `settle` transitions,
   and every subsequent redemption attempt with the same nullifier is rejected (`none`).
2. `operator_settlement_conservation`: Across arbitrary sequences of `mint`, `redeem`, and
   `settle` transitions from the initial pool state, total credit supply is strictly conserved:
   `unredeemedSupply + operatorPending + operatorSettled = totalDeposited`.
-/

namespace DauntlessProofs

/-- Abstract state of the blind-signed prepaid credit pool and operator settlement balances. -/
structure BlindCreditPoolState (Nullifier : Type) where
  totalDeposited : Nat
  unredeemedSupply : Nat
  operatorPending : Nat
  operatorSettled : Nat
  spentNullifiers : List Nullifier
  deriving Repr

/-- Initial empty credit pool state. -/
def BlindCreditPoolState.empty (Nullifier : Type) : BlindCreditPoolState Nullifier :=
  { totalDeposited := 0
    unredeemedSupply := 0
    operatorPending := 0
    operatorSettled := 0
    spentNullifiers := [] }

/-- Exact fund conservation invariant: unredeemed + pending + settled = total deposited. -/
def ConservesBalance {Nullifier : Type} (s : BlindCreditPoolState Nullifier) : Prop :=
  s.unredeemedSupply + s.operatorPending + s.operatorSettled = s.totalDeposited

/-- Valid operations on the blind credit pool. -/
inductive PoolOp (Nullifier : Type) where
  | mint (amount : Nat)
  | redeem (nullifier : Nullifier) (amount : Nat)
  | settle (amount : Nat)
  deriving Repr

/-- Deterministic state transition function for a single pool operation. -/
def stepPool {Nullifier : Type} [DecidableEq Nullifier]
    (s : BlindCreditPoolState Nullifier) :
    PoolOp Nullifier → Option (BlindCreditPoolState Nullifier)
  | .mint amt =>
    some { s with
      totalDeposited := s.totalDeposited + amt
      unredeemedSupply := s.unredeemedSupply + amt }
  | .redeem nf amt =>
    if nf ∈ s.spentNullifiers then
      none
    else if amt ≤ s.unredeemedSupply then
      some { s with
        unredeemedSupply := s.unredeemedSupply - amt
        operatorPending := s.operatorPending + amt
        spentNullifiers := nf :: s.spentNullifiers }
    else
      none
  | .settle amt =>
    if amt ≤ s.operatorPending then
      some { s with
        operatorPending := s.operatorPending - amt
        operatorSettled := s.operatorSettled + amt }
    else
      none

/-- Applies a sequence of pool operations, halting with `none` if any invalid op occurs. -/
def applyOps {Nullifier : Type} [DecidableEq Nullifier]
    (s : BlindCreditPoolState Nullifier) :
    List (PoolOp Nullifier) → Option (BlindCreditPoolState Nullifier)
  | [] => some s
  | op :: rest =>
    match stepPool s op with
    | none => none
    | some s' => applyOps s' rest

/-- Single transition preserves `ConservesBalance`. -/
theorem stepPool_conserves_balance {Nullifier : Type} [DecidableEq Nullifier]
    (s s' : BlindCreditPoolState Nullifier) (op : PoolOp Nullifier)
    (hInv : ConservesBalance s)
    (hStep : stepPool s op = some s') :
    ConservesBalance s' := by
  unfold ConservesBalance at *
  cases op with
  | mint amt =>
    simp only [stepPool, Option.some.injEq] at hStep
    subst hStep
    dsimp
    omega
  | redeem nf amt =>
    simp only [stepPool] at hStep
    split at hStep
    · cases hStep
    · split at hStep
      · simp only [Option.some.injEq] at hStep
        subst hStep
        dsimp
        omega
      · cases hStep
  | settle amt =>
    simp only [stepPool] at hStep
    split at hStep
    · simp only [Option.some.injEq] at hStep
      subst hStep
      dsimp
      omega
    · cases hStep

/--
**Theorem 6 (Operator Settlement & Pool Conservation):**
Starting from an empty pool, ANY valid sequence of `mint`, `redeem`, and `settle` transitions
preserves exact conservation of funds:
`unredeemedSupply + operatorPending + operatorSettled = totalDeposited`.
-/
theorem operator_settlement_conservation {Nullifier : Type} [DecidableEq Nullifier]
    (ops : List (PoolOp Nullifier))
    (sFinal : BlindCreditPoolState Nullifier)
    (hRun : applyOps (BlindCreditPoolState.empty Nullifier) ops = some sFinal) :
    ConservesBalance sFinal := by
  have hAux :
      ∀ (s : BlindCreditPoolState Nullifier) (l : List (PoolOp Nullifier))
        (sf : BlindCreditPoolState Nullifier),
        ConservesBalance s → applyOps s l = some sf → ConservesBalance sf := by
    intro s l
    induction l generalizing s with
    | nil =>
      intro sf hInv hEq
      simp only [applyOps, Option.some.injEq] at hEq
      subst hEq
      exact hInv
    | cons op rest ih =>
      intro sf hInv hEq
      simp only [applyOps] at hEq
      cases hStep : stepPool s op with
      | none =>
        rw [hStep] at hEq
        cases hEq
      | some sMid =>
        rw [hStep] at hEq
        have hMid := stepPool_conserves_balance s sMid op hInv hStep
        exact ih sMid sf hMid hEq
  have hEmpty : ConservesBalance (BlindCreditPoolState.empty Nullifier) := by
    simp [ConservesBalance, BlindCreditPoolState.empty]
  exact hAux (BlindCreditPoolState.empty Nullifier) ops sFinal hEmpty hRun

/-- Spent nullifiers are monotonic: once spent, a nullifier is NEVER removed by any transition. -/
theorem stepPool_nullifiers_monotone {Nullifier : Type} [DecidableEq Nullifier]
    (s s' : BlindCreditPoolState Nullifier) (op : PoolOp Nullifier) (nf : Nullifier)
    (hIn : nf ∈ s.spentNullifiers)
    (hStep : stepPool s op = some s') :
    nf ∈ s'.spentNullifiers := by
  cases op with
  | mint amt =>
    simp only [stepPool, Option.some.injEq] at hStep
    subst hStep
    exact hIn
  | redeem nf2 amt =>
    simp only [stepPool] at hStep
    split at hStep
    · cases hStep
    · split at hStep
      · simp only [Option.some.injEq] at hStep
        subst hStep
        exact List.mem_cons_of_mem nf2 hIn
      · cases hStep
  | settle amt =>
    simp only [stepPool] at hStep
    split at hStep
    · simp only [Option.some.injEq] at hStep
      subst hStep
      exact hIn
    · cases hStep

theorem applyOps_nullifiers_monotone {Nullifier : Type} [DecidableEq Nullifier]
    (ops : List (PoolOp Nullifier))
    (s s' : BlindCreditPoolState Nullifier) (nf : Nullifier)
    (hIn : nf ∈ s.spentNullifiers)
    (hRun : applyOps s ops = some s') :
    nf ∈ s'.spentNullifiers := by
  induction ops generalizing s with
  | nil =>
    simp only [applyOps, Option.some.injEq] at hRun
    subst hRun
    exact hIn
  | cons op rest ih =>
    simp only [applyOps] at hRun
    cases hStep : stepPool s op with
    | none =>
      rw [hStep] at hRun
      cases hRun
    | some sMid =>
      rw [hStep] at hRun
      have hMid := stepPool_nullifiers_monotone s sMid op nf hIn hStep
      exact ih sMid hMid hRun

/--
**Theorem 7 (No Double-Spend of Credit Nullifiers):**
If `redeem nf amt1` succeeds on state `s0` producing `s1`, then after ANY arbitrary sequence
of subsequent pool transitions `ops` producing `s2`, any second attempt `redeem nf amt2` on `s2`
is ALWAYS rejected (`none`).
-/
theorem no_double_spend_nullifiers {Nullifier : Type} [DecidableEq Nullifier]
    (s0 s1 s2 : BlindCreditPoolState Nullifier)
    (nf : Nullifier) (amt1 amt2 : Nat)
    (ops : List (PoolOp Nullifier))
    (hFirst : stepPool s0 (.redeem nf amt1) = some s1)
    (hLater : applyOps s1 ops = some s2) :
    stepPool s2 (.redeem nf amt2) = none := by
  have hSpent1 : nf ∈ s1.spentNullifiers := by
    simp only [stepPool] at hFirst
    split at hFirst
    · cases hFirst
    · split at hFirst
      · simp only [Option.some.injEq] at hFirst
        subst hFirst
        exact List.mem_cons_self ..
      · cases hFirst
  have hSpent2 : nf ∈ s2.spentNullifiers :=
    applyOps_nullifiers_monotone ops s1 s2 nf hSpent1 hLater
  simp [stepPool, hSpent2]

end DauntlessProofs
