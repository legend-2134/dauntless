/-!
# Dauntless Parameterized Bisection Protocol — Termination & Isolation Proofs

Formally verifies the Solana `ComputeCourt` parameterized binary-search bisection
state machine over arbitrary `totalSteps > 0`:
- `ceilLog2`: exact upper bound `ceil(log2(totalSteps))` (6 for 64 steps, 20 for 660,000 steps,
  30 for 660,000,000 steps, 32+ for frontier models).
- `bisection_terminates_in_ceil_log2`: starting from `[0, totalSteps)`, interactive bisection
  reaches a single atomic step `hi - lo = 1` in at most `ceilLog2 totalSteps` rounds.
- `bisection_isolates_first_divergence`: given any honest and claimed traces that agree at step `0`
  and disagree at step `totalSteps`, bisection isolates a unique index `i < totalSteps` such that
  `honest i = claimed i` and `honest (i + 1) ≠ claimed (i + 1)`.
-/

namespace DauntlessProofs

/-- Exact `ceil(log2(n))` defined by well-founded halving on `n`. -/
def ceilLog2 : Nat → Nat
  | 0 => 0
  | 1 => 0
  | n + 2 => 1 + ceilLog2 ((n + 3) / 2)
termination_by n => n
decreasing_by omega

theorem ceilLog2_zero : ceilLog2 0 = 0 := by simp [ceilLog2]
theorem ceilLog2_one : ceilLog2 1 = 0 := by simp [ceilLog2]

theorem ceilLog2_step (n : Nat) (h : n ≥ 2) :
    ceilLog2 n = 1 + ceilLog2 ((n + 1) / 2) := by
  cases n with
  | zero => omega
  | succ k =>
    cases k with
    | zero => omega
    | succ m =>
      rw [ceilLog2]

theorem ceilLog2_mono : ∀ {a b : Nat}, a ≤ b → ceilLog2 a ≤ ceilLog2 b := by
  intro a b hab
  induction b using Nat.strongRecOn generalizing a with
  | ind b ih =>
    by_cases ha : a ≤ 1
    · cases a with
      | zero => simp [ceilLog2]
      | succ k =>
        cases k with
        | zero => simp [ceilLog2]
        | succ _ => omega
    · have ha2 : a ≥ 2 := by omega
      have hb2 : b ≥ 2 := by omega
      rw [ceilLog2_step a ha2, ceilLog2_step b hb2]
      have hdiv : (a + 1) / 2 ≤ (b + 1) / 2 := by omega
      have hlt : (b + 1) / 2 < b := by omega
      have hrec := ih ((b + 1) / 2) hlt hdiv
      omega

/-- Concrete checks matching `ComputeCourt::ceil_log2_u64` across 6, 20, and 30 rounds. -/
theorem ceilLog2_64 : ceilLog2 64 = 6 := by
  repeat (rw [ceilLog2_step _ (by omega)]; dsimp only)
  simp [ceilLog2]

theorem ceilLog2_660k : ceilLog2 660000 = 20 := by
  repeat (rw [ceilLog2_step _ (by omega)]; dsimp only)
  simp [ceilLog2]

theorem ceilLog2_660m : ceilLog2 660000000 = 30 := by
  repeat (rw [ceilLog2_step _ (by omega)]; dsimp only)
  simp [ceilLog2]

/-- On-chain bisection bracket `[lo, hi)` and completed round counter. -/
structure BisectState where
  lo : Nat
  hi : Nat
  rounds : Nat
  deriving Repr, DecidableEq

/-- Midpoint matching `DisputeAccount::current_mid` (`lo + (hi - lo) / 2`). -/
def BisectState.mid (s : BisectState) : Nat :=
  s.lo + (s.hi - s.lo) / 2

/-- Single interactive bisection round: challenger selects right (`true`) or left (`false`). -/
def bisectStep (s : BisectState) (chooseRight : Bool) : BisectState :=
  let m := s.mid
  if chooseRight then
    { lo := m, hi := s.hi, rounds := s.rounds + 1 }
  else
    { lo := s.lo, hi := m, rounds := s.rounds + 1 }

/-- Running bisection with an arbitrary challenger choice function until `hi - lo ≤ 1`. -/
def runBisection (chooseRight : BisectState → Bool) (s : BisectState) : BisectState :=
  if s.hi - s.lo ≤ 1 then
    s
  else
    runBisection chooseRight (bisectStep s (chooseRight s))
termination_by s.hi - s.lo
decreasing_by
  simp only [bisectStep, BisectState.mid]
  split <;> dsimp <;> omega

/-- Each bisection round strictly halves the interval to at most `(len + 1) / 2`. -/
theorem bisectStep_width_le (s : BisectState) (b : Bool) (h : s.hi - s.lo ≥ 2) :
    (bisectStep s b).hi - (bisectStep s b).lo ≥ 1 ∧
    (bisectStep s b).hi - (bisectStep s b).lo ≤ (s.hi - s.lo + 1) / 2 := by
  simp only [bisectStep, BisectState.mid]
  cases b <;> dsimp <;> omega

theorem bisectStep_bounds (s : BisectState) (b : Bool) (h : s.hi - s.lo ≥ 2) :
    s.lo ≤ (bisectStep s b).lo ∧
    (bisectStep s b).hi ≤ s.hi ∧
    (bisectStep s b).rounds = s.rounds + 1 := by
  simp only [bisectStep, BisectState.mid]
  cases b <;> dsimp <;> omega

/-- General termination bound from any bracket `[lo, hi)` with `lo < hi`. -/
theorem runBisection_terminates_aux
    (chooseRight : BisectState → Bool) (s : BisectState) (h : s.lo < s.hi) :
    (runBisection chooseRight s).hi = (runBisection chooseRight s).lo + 1 ∧
    s.lo ≤ (runBisection chooseRight s).lo ∧
    (runBisection chooseRight s).hi ≤ s.hi ∧
    (runBisection chooseRight s).rounds ≤ s.rounds + ceilLog2 (s.hi - s.lo) := by
  generalize hlen : s.hi - s.lo = len
  induction len using Nat.strongRecOn generalizing s with
  | ind len ih =>
    unfold runBisection
    by_cases hdone : s.hi - s.lo ≤ 1
    · simp only [hdone, ↓reduceIte]
      omega
    · simp only [hdone, ↓reduceIte]
      have hge2 : s.hi - s.lo ≥ 2 := by omega
      have hwidth := bisectStep_width_le s (chooseRight s) hge2
      have hbounds := bisectStep_bounds s (chooseRight s) hge2
      have hlo_lt_hi' : (bisectStep s (chooseRight s)).lo < (bisectStep s (chooseRight s)).hi := by
        omega
      have hlt : (bisectStep s (chooseRight s)).hi - (bisectStep s (chooseRight s)).lo < len := by
        omega
      have hrec := ih _ hlt (bisectStep s (chooseRight s)) hlo_lt_hi' rfl
      have hlog_step : ceilLog2 len = 1 + ceilLog2 ((s.hi - s.lo + 1) / 2) := by
        rw [← hlen]
        exact ceilLog2_step (s.hi - s.lo) hge2
      have hlog_mono :
          ceilLog2 ((bisectStep s (chooseRight s)).hi - (bisectStep s (chooseRight s)).lo) ≤
          ceilLog2 ((s.hi - s.lo + 1) / 2) :=
        ceilLog2_mono hwidth.2
      refine ⟨hrec.1, ?_, ?_, ?_⟩
      · omega
      · omega
      · omega

/--
**Theorem 1 (Parameterized Bisection Termination):**
For ANY `totalSteps > 0`, binary search starting from `[0, totalSteps)` terminates in at most
`ceilLog2 totalSteps` rounds with `final.hi = final.lo + 1` and `final.lo < totalSteps`.
-/
theorem bisection_terminates_in_ceil_log2
    (totalSteps : Nat) (hPos : totalSteps > 0)
    (chooseRight : BisectState → Bool) :
    let init : BisectState := { lo := 0, hi := totalSteps, rounds := 0 }
    let final := runBisection chooseRight init
    final.hi = final.lo + 1 ∧
    final.lo < totalSteps ∧
    final.rounds ≤ ceilLog2 totalSteps := by
  have h := runBisection_terminates_aux chooseRight { lo := 0, hi := totalSteps, rounds := 0 } hPos
  simp only [Nat.sub_zero, Nat.zero_add] at h
  exact ⟨h.1, by omega, h.2.2.2⟩

/-- Honest watchtower challenger choice function: choose right iff traces agree at midpoint. -/
def watchtowerChooseRight {State : Type} [DecidableEq State]
    (honest claimed : Nat → State) (s : BisectState) : Bool :=
  decide (honest s.mid = claimed s.mid)

/-- The divergence invariant `honest lo = claimed lo ∧ honest hi ≠ claimed hi` is preserved at every round. -/
theorem watchtower_preserves_divergence {State : Type} [DecidableEq State]
    (honest claimed : Nat → State) (s : BisectState)
    (hAgree : honest s.lo = claimed s.lo)
    (hDisagree : honest s.hi ≠ claimed s.hi) :
    honest (bisectStep s (watchtowerChooseRight honest claimed s)).lo =
      claimed (bisectStep s (watchtowerChooseRight honest claimed s)).lo ∧
    honest (bisectStep s (watchtowerChooseRight honest claimed s)).hi ≠
      claimed (bisectStep s (watchtowerChooseRight honest claimed s)).hi := by
  simp only [bisectStep, watchtowerChooseRight]
  by_cases hm : honest s.mid = claimed s.mid
  · simp [hm, hDisagree]
  · simp [hm, hAgree]

theorem runBisection_preserves_divergence {State : Type} [DecidableEq State]
    (honest claimed : Nat → State) (s : BisectState)
    (h : s.lo < s.hi)
    (hAgree : honest s.lo = claimed s.lo)
    (hDisagree : honest s.hi ≠ claimed s.hi) :
    honest (runBisection (watchtowerChooseRight honest claimed) s).lo =
      claimed (runBisection (watchtowerChooseRight honest claimed) s).lo ∧
    honest (runBisection (watchtowerChooseRight honest claimed) s).hi ≠
      claimed (runBisection (watchtowerChooseRight honest claimed) s).hi := by
  generalize hlen : s.hi - s.lo = len
  induction len using Nat.strongRecOn generalizing s with
  | ind len ih =>
    unfold runBisection
    by_cases hdone : s.hi - s.lo ≤ 1
    · simp only [hdone, ↓reduceIte]
      exact ⟨hAgree, hDisagree⟩
    · simp only [hdone, ↓reduceIte]
      have hge2 : s.hi - s.lo ≥ 2 := by omega
      have hwidth := bisectStep_width_le s (watchtowerChooseRight honest claimed s) hge2
      have hinv := watchtower_preserves_divergence honest claimed s hAgree hDisagree
      have hlt :
          (bisectStep s (watchtowerChooseRight honest claimed s)).hi -
          (bisectStep s (watchtowerChooseRight honest claimed s)).lo < len := by
        omega
      have hlo_lt_hi' :
          (bisectStep s (watchtowerChooseRight honest claimed s)).lo <
          (bisectStep s (watchtowerChooseRight honest claimed s)).hi := by
        omega
      exact ih _ hlt (bisectStep s (watchtowerChooseRight honest claimed s))
        hlo_lt_hi' hinv.1 hinv.2 rfl

/--
**Theorem 2 (Unique Divergence Point Isolation):**
For ANY `totalSteps > 0` and ANY two traces `honest` and `claimed` agreeing at step `0` and
disagreeing at step `totalSteps`, interactive bisection terminates in `≤ ceilLog2 totalSteps` rounds
at a unique step index `i < totalSteps` where `honest i = claimed i` and `honest (i + 1) ≠ claimed (i + 1)`.
-/
theorem bisection_isolates_first_divergence {State : Type} [DecidableEq State]
    (totalSteps : Nat) (hPos : totalSteps > 0)
    (honest claimed : Nat → State)
    (hStart : honest 0 = claimed 0)
    (hEnd : honest totalSteps ≠ claimed totalSteps) :
    ∃ i : Nat,
      i < totalSteps ∧
      honest i = claimed i ∧
      honest (i + 1) ≠ claimed (i + 1) ∧
      (runBisection (watchtowerChooseRight honest claimed)
        { lo := 0, hi := totalSteps, rounds := 0 }).lo = i ∧
      (runBisection (watchtowerChooseRight honest claimed)
        { lo := 0, hi := totalSteps, rounds := 0 }).rounds ≤ ceilLog2 totalSteps := by
  let init : BisectState := { lo := 0, hi := totalSteps, rounds := 0 }
  let final := runBisection (watchtowerChooseRight honest claimed) init
  have hTerm := bisection_terminates_in_ceil_log2 totalSteps hPos
    (watchtowerChooseRight honest claimed)
  have hDiv := runBisection_preserves_divergence honest claimed init hPos hStart hEnd
  refine ⟨final.lo, hTerm.2.1, hDiv.1, ?_, rfl, hTerm.2.2⟩
  have hHi : final.hi = final.lo + 1 := hTerm.1
  rw [← hHi]
  exact hDiv.2

end DauntlessProofs
