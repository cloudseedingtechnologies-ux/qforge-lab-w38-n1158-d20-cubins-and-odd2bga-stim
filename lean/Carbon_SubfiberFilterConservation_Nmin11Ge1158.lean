import Mathlib

/-!
# Carbon_SubfiberFilterConservation_Nmin11Ge1158 — Tier-1 Dual-Kernel Proof #57
Lean 4.36.0 + `nanoda_bin`: `0` `set_option`, `0` `native_decide`, `0` `sorry`, standard 3 axioms ONLY.
1. `L5_subfiber_filter_cap`: Applying 4-step antipodal confinement directly to the filtered sub-fiber
   `Fge = Fy.filter (fun pb => R ≤ pb.1.card)` (`R + 4 ≤ B.card`) proves `Fge.card ≤ B.card - R - 1`,
   collapsing ALL layer excess weights `(R - j)` down to `1`:
     `Fy.card ≤ (B.card - R - 1) + (Fy.filter (fun pb => pb.1.card < R)).card`!
2. `subfiber_filter_r_layer_bound` (`R + 5 ≤ n`, ALL even & odd `N` via `L6_exists_involution_free_shift_ge3`):
   Summing over `S_sums` (saving `R - |W|` on every `|W| < R`) and `U` cancels `c_{0..R-1}` completely:
     `(2^m - 1) + ∑ k < R, (R - k) * m.choose k ≤ (m - R - 1) * (N - 2^m) + ∑ j < R, m * (m - 1).choose j`!
3. Concrete Corollaries (all verified via standard 3 axioms ONLY):
   - `subfiber_conservation_n11_ge_1158`: `N_min(11) >= 1,158` (`+31` beyond Sitjar `1,127`, kills `N = 1,157 = 13 × 89`!)
   - `subfiber_conservation_n12_ge_2291`: `N_min(12) >= 2,291` (`+56` beyond Sitjar `2,235`, ALL even & odd `N`!)
   - `subfiber_conservation_n13_ge_4537`: `N_min(13) >= 4,537` (`+99` beyond Sitjar `4,438`)
   - `subfiber_conservation_n15_ge_17906`: `N_min(15) >= 17,906` (`+351` beyond Sitjar `17,555`, `+31` beyond `#56`!)
   - `subfiber_conservation_n20_ge_560495`: `N_min(20) >= 560,495` (`+8,612` beyond Sitjar `551,883`, `+357` beyond `#56`!)
   - `subfiber_conservation_n24_ge_8870512`: `N_min(24) >= 8,870,512` (`+117,181` beyond Sitjar `8,753,331`, `+3,582` beyond `#56`!)
4. Genuine Non-Degenerate Threshold-Sharpness Mutant (`mutant_M57_subfiber_cap_threshold_r_plus_4_sharp`):
   On `ValidFonSet 40 5 {0, 1, 3, 10, 21}` (`m = 4, R = 1`), relaxing `R + 4 ≤ B.card` by `1` to `R + 3 ≤ B.card`
   produces `3 > 2 = B.card - R - 1` colliding pairs at `y = 5 : ZMod 40` (`({3}, 1)`, `({3}, 21)`, `({1, 3, 21}, 10)`).
-/

def ValidFonSet (N n : ℕ) (A : Finset (ZMod N)) : Prop :=
  A.card = n ∧
  ∀ M : Multiset (ZMod N),
    (∀ x ∈ M, x ∈ A) → M.card = n → M.sum = ∑ x ∈ A, x → M = A.val

def translateZeroEmb {N : ℕ} (a0 : ZMod N) : ZMod N ↪ ZMod N :=
  ⟨fun x => x - a0, sub_left_injective⟩

section SubfiberFilterEngine

lemma L1_finset_val_sum {R : Type*} [AddCommMonoid R] (S : Finset R) :
    S.val.sum = ∑ x ∈ S, x := by
  induction S using Finset.cons_induction with
  | empty => simp
  | cons a s _ ih => simp [ih]

lemma L1_multiset_sub_sum {N : ℕ} (a0 : ZMod N) (M : Multiset (ZMod N)) :
    (M.map (fun y => y - a0)).sum = M.sum - (M.card : ZMod N) * a0 := by
  induction M using Multiset.induction_on with
  | empty => simp
  | cons x s ih =>
    simp only [Multiset.map_cons, Multiset.sum_cons, Multiset.card_cons, Nat.cast_add,
      Nat.cast_one, ih]; ring

lemma L1_translate_zero {N n : ℕ} {A : Finset (ZMod N)}
    (hValid : ValidFonSet N n A) {a0 : ZMod N} (ha0 : a0 ∈ A) :
    (0 : ZMod N) ∈ A.map (translateZeroEmb a0) ∧
    ValidFonSet N n (A.map (translateZeroEmb a0)) := by
  refine ⟨Finset.mem_map.mpr ⟨a0, ha0, sub_self a0⟩, ⟨by simpa using hValid.1, ?_⟩⟩
  intro M' hSupp' hCard' hSum'
  set M : Multiset (ZMod N) := M'.map (fun z => z + a0)
  have hBack : M.map (translateZeroEmb a0) = M' := by
    simp only [M, Multiset.map_map, Function.comp_def, translateZeroEmb,
      Function.Embedding.coeFn_mk, add_sub_cancel_right, Multiset.map_id']
  have hSupp : ∀ x ∈ M, x ∈ A := by
    intro x hx; rcases Multiset.mem_map.mp hx with ⟨z, hzM', rfl⟩
    rcases Finset.mem_map.mp (hSupp' z hzM') with ⟨a, haA, haEq⟩
    have hEq : a = z + a0 := by
      simp only [translateZeroEmb, Function.Embedding.coeFn_mk] at haEq; linear_combination haEq
    exact hEq ▸ haA
  have hCard : M.card = n := by simpa [M] using hCard'
  have hSum : M.sum = ∑ x ∈ A, x := by
    have hM' : M'.sum = M.sum - (M.card : ZMod N) * a0 := by
      rw [← hBack]; exact L1_multiset_sub_sum a0 M
    have hA' : (∑ z ∈ A.map (translateZeroEmb a0), z) = (∑ x ∈ A, x) - (A.card : ZMod N) * a0 := by
      rw [Finset.sum_map]
      change (A.val.map (fun y => y - a0)).sum = _
      rw [L1_multiset_sub_sum, L1_finset_val_sum, Finset.card_def]
    rw [hM', hA', hCard, hValid.1] at hSum'; linear_combination hSum'
  rw [← hBack, hValid.2 M hSupp hCard hSum]; rfl

lemma L2_powerset_inj {N n : ℕ} {A : Finset (ZMod N)}
    (hValid : ValidFonSet N n A) (h0 : (0 : ZMod N) ∈ A) :
    Set.InjOn (fun W : Finset (ZMod N) => ∑ x ∈ W, x) ↑((A.erase 0).powerset) := by
  intro W1 hW1 W2 hW2 hSumEq
  have hSub1 : W1 ⊆ A.erase 0 := Finset.mem_powerset.mp hW1
  have hSub2 : W2 ⊆ A.erase 0 := Finset.mem_powerset.mp hW2
  by_contra hNe
  have hAsym : ∀ U V : Finset (ZMod N),
      U ⊆ A.erase 0 → V ⊆ A.erase 0 → U ≠ V → U.card ≤ V.card →
      (∑ x ∈ U, x) ≠ (∑ x ∈ V, x) := by
    intro U V hU hV hUV_ne hCardLe hEqUV
    have hV_A : V ⊆ A := hV.trans (Finset.erase_subset 0 A)
    have hU_A : U ⊆ A := hU.trans (Finset.erase_subset 0 A)
    let M : Multiset (ZMod N) := Multiset.replicate (V.card - U.card) 0 + U.val + (A \ V).val
    have hSupp : ∀ x ∈ M, x ∈ A := by
      intro x hx; simp only [M, Multiset.mem_add, Finset.mem_val] at hx
      rcases hx with (hx0 | hxU) | hxR
      · rw [(Multiset.mem_replicate.mp hx0).2]; exact h0
      · exact hU_A hxU
      · exact (Finset.mem_sdiff.mp hxR).1
    have hCard : M.card = n := by
      have hVR : V.card + (A \ V).card = n := by
        rw [← Finset.card_union_of_disjoint Finset.disjoint_sdiff,
            Finset.union_sdiff_of_subset hV_A, hValid.1]
      simp only [M, Multiset.card_add, Multiset.card_replicate, ← Finset.card_def]; omega
    have hValA : A.val = V.val + (A \ V).val := by
      ext x; rw [Multiset.count_add]
      by_cases hxA : x ∈ A
      · rw [Multiset.count_eq_one_of_mem A.nodup hxA]
        by_cases hxV : x ∈ V
        · rw [Multiset.count_eq_one_of_mem V.nodup hxV,
              Multiset.count_eq_zero.mpr (fun h => (Finset.mem_sdiff.mp h).2 hxV)]
        · rw [Multiset.count_eq_zero.mpr hxV,
              Multiset.count_eq_one_of_mem (A \ V).nodup (Finset.mem_sdiff.mpr ⟨hxA, hxV⟩)]
      · rw [Multiset.count_eq_zero.mpr hxA,
            Multiset.count_eq_zero.mpr (fun h => hxA (hV_A h)),
            Multiset.count_eq_zero.mpr (fun h => hxA (Finset.mem_sdiff.mp h).1)]
    have hSum : M.sum = ∑ x ∈ A, x := by
      rw [← L1_finset_val_sum A, hValA, Multiset.sum_add]
      simp only [Multiset.sum_add, Multiset.sum_replicate, nsmul_eq_mul, mul_zero, zero_add]
      rw [L1_finset_val_sum U, L1_finset_val_sum V, hEqUV]
    have hMA : M = A.val := hValid.2 M hSupp hCard hSum
    obtain ⟨y, hyVU⟩ : (V \ U).Nonempty := by
      by_contra hE; rw [Finset.not_nonempty_iff_eq_empty] at hE
      exact hUV_ne (Finset.eq_of_subset_of_card_le (Finset.sdiff_eq_empty_iff_subset.mp hE) hCardLe).symm
    rcases Finset.mem_sdiff.mp hyVU with ⟨hyV, hyNotU⟩
    have hyNe0 : y ≠ 0 := (Finset.mem_erase.mp (hV hyV)).1
    have hyNotM : y ∉ M := by
      simp only [M, Multiset.mem_add, Finset.mem_val, not_or]
      exact ⟨⟨fun hR => hyNe0 (Multiset.mem_replicate.mp hR).2, hyNotU⟩,
             fun hRest => (Finset.mem_sdiff.mp hRest).2 hyV⟩
    exact hyNotM (hMA ▸ Finset.mem_def.mp (hV_A hyV))
  by_cases hLe : W1.card ≤ W2.card
  · exact hAsym W1 W2 hSub1 hSub2 hNe hLe hSumEq
  · exact hAsym W2 W1 hSub2 hSub1 (Ne.symm hNe) (by omega) hSumEq.symm

lemma L3_unique_nonzero_order2 {N : ℕ} [NeZero N] {y1 y2 : ZMod N}
    (h1 : y1 ≠ 0) (h2 : y2 ≠ 0) (hd1 : (2 : ZMod N) * y1 = 0) (hd2 : (2 : ZMod N) * y2 = 0) :
    y1 = y2 := by
  have hVal : ∀ y : ZMod N, y ≠ 0 → (2 : ZMod N) * y = 0 → 2 * y.val = N := by
    intro y hyNe h2y
    have hyPos : 0 < y.val := Nat.pos_of_ne_zero (fun h => hyNe ((ZMod.val_eq_zero y).mp h))
    have hyLt : y.val < N := ZMod.val_lt y
    have hAdd0 : (y + y).val = 0 := by rw [show y + y = 0 by linear_combination h2y, ZMod.val_zero]
    rw [ZMod.val_add] at hAdd0
    rcases Nat.dvd_of_mod_eq_zero hAdd0 with ⟨k, hk⟩
    have hk1 : k = 1 := by nlinarith
    subst hk1; omega
  exact ZMod.val_injective N (by have := hVal y1 h1 hd1; have := hVal y2 h2 hd2; omega)

lemma L4_no_2b_eq_subset_sum {N n : ℕ} {A : Finset (ZMod N)}
    (hValid : ValidFonSet N n A) (h0 : (0 : ZMod N) ∈ A)
    {b : ZMod N} (hb : b ∈ A.erase 0)
    {P W : Finset (ZMod N)} (hPB : P ⊆ (A.erase 0).erase b) (hWB : W ⊆ A.erase 0)
    (hEq : (∑ x ∈ P, x) + (2 : ZMod N) * b = ∑ x ∈ W, x) :
    b ∉ W ∧ W.card ≤ P.card := by
  set B := A.erase 0
  have hbNotP : b ∉ P := fun h => (Finset.mem_erase.mp (hPB h)).1 rfl
  have hPSubB : P ⊆ B := hPB.trans (Finset.erase_subset b B)
  have hbNotW : b ∉ W := by
    intro hbW
    have hWEr : (∑ x ∈ W, x) = b + ∑ x ∈ W.erase b, x := by
      conv_lhs => rw [← Finset.insert_erase hbW, Finset.sum_insert (Finset.notMem_erase b W)]
    have hEqS := L2_powerset_inj hValid h0
      (Finset.mem_powerset.mpr (Finset.insert_subset_iff.mpr ⟨hb, hPSubB⟩))
      (Finset.mem_powerset.mpr ((Finset.erase_subset b W).trans hWB))
      (by dsimp only; rw [Finset.sum_insert hbNotP]; linear_combination hEq + hWEr)
    exact (Finset.notMem_erase b W) (hEqS ▸ Finset.mem_insert_self b P)
  refine ⟨hbNotW, ?_⟩
  by_contra hGt
  set P' := P \ W; set W' := W \ P
  have hCD : P'.card + 1 ≤ W'.card := by
    have c1 : P'.card + (P ∩ W).card = P.card := Finset.card_sdiff_add_card_inter P W
    have c2 : W'.card + (W ∩ P).card = W.card := Finset.card_sdiff_add_card_inter W P
    rw [Finset.inter_comm W P] at c2; omega
  have hSD : (∑ x ∈ P', x) + (2 : ZMod N) * b = ∑ x ∈ W', x := by
    have s1 : (∑ x ∈ P', x) + ∑ x ∈ P ∩ W, x = ∑ x ∈ P, x := by
      rw [← Finset.sum_union (Finset.disjoint_sdiff_inter P W), Finset.sdiff_union_inter]
    have s2 : (∑ x ∈ W', x) + ∑ x ∈ W ∩ P, x = ∑ x ∈ W, x := by
      rw [← Finset.sum_union (Finset.disjoint_sdiff_inter W P), Finset.sdiff_union_inter]
    rw [Finset.inter_comm W P] at s2
    linear_combination hEq + s1 - s2
  have h0NotW' : (0 : ZMod N) ∉ W' := fun h => (Finset.mem_erase.mp (hWB (Finset.mem_sdiff.mp h).1)).1 rfl
  have hInsA : insert (0 : ZMod N) W' ⊆ A :=
    Finset.insert_subset_iff.mpr ⟨h0, (Finset.sdiff_subset.trans hWB).trans (Finset.erase_subset 0 A)⟩
  let M : Multiset (ZMod N) :=
    Multiset.replicate (W'.card - (P'.card + 1)) 0 + (b ::ₘ b ::ₘ P'.val) + (A \ insert 0 W').val
  have hSuppM : ∀ x ∈ M, x ∈ A := by
    intro x hx; simp only [M, Multiset.mem_add, Multiset.mem_cons, Finset.mem_val] at hx
    rcases hx with (hx0 | (rfl | rfl | hxP')) | hxR
    · rw [(Multiset.mem_replicate.mp hx0).2]; exact h0
    · exact (Finset.erase_subset 0 A) hb
    · exact (Finset.erase_subset 0 A) hb
    · exact (Finset.erase_subset 0 A) (hPSubB (Finset.mem_sdiff.mp hxP').1)
    · exact (Finset.mem_sdiff.mp hxR).1
  have hRestC : (A \ insert (0 : ZMod N) W').card + (W'.card + 1) = n := by
    rw [← Finset.card_insert_of_notMem h0NotW',
        ← Finset.card_union_of_disjoint Finset.disjoint_sdiff.symm,
        Finset.sdiff_union_of_subset hInsA, hValid.1]
  have hCardM : M.card = n := by
    simp only [M, Multiset.card_add, Multiset.card_replicate, Multiset.card_cons, ← Finset.card_def]; omega
  have hSumM : M.sum = ∑ x ∈ A, x := by
    have hSpA : (∑ x ∈ A, x) = (∑ x ∈ insert (0 : ZMod N) W', x) + ∑ x ∈ A \ insert 0 W', x := by
      conv_lhs => rw [← Finset.sdiff_union_of_subset hInsA]
      rw [Finset.sum_union Finset.disjoint_sdiff.symm, add_comm]
    rw [hSpA, Finset.sum_insert h0NotW', zero_add]
    simp only [M, Multiset.sum_add, Multiset.sum_replicate, nsmul_eq_mul, mul_zero, zero_add,
      Multiset.sum_cons, L1_finset_val_sum]
    linear_combination hSD
  have hMA : M = A.val := hValid.2 M hSuppM hCardM hSumM
  have hCntA : Multiset.count b A.val = 1 :=
    Multiset.count_eq_one_of_mem A.nodup ((Finset.erase_subset 0 A) hb)
  have hCntM : 2 ≤ Multiset.count b M := by
    simp only [M, Multiset.count_add, Multiset.count_cons_self]; omega
  rw [hMA, hCntA] at hCntM; omega

lemma L4_hit_step_universal {N n : ℕ} {A : Finset (ZMod N)}
    (hValid : ValidFonSet N n A) (h0 : (0 : ZMod N) ∈ A)
    {b b' : ZMod N} (hb : b ∈ A.erase 0) (hb' : b' ∈ A.erase 0)
    {P P' : Finset (ZMod N)} (hP : P ⊆ (A.erase 0).erase b) (hP' : P' ⊆ (A.erase 0).erase b')
    (hEq : (∑ x ∈ P, x) + (2 : ZMod N) * b = (∑ x ∈ P', x) + (2 : ZMod N) * b')
    (hb'InP : b' ∈ P) :
    P'.card + 2 ≤ P.card := by
  have hb'NotP' : b' ∉ P' := fun h => (Finset.mem_erase.mp (hP' h)).1 rfl
  have sP : (∑ x ∈ P, x) = b' + ∑ x ∈ P.erase b', x := by
    conv_lhs => rw [← Finset.insert_erase hb'InP, Finset.sum_insert (Finset.notMem_erase b' P)]
  have sW : (∑ x ∈ insert b' P', x) = b' + ∑ x ∈ P', x := Finset.sum_insert hb'NotP'
  obtain ⟨_, hLe⟩ := L4_no_2b_eq_subset_sum hValid h0 hb
    ((Finset.erase_subset b' P).trans hP)
    (Finset.insert_subset_iff.mpr ⟨hb', hP'.trans (Finset.erase_subset b' _)⟩)
    (by linear_combination hEq - sP - sW)
  have c1 : (insert b' P').card = P'.card + 1 := Finset.card_insert_of_notMem hb'NotP'
  have c2 : (P.erase b').card + 1 = P.card := Finset.card_erase_add_one hb'InP
  omega

/-- Filtered Sub-Fiber Cap (`L5_subfiber_filter_cap`):
    For ANY `y : ZMod N` and ANY `R : ℕ` with `R + 4 ≤ (A.erase 0).card`, the filtered sub-fiber
    `Fge = {pb ∈ AllPairs : S(pb.1) + 2*pb.2 = y ∧ R ≤ pb.1.card}` has cardinality `≤ B.card - R - 1`! -/
lemma L5_subfiber_filter_cap {N n : ℕ} [NeZero N] {A : Finset (ZMod N)}
    (hValid : ValidFonSet N n A) (h0 : (0 : ZMod N) ∈ A)
    (y : ZMod N) (R : ℕ) (hR4 : R + 4 ≤ (A.erase 0).card) :
    let B := A.erase 0
    let AllPairs := B.biUnion (fun b => ((B.erase b).powerset).image (fun P => (P, b)))
    (AllPairs.filter (fun pb => (∑ x ∈ pb.1, x) + (2 : ZMod N) * pb.2 = y ∧ R ≤ pb.1.card)).card ≤
      B.card - R - 1 := by
  intro B AllPairs
  set Fge := AllPairs.filter (fun pb => (∑ x ∈ pb.1, x) + (2 : ZMod N) * pb.2 = y ∧ R ≤ pb.1.card)
  have hSpec : ∀ {P b}, (P, b) ∈ Fge →
      b ∈ B ∧ P ⊆ B.erase b ∧ (∑ x ∈ P, x) + (2 : ZMod N) * b = y ∧ R ≤ P.card := by
    intro P b hIn
    rcases Finset.mem_filter.mp hIn with ⟨hAll, hSum, hR⟩
    rcases Finset.mem_biUnion.mp hAll with ⟨b0, hb0, hIm⟩
    rcases Finset.mem_image.mp hIm with ⟨Q, hQ, hEq⟩
    rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩
    exact ⟨hb0, Finset.mem_powerset.mp hQ, hSum, hR⟩
  have hSndInj : Set.InjOn Prod.snd (↑Fge : Set (Finset (ZMod N) × ZMod N)) := by
    intro ⟨P1, b1⟩ h1 ⟨P2, b2⟩ h2 hB; dsimp only at hB; subst hB
    obtain ⟨_, hS1, hE1, _⟩ := hSpec h1; obtain ⟨_, hS2, hE2, _⟩ := hSpec h2
    have hPEq := L2_powerset_inj hValid h0
      (Finset.mem_powerset.mpr (hS1.trans (Finset.erase_subset _ B)))
      (Finset.mem_powerset.mpr (hS2.trans (Finset.erase_subset _ B)))
      (by linear_combination hE1 - hE2)
    exact Prod.ext hPEq rfl
  set Sge := Fge.image Prod.snd
  have hSgeSub : Sge ⊆ B := fun b hb => by
    rcases Finset.mem_image.mp hb with ⟨⟨P, b'⟩, hIn, rfl⟩; exact (hSpec hIn).1
  have hSgeCard : Sge.card = Fge.card := Finset.card_image_of_injOn hSndInj
  by_contra hGt
  change R + 4 ≤ B.card at hR4
  have hFge4 : 4 ≤ Fge.card := by omega
  have hBSgeLeR : (B \ Sge).card ≤ R := by
    have hU : (B \ Sge).card + Sge.card = B.card := by
      rw [← Finset.card_union_of_disjoint Finset.disjoint_sdiff.symm, Finset.sdiff_union_of_subset hSgeSub]
    omega
  have hConfine : ∀ {F' : Finset (Finset (ZMod N) × ZMod N)} {P b},
      F' ⊆ Fge → (P, b) ∈ F' → (∀ q ∈ F', P.card ≤ q.1.card) → P ⊆ B \ (F'.image Prod.snd) := by
    intro F' P b hSub hIn hMin z hzP
    obtain ⟨hbB, hPSub, hPSum, _⟩ := hSpec (hSub hIn)
    refine Finset.mem_sdiff.mpr ⟨(Finset.erase_subset b B) (hPSub hzP), fun hzImg => ?_⟩
    rcases Finset.mem_image.mp hzImg with ⟨⟨P', z'⟩, hIn', hEqZ⟩; dsimp only at hEqZ; subst hEqZ
    obtain ⟨hzB, hP'Sub, hP'Sum, _⟩ := hSpec (hSub hIn')
    have hJump := L4_hit_step_universal hValid h0 hbB hzB hPSub hP'Sub (hPSum.trans hP'Sum.symm) hzP
    have hLe : P.card ≤ P'.card := hMin (P', z') hIn'
    omega
  obtain ⟨⟨P1, b1⟩, h1In, h1Min⟩ := Fge.exists_min_image (fun q => q.1.card) (Finset.card_pos.mp (by omega))
  have hP1Sub : P1 ⊆ B \ Sge := hConfine (Finset.Subset.refl _) h1In h1Min
  obtain ⟨hb1B, hP1Er, hSum1, hrP1⟩ := hSpec h1In
  have hP1Eq : P1 = B \ Sge := Finset.eq_of_subset_of_card_le hP1Sub (hBSgeLeR.trans hrP1)
  have hP1Card : P1.card = R := le_antisymm ((Finset.card_le_card hP1Sub).trans hBSgeLeR) hrP1
  set F1 := Fge.erase (P1, b1)
  have hF1C : 3 ≤ F1.card := by rw [Finset.card_erase_of_mem h1In]; omega
  obtain ⟨⟨P2, b2⟩, h2In1, h2Min⟩ := F1.exists_min_image (fun q => q.1.card) (Finset.card_pos.mp (by omega))
  have h2In : (P2, b2) ∈ Fge := Finset.mem_of_mem_erase h2In1
  obtain ⟨hb2B, hP2Er, hSum2, hrP2⟩ := hSpec h2In
  have hb2Ne1 : b2 ≠ b1 := fun h => (Finset.mem_erase.mp h2In1).1 (hSndInj h2In h1In h)
  have hP2Sub1 : P2 ⊆ insert b1 P1 := fun z hz => by
    have hzD := Finset.mem_sdiff.mp (hConfine (Finset.erase_subset _ _) h2In1 h2Min hz)
    by_cases hzb1 : z = b1
    · exact hzb1 ▸ Finset.mem_insert_self b1 P1
    · refine Finset.mem_insert_of_mem (hP1Eq ▸ Finset.mem_sdiff.mpr ⟨hzD.1, fun hzS => ?_⟩)
      rcases Finset.mem_image.mp hzS with ⟨⟨Q, z'⟩, hQIn, rfl⟩
      exact hzD.2 (Finset.mem_image.mpr ⟨(Q, z'), Finset.mem_erase.mpr ⟨fun h => hzb1 (congrArg Prod.snd h), hQIn⟩, rfl⟩)
  have hb1NotP2 : b1 ∉ P2 := fun hb1P2 => by
    have := L4_hit_step_universal hValid h0 hb2B hb1B hP2Er hP1Er (hSum2.trans hSum1.symm) hb1P2
    have := (Finset.card_le_card hP2Sub1).trans (Finset.card_insert_le b1 P1); omega
  have hP2Eq : P2 = P1 := Finset.eq_of_subset_of_card_le
    (fun z hz => (Finset.mem_insert.mp (hP2Sub1 hz)).resolve_left (fun h => hb1NotP2 (h ▸ hz))) (hP1Card ▸ hrP2)
  have h2b12 : (2 : ZMod N) * (b2 - b1) = 0 := by rw [hP2Eq] at hSum2; linear_combination hSum2 - hSum1
  set F2 := F1.erase (P2, b2)
  have hF2C : 2 ≤ F2.card := by rw [Finset.card_erase_of_mem h2In1]; omega
  obtain ⟨⟨P3, b3⟩, h3In2, h3Min⟩ := F2.exists_min_image (fun q => q.1.card) (Finset.card_pos.mp (by omega))
  have h3In1 : (P3, b3) ∈ F1 := Finset.mem_of_mem_erase h3In2
  have h3In : (P3, b3) ∈ Fge := Finset.mem_of_mem_erase h3In1
  obtain ⟨hb3B, hP3Er, hSum3, hrP3⟩ := hSpec h3In
  have hb3Ne1 : b3 ≠ b1 := fun h => (Finset.mem_erase.mp h3In1).1 (hSndInj h3In h1In h)
  have hb3Ne2 : b3 ≠ b2 := fun h => (Finset.mem_erase.mp h3In2).1 (hSndInj h3In h2In h)
  have hP3Sub : P3 ⊆ insert b2 (insert b1 P1) := fun z hz => by
    have hzD := Finset.mem_sdiff.mp
      (hConfine ((Finset.erase_subset _ _).trans (Finset.erase_subset _ _)) h3In2 h3Min hz)
    by_cases hzb2 : z = b2
    · exact hzb2 ▸ Finset.mem_insert_self _ _
    · by_cases hzb1 : z = b1
      · exact hzb1 ▸ Finset.mem_insert_of_mem (Finset.mem_insert_self _ _)
      · refine Finset.mem_insert_of_mem (Finset.mem_insert_of_mem (hP1Eq ▸ Finset.mem_sdiff.mpr ⟨hzD.1, fun hzS => ?_⟩))
        rcases Finset.mem_image.mp hzS with ⟨⟨Q, z'⟩, hQIn, rfl⟩
        exact hzD.2 (Finset.mem_image.mpr ⟨(Q, z'), Finset.mem_erase.mpr ⟨fun h => hzb2 (congrArg Prod.snd h),
          Finset.mem_erase.mpr ⟨fun h => hzb1 (congrArg Prod.snd h), hQIn⟩⟩, rfl⟩)
  have hP3Hit12 : b1 ∈ P3 ∨ b2 ∈ P3 := by
    by_contra hN
    have hnb1 : b1 ∉ P3 := fun h => hN (Or.inl h)
    have hnb2 : b2 ∉ P3 := fun h => hN (Or.inr h)
    have hSub1 : P3 ⊆ P1 := fun z hz => by
      rcases Finset.mem_insert.mp (hP3Sub hz) with rfl | h1
      · exact False.elim (hnb2 hz)
      · exact (Finset.mem_insert.mp h1).resolve_left (fun h => hnb1 (h ▸ hz))
    have hEq1 : P3 = P1 := Finset.eq_of_subset_of_card_le hSub1 (hP1Card ▸ hrP3)
    have h2b31 : (2 : ZMod N) * (b3 - b1) = 0 := by rw [hEq1] at hSum3; linear_combination hSum3 - hSum1
    exact hb3Ne2 (by linear_combination L3_unique_nonzero_order2 (sub_ne_zero.mpr hb3Ne1) (sub_ne_zero.mpr hb2Ne1) h2b31 h2b12)
  have hP3GeR2 : R + 2 ≤ P3.card := by
    rcases hP3Hit12 with hb1P3 | hb2P3
    · have := L4_hit_step_universal hValid h0 hb3B hb1B hP3Er hP1Er (hSum3.trans hSum1.symm) hb1P3; omega
    · have := L4_hit_step_universal hValid h0 hb3B hb2B hP3Er hP2Er (hSum3.trans hSum2.symm) hb2P3
      rw [hP2Eq, hP1Card] at this; exact this
  have hIns12C : (insert b2 (insert b1 P1)).card ≤ R + 2 :=
    (Finset.card_insert_le _ _).trans (Nat.add_le_add_right ((Finset.card_insert_le _ _).trans (by omega)) 1)
  have hP3Eq : P3 = insert b2 (insert b1 P1) := Finset.eq_of_subset_of_card_le hP3Sub (hIns12C.trans hP3GeR2)
  have hP3Card : P3.card = R + 2 := le_antisymm ((Finset.card_le_card hP3Sub).trans hIns12C) hP3GeR2
  set F3 := F2.erase (P3, b3)
  have hF3C : 1 ≤ F3.card := by rw [Finset.card_erase_of_mem h3In2]; omega
  obtain ⟨⟨P4, b4⟩, h4In3, h4Min⟩ := F3.exists_min_image (fun q => q.1.card) (Finset.card_pos.mp (by omega))
  have h4In2 : (P4, b4) ∈ F2 := Finset.mem_of_mem_erase h4In3
  have h4In1 : (P4, b4) ∈ F1 := Finset.mem_of_mem_erase h4In2
  have h4In : (P4, b4) ∈ Fge := Finset.mem_of_mem_erase h4In1
  obtain ⟨hb4B, hP4Er, hSum4, hrP4⟩ := hSpec h4In
  have hb4Ne1 : b4 ≠ b1 := fun h => (Finset.mem_erase.mp h4In1).1 (hSndInj h4In h1In h)
  have hb4Ne2 : b4 ≠ b2 := fun h => (Finset.mem_erase.mp h4In2).1 (hSndInj h4In h2In h)
  have hb4Ne3 : b4 ≠ b3 := fun h => (Finset.mem_erase.mp h4In3).1 (hSndInj h4In h3In h)
  have hP4Sub3 : P4 ⊆ insert b3 P3 := fun z hz => by
    have hzD := Finset.mem_sdiff.mp (hConfine
      ((Finset.erase_subset _ _).trans ((Finset.erase_subset _ _).trans (Finset.erase_subset _ _))) h4In3 h4Min hz)
    by_cases hzb3 : z = b3
    · exact hzb3 ▸ Finset.mem_insert_self _ _
    · rw [hP3Eq]; by_cases hzb2 : z = b2
      · exact hzb2 ▸ Finset.mem_insert_of_mem (Finset.mem_insert_self _ _)
      · by_cases hzb1 : z = b1
        · exact hzb1 ▸ Finset.mem_insert_of_mem (Finset.mem_insert_of_mem (Finset.mem_insert_self _ _))
        · refine Finset.mem_insert_of_mem (Finset.mem_insert_of_mem (Finset.mem_insert_of_mem
            (hP1Eq ▸ Finset.mem_sdiff.mpr ⟨hzD.1, fun hzS => ?_⟩)))
          rcases Finset.mem_image.mp hzS with ⟨⟨Q, z'⟩, hQIn, rfl⟩
          exact hzD.2 (Finset.mem_image.mpr ⟨(Q, z'),
            Finset.mem_erase.mpr ⟨fun h => hzb3 (congrArg Prod.snd h),
            Finset.mem_erase.mpr ⟨fun h => hzb2 (congrArg Prod.snd h),
            Finset.mem_erase.mpr ⟨fun h => hzb1 (congrArg Prod.snd h), hQIn⟩⟩⟩, rfl⟩)
  have hb3NotP4 : b3 ∉ P4 := fun hb3P4 => by
    have := L4_hit_step_universal hValid h0 hb4B hb3B hP4Er hP3Er (hSum4.trans hSum3.symm) hb3P4
    have := (Finset.card_le_card hP4Sub3).trans (Finset.card_insert_le b3 P3); omega
  have hP4SubP3 : P4 ⊆ P3 := fun z hz =>
    (Finset.mem_insert.mp (hP4Sub3 hz)).resolve_left (fun h => hb3NotP4 (h ▸ hz))
  have hP4Hit12 : b1 ∈ P4 ∨ b2 ∈ P4 := by
    by_contra hN
    have hnb1 : b1 ∉ P4 := fun h => hN (Or.inl h)
    have hnb2 : b2 ∉ P4 := fun h => hN (Or.inr h)
    have hSub1 : P4 ⊆ P1 := fun z hz => by
      have hz3 := hP4SubP3 hz; rw [hP3Eq] at hz3
      rcases Finset.mem_insert.mp hz3 with rfl | h1
      · exact False.elim (hnb2 hz)
      · exact (Finset.mem_insert.mp h1).resolve_left (fun h => hnb1 (h ▸ hz))
    have hEq1 : P4 = P1 := Finset.eq_of_subset_of_card_le hSub1 (hP1Card ▸ hrP4)
    have h2b41 : (2 : ZMod N) * (b4 - b1) = 0 := by rw [hEq1] at hSum4; linear_combination hSum4 - hSum1
    exact hb4Ne2 (by linear_combination L3_unique_nonzero_order2 (sub_ne_zero.mpr hb4Ne1) (sub_ne_zero.mpr hb2Ne1) h2b41 h2b12)
  have hP4GeR2 : R + 2 ≤ P4.card := by
    rcases hP4Hit12 with hb1P4 | hb2P4
    · have := L4_hit_step_universal hValid h0 hb4B hb1B hP4Er hP1Er (hSum4.trans hSum1.symm) hb1P4; omega
    · have := L4_hit_step_universal hValid h0 hb4B hb2B hP4Er hP2Er (hSum4.trans hSum2.symm) hb2P4
      rw [hP2Eq, hP1Card] at this; exact this
  have hP4Eq3 : P4 = P3 := Finset.eq_of_subset_of_card_le hP4SubP3 (hP3Card ▸ hP4GeR2)
  have h2b43 : (2 : ZMod N) * (b4 - b3) = 0 := by rw [hP4Eq3] at hSum4; linear_combination hSum4 - hSum3
  have hAntip := L3_unique_nonzero_order2 (sub_ne_zero.mpr hb4Ne3) (sub_ne_zero.mpr hb2Ne1) h2b43 h2b12
  have hPairEq := L2_powerset_inj hValid h0
    (Finset.mem_powerset.mpr (by intro z hz; simp at hz; rcases hz with rfl | rfl <;> assumption))
    (Finset.mem_powerset.mpr (by intro z hz; simp at hz; rcases hz with rfl | rfl <;> assumption))
    (show (∑ x ∈ ({b1, b4} : Finset (ZMod N)), x) = ∑ x ∈ ({b2, b3} : Finset (ZMod N)), x by
      rw [Finset.sum_pair hb4Ne1.symm, Finset.sum_pair hb3Ne2.symm]; linear_combination hAntip)
  have hb1In23 : b1 ∈ ({b2, b3} : Finset (ZMod N)) := hPairEq ▸ (by simp)
  simp [hb2Ne1.symm, hb3Ne1.symm] at hb1In23

end SubfiberFilterEngine

section SubfiberConservationMaster

lemma L6_exists_involution_free_shift_ge3 {N n : ℕ} [NeZero N] {A : Finset (ZMod N)}
    (hValid : ValidFonSet N n A) (hn3 : 3 ≤ n) :
    ∃ a0 ∈ A, ∀ b ∈ (A.map (translateZeroEmb a0)).erase 0, (2 : ZMod N) * b ≠ 0 := by
  by_contra hAll
  have hEx : ∀ a0 ∈ A, ∃ b ∈ (A.map (translateZeroEmb a0)).erase 0, (2 : ZMod N) * b = 0 := by
    intro a0 ha0; by_contra hNo; exact hAll ⟨a0, ha0, fun b hb h2 => hNo ⟨b, hb, h2⟩⟩
  obtain ⟨x1, hx1A⟩ : A.Nonempty := Finset.card_pos.mp (by rw [hValid.1]; omega)
  obtain ⟨y0, hy0B, hy02⟩ := hEx x1 hx1A
  have hy0Ne : y0 ≠ 0 := (Finset.mem_erase.mp hy0B).1
  have hClosed : ∀ x ∈ A, x + y0 ∈ A := by
    intro x hxA; obtain ⟨yx, hyxB, hyx2⟩ := hEx x hxA
    have hEqY := L3_unique_nonzero_order2 (Finset.mem_erase.mp hyxB).1 hy0Ne hyx2 hy02
    subst hEqY
    rcases Finset.mem_map.mp (Finset.mem_of_mem_erase hyxB) with ⟨a, haA, haEq⟩
    have ha : a = x + yx := by
      simp only [translateZeroEmb, Function.Embedding.coeFn_mk] at haEq; linear_combination haEq
    exact ha ▸ haA
  set Pair1 : Finset (ZMod N) := {x1, x1 + y0}
  obtain ⟨x2, hx2Diff⟩ : (A \ Pair1).Nonempty := by
    apply Finset.card_pos.mp
    have hLe := Finset.card_sdiff_add_card_inter A Pair1
    have hInt : (A ∩ Pair1).card ≤ 2 :=
      (Finset.card_le_card Finset.inter_subset_right).trans Finset.card_le_two
    rw [hValid.1] at hLe; omega
  rcases Finset.mem_sdiff.mp hx2Diff with ⟨hx2A, hx2Not1⟩
  have hx2Ne1 : x2 ≠ x1 := fun h => hx2Not1 (by simp [Pair1, h])
  have hx2Ne1Y : x2 ≠ x1 + y0 := fun h => hx2Not1 (by simp [Pair1, h])
  have hx1YNe2Y : x1 + y0 ≠ x2 + y0 := fun h => hx2Ne1 (add_right_cancel h).symm
  set W_del : Finset (ZMod N) := {x1 + y0, x2 + y0}
  have hWSubA : W_del ⊆ A := fun z hz => by
    simp [W_del] at hz; rcases hz with rfl | rfl; exact hClosed x1 hx1A; exact hClosed x2 hx2A
  have hWCard2 : W_del.card = 2 := Finset.card_pair hx1YNe2Y
  let M : Multiset (ZMod N) := x1 ::ₘ x2 ::ₘ (A \ W_del).val
  have hSuppM : ∀ z ∈ M, z ∈ A := fun z hz => by
    simp only [M, Multiset.mem_cons, Finset.mem_val] at hz
    rcases hz with rfl | rfl | hzR; exact hx1A; exact hx2A; exact (Finset.mem_sdiff.mp hzR).1
  have hCardM : M.card = n := by
    have hSp : (A \ W_del).card + W_del.card = n := by
      rw [← Finset.card_union_of_disjoint Finset.disjoint_sdiff.symm,
          Finset.sdiff_union_of_subset hWSubA, hValid.1]
    simp only [M, Multiset.card_cons, ← Finset.card_def]; omega
  have hSumM : M.sum = ∑ z ∈ A, z := by
    have hSp : (∑ z ∈ A, z) = (∑ z ∈ W_del, z) + ∑ z ∈ A \ W_del, z := by
      conv_lhs => rw [← Finset.sdiff_union_of_subset hWSubA]
      rw [Finset.sum_union Finset.disjoint_sdiff.symm, add_comm]
    rw [hSp, Finset.sum_pair hx1YNe2Y]
    simp only [M, Multiset.sum_cons, L1_finset_val_sum]
    calc x1 + (x2 + ∑ z ∈ A \ W_del, z)
        = (x1 + x2 + (2 : ZMod N) * y0) + ∑ z ∈ A \ W_del, z := by rw [hy02]; ring
      _ = ((x1 + y0) + (x2 + y0)) + ∑ z ∈ A \ W_del, z := by ring
  have hMA : M = A.val := hValid.2 M hSuppM hCardM hSumM
  have hx1NotW : x1 ∉ W_del := by
    simp only [W_del, Finset.mem_insert, Finset.mem_singleton, not_or]
    refine ⟨fun h => hy0Ne (add_left_cancel ((add_zero x1).trans h)).symm, fun h => ?_⟩
    have : x1 + y0 = x2 + (2 : ZMod N) * y0 := by linear_combination h
    rw [hy02, add_zero] at this; exact hx2Ne1Y this.symm
  have hCnt1 : Multiset.count x1 A.val = 1 := Multiset.count_eq_one_of_mem A.nodup hx1A
  have hCnt2 : 2 ≤ Multiset.count x1 M := by
    have hPos : 1 ≤ Multiset.count x1 (A \ W_del).val :=
      Multiset.count_pos.mpr (Finset.mem_def.mp (Finset.mem_sdiff.mpr ⟨hx1A, hx1NotW⟩))
    simp only [M, Multiset.count_cons_self, Multiset.count_cons]; omega
  rw [hMA, hCnt1] at hCnt2; omega

lemma L6_sitjar_s_cap {N n : ℕ} {A : Finset (ZMod N)}
    (hValid : ValidFonSet N n A) (h0 : (0 : ZMod N) ∈ A)
    (hNoOrder2 : ∀ b ∈ A.erase 0, (2 : ZMod N) * b ≠ 0)
    (W : Finset (ZMod N)) (hWB : W ⊆ A.erase 0) :
    let B := A.erase 0
    let AllPairs := B.biUnion (fun b => ((B.erase b).powerset).image (fun P => (P, b)))
    (AllPairs.filter (fun pb => (∑ x ∈ pb.1, x) + (2 : ZMod N) * pb.2 = ∑ x ∈ W, x)).card ≤
      (B \ W).card - 1 := by
  intro B AllPairs
  set FW := AllPairs.filter (fun pb => (∑ x ∈ pb.1, x) + (2 : ZMod N) * pb.2 = ∑ x ∈ W, x)
  have hSndInj : Set.InjOn Prod.snd (↑FW : Set (Finset (ZMod N) × ZMod N)) := by
    intro ⟨P1, b1⟩ h1 ⟨P2, b2⟩ h2 hB; dsimp only at hB; subst hB
    rcases Finset.mem_biUnion.mp (Finset.mem_filter.mp h1).1 with ⟨_, _, i1⟩
    rcases Finset.mem_image.mp i1 with ⟨Q1, hQ1, e1⟩
    rcases Finset.mem_biUnion.mp (Finset.mem_filter.mp h2).1 with ⟨_, _, i2⟩
    rcases Finset.mem_image.mp i2 with ⟨Q2, hQ2, e2⟩
    rcases Prod.mk.inj e1 with ⟨rfl, _⟩; rcases Prod.mk.inj e2 with ⟨rfl, _⟩
    have hEq := L2_powerset_inj hValid h0
      (Finset.mem_powerset.mpr ((Finset.mem_powerset.mp hQ1).trans (Finset.erase_subset _ B)))
      (Finset.mem_powerset.mpr ((Finset.mem_powerset.mp hQ2).trans (Finset.erase_subset _ B)))
      (by linear_combination (Finset.mem_filter.mp h1).2 - (Finset.mem_filter.mp h2).2)
    exact Prod.ext hEq rfl
  have hSndSub : FW.image Prod.snd ⊆ B \ W := fun b hb => by
    rcases Finset.mem_image.mp hb with ⟨⟨P, b'⟩, hIn, rfl⟩
    rcases Finset.mem_biUnion.mp (Finset.mem_filter.mp hIn).1 with ⟨b0, hb0, im⟩
    rcases Finset.mem_image.mp im with ⟨Q, hQ, pe⟩; rcases Prod.mk.inj pe with ⟨rfl, rfl⟩
    exact Finset.mem_sdiff.mpr ⟨hb0,
      (L4_no_2b_eq_subset_sum hValid h0 hb0 (Finset.mem_powerset.mp hQ) hWB (Finset.mem_filter.mp hIn).2).1⟩
  by_cases hE : FW = ∅
  · rw [hE, Finset.card_empty]; exact Nat.zero_le _
  · have hStrict : FW.image Prod.snd ⊂ B \ W := by
      refine Finset.ssubset_iff_subset_ne.mpr ⟨hSndSub, fun hEqAll => ?_⟩
      obtain ⟨⟨P1, b1⟩, h1In, h1Min⟩ :=
        FW.exists_min_image (fun q => q.1.card) (Finset.nonempty_iff_ne_empty.mpr hE)
      rcases Finset.mem_biUnion.mp (Finset.mem_filter.mp h1In).1 with ⟨_, hb1B, im1⟩
      rcases Finset.mem_image.mp im1 with ⟨Q1, hQ1, e1⟩; rcases Prod.mk.inj e1 with ⟨rfl, rfl⟩
      have hQ1Er := Finset.mem_powerset.mp hQ1
      have hSum1 := (Finset.mem_filter.mp h1In).2
      obtain ⟨_, hWLe⟩ := L4_no_2b_eq_subset_sum hValid h0 hb1B hQ1Er hWB hSum1
      have hQ1SubW : Q1 ⊆ W := fun z hz => by
        by_contra hzNW
        have hzImg : z ∈ FW.image Prod.snd :=
          hEqAll.symm ▸ Finset.mem_sdiff.mpr ⟨(Finset.erase_subset _ B) (hQ1Er hz), hzNW⟩
        rcases Finset.mem_image.mp hzImg with ⟨⟨P2, z'⟩, h2In, ez⟩; dsimp only at ez; subst ez
        rcases Finset.mem_biUnion.mp (Finset.mem_filter.mp h2In).1 with ⟨_, hzB, im2⟩
        rcases Finset.mem_image.mp im2 with ⟨Q2, hQ2, e2⟩; rcases Prod.mk.inj e2 with ⟨rfl, rfl⟩
        have hJ := L4_hit_step_universal hValid h0 hb1B hzB hQ1Er (Finset.mem_powerset.mp hQ2)
          (hSum1.trans (Finset.mem_filter.mp h2In).2.symm) hz
        have hLe : Q1.card ≤ Q2.card := h1Min (Q2, _) h2In
        omega
      rw [Finset.eq_of_subset_of_card_le hQ1SubW hWLe] at hSum1
      exact hNoOrder2 _ hb1B (by linear_combination hSum1)
    have hLt := Finset.card_lt_card hStrict
    rw [Finset.card_image_of_injOn hSndInj] at hLt; omega

lemma L7_powerset_sdiff_sub_one_sum {α : Type*} [DecidableEq α] (B : Finset α) (hm : 1 ≤ B.card) :
    (∑ W ∈ B.powerset, ((B \ W).card - 1)) + (2 ^ B.card - 1) = B.card * 2 ^ (B.card - 1) := by
  have hBij : (∑ W ∈ B.powerset, ((B \ W).card - 1)) = ∑ V ∈ B.powerset, (V.card - 1) :=
    Finset.sum_bij (fun W _ => B \ W) (fun _ _ => Finset.mem_powerset.mpr Finset.sdiff_subset)
      (fun W1 h1 W2 h2 hE => by
        rw [← Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.mp h1), hE,
            Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.mp h2)])
      (fun V hV => ⟨B \ V, Finset.mem_powerset.mpr Finset.sdiff_subset,
        Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.mp hV)⟩) (fun _ _ => rfl)
  rw [hBij]
  have hAdd1 : (∑ V ∈ B.powerset, (V.card - 1)) + (2 ^ B.card - 1) = ∑ V ∈ B.powerset, V.card := by
    have hSp : B.powerset = insert ∅ (B.powerset.erase ∅) :=
      (Finset.insert_erase (Finset.empty_mem_powerset B)).symm
    have hCE : (B.powerset.erase ∅).card = 2 ^ B.card - 1 := by
      rw [Finset.card_erase_of_mem (Finset.empty_mem_powerset B), Finset.card_powerset]
    rw [hSp, Finset.sum_insert (Finset.notMem_erase ∅ _), Finset.sum_insert (Finset.notMem_erase ∅ _)]
    simp only [Finset.card_empty, Nat.zero_sub, zero_add]
    rw [← hCE, ← mul_one (B.powerset.erase ∅).card, ← smul_eq_mul, ← Finset.sum_const, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun V hV => ?_)
    have : 1 ≤ V.card := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr (Finset.mem_erase.mp hV).1)
    omega
  rw [hAdd1]
  have hCompl : (∑ V ∈ B.powerset, V.card) = ∑ V ∈ B.powerset, (B \ V).card :=
    Finset.sum_bij (fun V _ => B \ V) (fun _ _ => Finset.mem_powerset.mpr Finset.sdiff_subset)
      (fun V1 h1 V2 h2 hE => by
        rw [← Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.mp h1), hE,
            Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.mp h2)])
      (fun W hW => ⟨B \ W, Finset.mem_powerset.mpr Finset.sdiff_subset,
        Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.mp hW)⟩)
      (fun V hV => by rw [Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.mp hV)])
  have hDbl : 2 * (∑ V ∈ B.powerset, V.card) = B.card * 2 ^ B.card := by
    rw [show 2 * (∑ V ∈ B.powerset, V.card) =
        (∑ V ∈ B.powerset, V.card) + ∑ V ∈ B.powerset, (B \ V).card by rw [← hCompl]; omega,
        ← Finset.sum_add_distrib]
    have hC : ∀ V ∈ B.powerset, V.card + (B \ V).card = B.card := fun V hV => by
      rw [← Finset.card_union_of_disjoint Finset.disjoint_sdiff,
          Finset.union_sdiff_of_subset (Finset.mem_powerset.mp hV)]
    rw [Finset.sum_congr rfl hC, Finset.sum_const, Finset.card_powerset, smul_eq_mul, mul_comm]
  have hP : 2 ^ B.card = 2 * 2 ^ (B.card - 1) := by
    conv_lhs => rw [← Nat.sub_add_cancel hm, pow_succ, mul_comm]
  rw [hP, ← mul_assoc, mul_comm B.card 2, mul_assoc] at hDbl
  exact Nat.eq_of_mul_eq_mul_left (by decide : 0 < 2) hDbl

/-- Master Sub-Fiber Filter & Full-`W` Conservation Theorem (`R + 5 ≤ n`, ALL Even & Odd `N`):
    Collapses ALL `(R - j)` RHS layer weights to `1` while adding `∑ k < R, (R - k) * C(m, k)` on LHS! -/
theorem subfiber_filter_r_layer_bound
    (N n R : ℕ) [NeZero N] (hR : R + 5 ≤ n) (A : Finset (ZMod N)) (hValid : ValidFonSet N n A) :
    let m := n - 1
    2 ^ m ≤ N ∧
    (2 ^ m - 1) + (∑ k ∈ Finset.range R, (R - k) * m.choose k) ≤
      (m - R - 1) * (N - 2 ^ m) + (∑ j ∈ Finset.range R, m * (m - 1).choose j) := by
  intro m
  obtain ⟨a0, ha0A, hNoOrder2⟩ := L6_exists_involution_free_shift_ge3 hValid (by omega)
  obtain ⟨h0, hVal⟩ := L1_translate_zero hValid ha0A
  set B := (A.map (translateZeroEmb a0)).erase 0
  have hBC : B.card = m := by rw [Finset.card_erase_of_mem h0, hVal.1]
  set S_sums : Finset (ZMod N) := B.powerset.image (fun W => ∑ x ∈ W, x)
  have hSC : S_sums.card = 2 ^ m := by
    rw [Finset.card_image_of_injOn (L2_powerset_inj hVal h0), Finset.card_powerset, hBC]
  have hPowLeN : 2 ^ m ≤ N :=
    hSC ▸ (Finset.card_le_card (Finset.subset_univ S_sums)).trans (by simp [ZMod.card N])
  refine ⟨hPowLeN, ?_⟩
  set U : Finset (ZMod N) := Finset.univ \ S_sums
  have hUC : U.card = N - 2 ^ m := by
    have hC : S_sums.card + U.card = (Finset.univ : Finset (ZMod N)).card := by
      rw [← Finset.card_union_of_disjoint Finset.disjoint_sdiff,
          Finset.union_sdiff_of_subset (Finset.subset_univ S_sums)]
    rw [hSC, Finset.card_univ, ZMod.card N] at hC; omega
  set AllPairs := B.biUnion (fun b => ((B.erase b).powerset).image (fun P => (P, b)))
  let ev : Finset (ZMod N) × ZMod N → ZMod N := fun pb => (∑ x ∈ pb.1, x) + (2 : ZMod N) * pb.2
  have hPart : ∀ T : Finset (Finset (ZMod N) × ZMod N),
      T.card = (∑ u ∈ S_sums, (T.filter (fun pb => ev pb = u)).card) +
               (∑ u ∈ U,      (T.filter (fun pb => ev pb = u)).card) := fun T => by
    have hOne : ∀ pb ∈ T, (∑ u : ZMod N, if ev pb = u then (1 : ℕ) else 0) = 1 := fun pb _ => by
      rw [← Finset.card_filter]
      have hS : Finset.univ.filter (fun u : ZMod N => ev pb = u) = {ev pb} := by ext; simp [eq_comm]
      rw [hS, Finset.card_singleton]
    have hTot : T.card = ∑ u : ZMod N, (T.filter (fun pb => ev pb = u)).card := by
      calc T.card = ∑ pb ∈ T, ∑ u : ZMod N, (if ev pb = u then (1 : ℕ) else 0) := by
              rw [Finset.sum_congr rfl hOne]; simp
        _ = ∑ u : ZMod N, (T.filter (fun pb => ev pb = u)).card := by
              rw [Finset.sum_comm]; exact Finset.sum_congr rfl (fun _ _ => (Finset.card_filter _ _).symm)
    rw [hTot, ← Finset.union_sdiff_of_subset (Finset.subset_univ S_sums)]
    exact Finset.sum_union Finset.disjoint_sdiff
  have hAllC : AllPairs.card = m * 2 ^ (m - 1) := by
    rw [Finset.card_biUnion]
    · have hE : ∀ b ∈ B, (((B.erase b).powerset).image (fun P => (P, b))).card = 2 ^ (m - 1) := fun b hb => by
        rw [Finset.card_image_of_injective _ (fun _ _ h => (Prod.mk.inj h).1),
            Finset.card_powerset, Finset.card_erase_of_mem hb, hBC]
      rw [Finset.sum_congr rfl hE, Finset.sum_const, hBC, smul_eq_mul]
    · intro b1 _ b2 _ hne; simp only [Function.onFun]; rw [Finset.disjoint_left]; intro _ a b
      rcases Finset.mem_image.mp a with ⟨_, _, ea⟩; rcases Finset.mem_image.mp b with ⟨_, _, eb⟩
      exact hne ((Prod.mk.inj ea).2.trans (Prod.mk.inj eb).2.symm)
  set PltR := AllPairs.filter (fun pb => pb.1.card < R)
  have hPltRC : PltR.card = ∑ j ∈ Finset.range R, m * (m - 1).choose j := by
    have hU : PltR = (Finset.range R).biUnion (fun j => AllPairs.filter (fun pb => pb.1.card = j)) := by
      ext pb; simp only [PltR, Finset.mem_filter, Finset.mem_biUnion, Finset.mem_range]
      exact ⟨fun ⟨hA, hLt⟩ => ⟨pb.1.card, hLt, hA, rfl⟩, fun ⟨j, hj, hA, hE⟩ => ⟨hA, hE ▸ hj⟩⟩
    rw [hU, Finset.card_biUnion]
    · refine Finset.sum_congr rfl (fun j _ => ?_)
      have hEq : AllPairs.filter (fun pb => pb.1.card = j) =
          B.biUnion (fun b => ((B.erase b).powersetCard j).image (fun P => (P, b))) := by
        ext ⟨P, b⟩; simp only [AllPairs, Finset.mem_filter, Finset.mem_biUnion,
          Finset.mem_image, Finset.mem_powerset, Finset.mem_powersetCard]
        exact ⟨fun ⟨⟨b0, hb0, Q, hQ, e⟩, hC⟩ => by rcases Prod.mk.inj e with ⟨rfl, rfl⟩; exact ⟨b0, hb0, Q, ⟨hQ, hC⟩, rfl⟩,
               fun ⟨b0, hb0, Q, ⟨hQ, hC⟩, e⟩ => by rcases Prod.mk.inj e with ⟨rfl, rfl⟩; exact ⟨⟨b0, hb0, Q, hQ, rfl⟩, hC⟩⟩
      rw [hEq, Finset.card_biUnion]
      · have hE : ∀ b ∈ B, (((B.erase b).powersetCard j).image (fun P => (P, b))).card = (m - 1).choose j :=
          fun b hb => by
            rw [Finset.card_image_of_injective _ (fun _ _ h => (Prod.mk.inj h).1),
                Finset.card_powersetCard, Finset.card_erase_of_mem hb, hBC]
        rw [Finset.sum_congr rfl hE, Finset.sum_const, hBC, smul_eq_mul]
      · intro b1 _ b2 _ hne; simp only [Function.onFun]; rw [Finset.disjoint_left]; intro _ a b
        rcases Finset.mem_image.mp a with ⟨_, _, ea⟩; rcases Finset.mem_image.mp b with ⟨_, _, eb⟩
        exact hne ((Prod.mk.inj ea).2.trans (Prod.mk.inj eb).2.symm)
    · intro j1 _ j2 _ hne; simp only [Function.onFun]; rw [Finset.disjoint_left]; intro pb h1 h2
      exact hne ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
  have hSplitFy : ∀ y : ZMod N,
      (AllPairs.filter (fun pb => ev pb = y)).card ≤
      (m - R - 1) + (PltR.filter (fun pb => ev pb = y)).card := fun y => by
    have hSub : AllPairs.filter (fun pb => ev pb = y) ⊆
        (PltR.filter (fun pb => ev pb = y)) ∪
        (AllPairs.filter (fun pb => ev pb = y ∧ R ≤ pb.1.card)) := fun pb hIn => by
      rcases Finset.mem_filter.mp hIn with ⟨hA, hE⟩
      rcases Nat.lt_or_ge pb.1.card R with hLt | hGe
      · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨hA, hLt⟩, hE⟩)
      · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨hA, hE, hGe⟩)
    have hC1 := (Finset.card_le_card hSub).trans (Finset.card_union_le _ _)
    have hC2 := L5_subfiber_filter_cap hVal h0 y R (by rw [hBC]; dsimp only [m]; omega)
    change (AllPairs.filter (fun pb => ev pb = y ∧ R ≤ pb.1.card)).card ≤ B.card - R - 1 at hC2
    rw [hBC] at hC2; omega
  have hTightW : ∀ W ∈ B.powerset,
      (AllPairs.filter (fun pb => ev pb = ∑ x ∈ W, x)).card + (if W.card < R then R - W.card else 0) ≤
      ((B \ W).card - 1) + (PltR.filter (fun pb => ev pb = ∑ x ∈ W, x)).card := fun W hWP => by
    have hWB := Finset.mem_powerset.mp hWP
    by_cases hLt : W.card < R
    · simp only [hLt, ↓reduceIte]
      have hBWC : (B \ W).card = m - W.card := by
        have := Finset.card_sdiff_add_card_inter B W
        rw [Finset.inter_eq_right.mpr hWB, hBC] at this; omega
      have hSp := hSplitFy (∑ x ∈ W, x); dsimp only [m] at *; omega
    · simp only [hLt, ↓reduceIte, add_zero]
      have hS := L6_sitjar_s_cap hVal h0 hNoOrder2 W hWB
      change (AllPairs.filter (fun pb => ev pb = ∑ x ∈ W, x)).card ≤ (B \ W).card - 1 at hS
      omega
  have hBonusSum : (∑ W ∈ B.powerset, (if W.card < R then R - W.card else 0)) =
      ∑ k ∈ Finset.range R, (R - k) * m.choose k := by
    rw [← Finset.sum_filter]
    have hEq : B.powerset.filter (fun W => W.card < R) =
        (Finset.range R).biUnion (fun k => B.powersetCard k) := by
      ext W; simp only [Finset.mem_filter, Finset.mem_powerset, Finset.mem_biUnion,
        Finset.mem_range, Finset.mem_powersetCard]
      exact ⟨fun ⟨hW, hLt⟩ => ⟨W.card, hLt, hW, rfl⟩, fun ⟨k, hk, hW, hC⟩ => ⟨hW, hC ▸ hk⟩⟩
    rw [hEq, Finset.sum_biUnion]
    · refine Finset.sum_congr rfl (fun k _ => ?_)
      have hC : ∀ W ∈ B.powersetCard k, R - W.card = R - k :=
        fun W hW => by rw [(Finset.mem_powersetCard.mp hW).2]
      rw [Finset.sum_congr rfl hC, Finset.sum_const, Finset.card_powersetCard, hBC, smul_eq_mul, mul_comm]
    · intro k1 _ k2 _ hne; simp only [Function.onFun]; rw [Finset.disjoint_left]; intro W h1 h2
      exact hne ((Finset.mem_powersetCard.mp h1).2.symm.trans (Finset.mem_powersetCard.mp h2).2)
  have hLHS_S : (∑ u ∈ S_sums, (AllPairs.filter (fun pb => ev pb = u)).card) +
      (∑ k ∈ Finset.range R, (R - k) * m.choose k) ≤
      (∑ W ∈ B.powerset, ((B \ W).card - 1)) + ∑ u ∈ S_sums, (PltR.filter (fun pb => ev pb = u)).card := by
    rw [Finset.sum_image (L2_powerset_inj hVal h0), Finset.sum_image (L2_powerset_inj hVal h0),
        ← hBonusSum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum hTightW
  have hRHS_U : (∑ u ∈ U, (AllPairs.filter (fun pb => ev pb = u)).card) ≤
      (m - R - 1) * (N - 2 ^ m) + ∑ u ∈ U, (PltR.filter (fun pb => ev pb = u)).card := by
    have hPt := Finset.sum_le_sum (fun u (_ : u ∈ U) => hSplitFy u)
    rw [Finset.sum_add_distrib, Finset.sum_const, hUC, smul_eq_mul, mul_comm (N - 2 ^ m)] at hPt
    exact hPt
  have hBin := L7_powerset_sdiff_sub_one_sum B (by rw [hBC]; dsimp only [m]; omega)
  have hPA := hPart AllPairs; have hPP := hPart PltR
  rw [hBC] at hBin; rw [hAllC] at hPA; rw [hPltRC] at hPP
  omega

end SubfiberConservationMaster

/-- 1. `N_min(11) >= 1,158` (Analytically kills `N = 1,157 = 13 × 89` at `0.0s`!): -/
theorem subfiber_conservation_n11_ge_1158
    (N : ℕ) [NeZero N] (A : Finset (ZMod N)) (hValid : ValidFonSet N 11 A) : 1158 ≤ N := by
  obtain ⟨hP, hI⟩ := subfiber_filter_r_layer_bound N 11 2 (by decide) A hValid
  rw [show (∑ k ∈ Finset.range 2, (2 - k) * (10 : ℕ).choose k) = 12 by decide,
      show (∑ j ∈ Finset.range 2, 10 * (9 : ℕ).choose j) = 100 by decide] at hI
  norm_num at hP hI; omega

/-- 2. `N_min(12) >= 2,291` (ALL even & odd `N`, `+56` beyond Sitjar `2,235`!): -/
theorem subfiber_conservation_n12_ge_2291
    (N : ℕ) [NeZero N] (A : Finset (ZMod N)) (hValid : ValidFonSet N 12 A) : 2291 ≤ N := by
  obtain ⟨hP, hI⟩ := subfiber_filter_r_layer_bound N 12 2 (by decide) A hValid
  rw [show (∑ k ∈ Finset.range 2, (2 - k) * (11 : ℕ).choose k) = 13 by decide,
      show (∑ j ∈ Finset.range 2, 11 * (10 : ℕ).choose j) = 121 by decide] at hI
  norm_num at hP hI; omega

/-- 3. `N_min(13) >= 4,537` (`+99` beyond Sitjar `4,438`!): -/
theorem subfiber_conservation_n13_ge_4537
    (N : ℕ) [NeZero N] (A : Finset (ZMod N)) (hValid : ValidFonSet N 13 A) : 4537 ≤ N := by
  obtain ⟨hP, hI⟩ := subfiber_filter_r_layer_bound N 13 2 (by decide) A hValid
  rw [show (∑ k ∈ Finset.range 2, (2 - k) * (12 : ℕ).choose k) = 14 by decide,
      show (∑ j ∈ Finset.range 2, 12 * (11 : ℕ).choose j) = 144 by decide] at hI
  norm_num at hP hI; omega

/-- 4. `N_min(15) >= 17,906` (`R = 3`, `+351` beyond Sitjar `17,555`, `+31` beyond `#56`!): -/
theorem subfiber_conservation_n15_ge_17906
    (N : ℕ) [NeZero N] (A : Finset (ZMod N)) (hValid : ValidFonSet N 15 A) : 17906 ≤ N := by
  obtain ⟨hP, hI⟩ := subfiber_filter_r_layer_bound N 15 3 (by decide) A hValid
  rw [show (∑ k ∈ Finset.range 3, (3 - k) * (14 : ℕ).choose k) = 122 by decide,
      show (∑ j ∈ Finset.range 3, 14 * (13 : ℕ).choose j) = 1288 by decide] at hI
  norm_num at hP hI; omega

/-- 5. `N_min(20) >= 560,495` (`R = 4`, `+8,612` beyond Sitjar `551,883`, `+357` beyond `#56`!): -/
theorem subfiber_conservation_n20_ge_560495
    (N : ℕ) [NeZero N] (A : Finset (ZMod N)) (hValid : ValidFonSet N 20 A) : 560495 ≤ N := by
  obtain ⟨hP, hI⟩ := subfiber_filter_r_layer_bound N 20 4 (by decide) A hValid
  rw [show (∑ k ∈ Finset.range 4, (4 - k) * (19 : ℕ).choose k) = 1372 by decide,
      show (∑ j ∈ Finset.range 4, 19 * (18 : ℕ).choose j) = 18772 by decide] at hI
  norm_num at hP hI; omega

/-- 6. `N_min(24) >= 8,870,512` (`R = 5`, `+117,181` beyond Sitjar `8,753,331`, `+3,582` beyond `#56`!): -/
theorem subfiber_conservation_n24_ge_8870512
    (N : ℕ) [NeZero N] (A : Finset (ZMod N)) (hValid : ValidFonSet N 24 A) : 8870512 ≤ N := by
  obtain ⟨hP, hI⟩ := subfiber_filter_r_layer_bound N 24 5 (by decide) A hValid
  rw [show (∑ k ∈ Finset.range 5, (5 - k) * (23 : ℕ).choose k) = 13253 by decide,
      show (∑ j ∈ Finset.range 5, 23 * (22 : ℕ).choose j) = 209507 by decide] at hI
  norm_num at hP hI; omega

/-- Computable 126-partition checker for `ValidFonSet 40 5 {0, 1, 3, 10, 21}`. -/
def checkCounts40_5 : Bool :=
  (List.range 6).all (fun c1 =>
    (List.range (6 - c1)).all (fun c2 =>
      (List.range (6 - c1 - c2)).all (fun c3 =>
        (List.range (6 - c1 - c2 - c3)).all (fun c4 =>
          let c0 := 5 - c1 - c2 - c3 - c4
          decide ((c1 • (1 : ZMod 40) + c2 • (3 : ZMod 40) + c3 • (10 : ZMod 40) + c4 • (21 : ZMod 40) = 35) →
            (c0 = 1 ∧ c1 = 1 ∧ c2 = 1 ∧ c3 = 1 ∧ c4 = 1))))))

/-- Genuine Non-Degenerate Threshold-Sharpness Mutant (`M57`):
    On `ValidFonSet 40 5 {0, 1, 3, 10, 21}` (`m = 4, R = 1`, `126` multiset partitions checked in-kernel!),
    relaxing `L5_subfiber_filter_cap`'s threshold `R + 4 ≤ B.card` by `1` to `R + 3 ≤ B.card` FAILS at `y = 5`
    (`({3}, 1)`, `({3}, 21)`, and `({1, 3, 21}, 10)` give `3 > 2 = B.card - R - 1` pairs)! -/
theorem mutant_M57_subfiber_cap_threshold_r_plus_4_sharp :
    ∃ (A : Finset (ZMod 40)) (y : ZMod 40) (R : ℕ),
      ValidFonSet 40 5 A ∧ (0 : ZMod 40) ∈ A ∧ R + 3 ≤ (A.erase 0).card ∧
      ¬ (((A.erase 0).biUnion (fun b => (((A.erase 0).erase b).powerset).image (fun P => (P, b)))).filter
          (fun pb => (∑ x ∈ pb.1, x) + (2 : ZMod 40) * pb.2 = y ∧ R ≤ pb.1.card)).card ≤
          (A.erase 0).card - R - 1 := by
  let A5 : Finset (ZMod 40) := {0, 1, 3, 10, 21}
  have hChk : checkCounts40_5 = true := by decide
  refine ⟨A5, 5, 1, ⟨by decide, ?_⟩, by decide, by decide, ?_⟩
  · intro M hSupp hMC hMS
    set c0 := M.count 0; set c1 := M.count 1; set c2 := M.count 3
    set c3 := M.count 10; set c4 := M.count 21
    have hDecomp : M = Multiset.replicate c0 0 + Multiset.replicate c1 1 +
        Multiset.replicate c2 3 + Multiset.replicate c3 10 + Multiset.replicate c4 21 := by
      have ne01 : (1 : ZMod 40) ≠ 0 := by decide
      have ne03 : (3 : ZMod 40) ≠ 0 := by decide
      have ne0a : (10 : ZMod 40) ≠ 0 := by decide
      have ne0b : (21 : ZMod 40) ≠ 0 := by decide
      have ne13 : (3 : ZMod 40) ≠ 1 := by decide
      have ne1a : (10 : ZMod 40) ≠ 1 := by decide
      have ne1b : (21 : ZMod 40) ≠ 1 := by decide
      have ne3a : (10 : ZMod 40) ≠ 3 := by decide
      have ne3b : (21 : ZMod 40) ≠ 3 := by decide
      have neab : (21 : ZMod 40) ≠ 10 := by decide
      refine Multiset.ext.mpr (fun z => ?_)
      by_cases h0 : z = 0; · subst h0; simp [c0, Multiset.count_replicate, ne01, ne03, ne0a, ne0b]
      by_cases h1 : z = 1; · subst h1; simp [c1, Multiset.count_replicate, ne01.symm, ne13, ne1a, ne1b]
      by_cases h2 : z = 3; · subst h2; simp [c2, Multiset.count_replicate, ne03.symm, ne13.symm, ne3a, ne3b]
      by_cases h3 : z = 10; · subst h3; simp [c3, Multiset.count_replicate, ne0a.symm, ne1a.symm, ne3a.symm, neab]
      by_cases h4 : z = 21; · subst h4; simp [c4, Multiset.count_replicate, ne0b.symm, ne1b.symm, ne3b.symm, neab.symm]
      have hzNotM : z ∉ M := fun hz => by
        have hzA := hSupp z hz; simp [A5, h0, h1, h2, h3, h4] at hzA
      rw [Multiset.count_eq_zero.mpr hzNotM]
      simp [Multiset.count_replicate, Ne.symm h0, Ne.symm h1, Ne.symm h2, Ne.symm h3, Ne.symm h4]
    have hCard5 : c0 + c1 + c2 + c3 + c4 = 5 := by
      have := congrArg Multiset.card hDecomp; simpa [hMC] using this.symm
    have hSum35 : c1 • (1 : ZMod 40) + c2 • (3 : ZMod 40) + c3 • (10 : ZMod 40) + c4 • (21 : ZMod 40) = 35 := by
      have hASum : (∑ x ∈ A5, x) = (35 : ZMod 40) := by decide
      have hS := congrArg Multiset.sum hDecomp
      rw [hMS, hASum] at hS; simpa using hS.symm
    have i1 : c1 ∈ List.range 6 := List.mem_range.mpr (by omega)
    have i2 : c2 ∈ List.range (6 - c1) := List.mem_range.mpr (by omega)
    have i3 : c3 ∈ List.range (6 - c1 - c2) := List.mem_range.mpr (by omega)
    have i4 : c4 ∈ List.range (6 - c1 - c2 - c3) := List.mem_range.mpr (by omega)
    have hImp := of_decide_eq_true (List.all_eq_true.mp (List.all_eq_true.mp
      (List.all_eq_true.mp (List.all_eq_true.mp hChk c1 i1) c2 i2) c3 i3) c4 i4)
    obtain ⟨_, hc1, hc2, hc3, hc4⟩ := hImp hSum35
    have hc0 : c0 = 1 := by omega
    rw [hDecomp, hc0, hc1, hc2, hc3, hc4]
    dsimp only [A5]
    decide
  · dsimp only [A5]; decide

#print axioms subfiber_filter_r_layer_bound
#print axioms subfiber_conservation_n11_ge_1158
#print axioms subfiber_conservation_n12_ge_2291
#print axioms subfiber_conservation_n13_ge_4537
#print axioms subfiber_conservation_n15_ge_17906
#print axioms subfiber_conservation_n20_ge_560495
#print axioms subfiber_conservation_n24_ge_8870512
#print axioms mutant_M57_subfiber_cap_threshold_r_plus_4_sharp
