/-
  FRSD.lean — machine-checked lemmas for the factorial-inspired recursive SAT
  decomposition (FRSD-HSC) investigation.

  Checked with plain Lean 4 (no Mathlib, no `sorry`, no extra axioms, no
  `native_decide`).  Compile with:   lean lean/FRSD.lean
-/

namespace FRSD

/-! ## 1. Syntax and semantics of CNF -/

/-- A literal: a variable index and a polarity (`pos = true` is the positive literal). -/
structure Lit where
  var : Nat
  pos : Bool
deriving DecidableEq, Repr

abbrev Assignment := Nat → Bool
abbrev Clause := List Lit
abbrev CNF := List Clause

def Lit.neg (l : Lit) : Lit := ⟨l.var, !l.pos⟩

/-- Truth value of a literal. -/
def Lit.eval (σ : Assignment) (l : Lit) : Bool := σ l.var == l.pos

def Clause.eval (σ : Assignment) (c : Clause) : Bool := c.any (Lit.eval σ)
def CNF.eval (σ : Assignment) (f : CNF) : Bool := f.all (Clause.eval σ)

def Satisfiable (f : CNF) : Prop := ∃ σ : Assignment, CNF.eval σ f = true

theorem Lit.eval_neg (σ : Assignment) (l : Lit) : l.neg.eval σ = !(l.eval σ) := by
  cases l with
  | mk v p => cases p <;> cases h : σ v <;> simp [Lit.neg, Lit.eval, h]

theorem Clause.eval_true_iff (σ : Assignment) (c : Clause) :
    c.eval σ = true ↔ ∃ l, l ∈ c ∧ l.eval σ = true := by
  simp [Clause.eval, List.any_eq_true]

theorem CNF.eval_true_iff (σ : Assignment) (f : CNF) :
    f.eval σ = true ↔ ∀ c, c ∈ f → c.eval σ = true := by
  simp [CNF.eval, List.all_eq_true]

/-! ## 2. The elementary identities of the hypothesis -/

/-- §7 of the brief: two interacting 3-clauses collapse to one 2-clause. -/
theorem factor_identity (x a b : Bool) : ((x || a || b) && (!x || a || b)) = (a || b) := by
  cases x <;> cases a <;> cases b <;> rfl

/-- The three implication readings of `a ∨ b ∨ c` are the same constraint. -/
theorem clause_as_implications (a b c : Bool) :
    ((a || b || c) = true ↔ ((!a && !b) = true → c = true)) ∧
    ((a || b || c) = true ↔ ((!a && !c) = true → b = true)) ∧
    ((a || b || c) = true ↔ ((!b && !c) = true → a = true)) := by
  cases a <;> cases b <;> cases c <;> simp

/-- Obstacle A: the definition `m ↔ ¬a ∧ ¬b` needs a three-literal clause. -/
theorem aux_definition_cnf (m a b : Bool) :
    (m = (!a && !b)) ↔ ((!m || !a) && (!m || !b) && (a || b || m)) = true := by
  cases m <;> cases a <;> cases b <;> simp

/-- Obstacle C: eliminating `x` from `(x ∨ A) ∧ (¬x ∨ B)` gives exactly `A ∨ B`. -/
theorem eliminate_var (A B : Bool) :
    (∃ x : Bool, ((x || A) && (!x || B)) = true) ↔ (A || B) = true := by
  constructor
  · rintro ⟨x, h⟩
    cases x <;> cases A <;> cases B <;> simp at h ⊢
  · intro h
    refine ⟨!A, ?_⟩
    cases A <;> cases B <;> simp at h ⊢

/-- k-SAT → (k−1)-SAT splitting step (the part of the factorial chain that works). -/
theorem split_wide_clause (a b c d : Bool) :
    (∃ x : Bool, ((a || b || x) && (!x || c || d)) = true) ↔ (a || b || c || d) = true := by
  constructor
  · rintro ⟨x, h⟩
    cases x <;> cases a <;> cases b <;> cases c <;> cases d <;> simp at h ⊢
  · intro h
    refine ⟨!(a || b), ?_⟩
    cases a <;> cases b <;> cases c <;> cases d <;> simp at h ⊢

/-- Indirect complement through an implication: `(l ∨ A) ∧ (¬l' ∨ A) ∧ (l → l')` entails `A`. -/
theorem implication_factor (l l' A : Bool)
    (h1 : (l || A) = true) (h2 : (!l' || A) = true) (h3 : (!l || l') = true) : A = true := by
  cases l <;> cases l' <;> cases A <;> simp at h1 h2 h3 ⊢

/-- One Gaussian-elimination step on parities. -/
theorem xor_eliminate (a b c d : Bool) (r s : Bool) :
    (∃ x : Bool, (xor (xor a b) x = r) ∧ (xor (xor c d) x = s)) ↔
      xor (xor (xor a b) c) d = xor r s := by
  constructor
  · rintro ⟨x, h1, h2⟩
    cases x <;> cases a <;> cases b <;> cases c <;> cases d <;> cases r <;> cases s <;> simp at h1 h2 ⊢
  · intro h
    refine ⟨xor (xor a b) r, ?_, ?_⟩ <;>
      cases a <;> cases b <;> cases c <;> cases d <;> cases r <;> cases s <;> simp at h ⊢

/-- "Exactly one of three" is an affine constraint AND a 2-CNF: two tractable blocks
whose conjunction is the NP-complete language 1-in-3-SAT. -/
theorem one_in_three_split (a b c : Bool) :
    ((a && !b && !c) || (!a && b && !c) || (!a && !b && c)) =
      ((xor (xor a b) c) && (!a || !b) && (!a || !c) && (!b || !c)) := by
  cases a <;> cases b <;> cases c <;> rfl

/-! ## 3. Resolution: soundness, and why width 2 is closed but width 3 is not -/

/-- Resolvent of `c` and `d` on the literal `l` (`l` removed from `c`, `¬l` from `d`). -/
def resolve (c d : Clause) (l : Lit) : Clause :=
  c.filter (fun m => m != l) ++ d.filter (fun m => m != l.neg)

theorem resolve_sound (σ : Assignment) (c d : Clause) (l : Lit)
    (hc : c.eval σ = true) (hd : d.eval σ = true) : (resolve c d l).eval σ = true := by
  rw [Clause.eval_true_iff] at hc hd ⊢
  obtain ⟨m, hm, hmv⟩ := hc
  obtain ⟨k, hk, hkv⟩ := hd
  cases hl : l.eval σ with
  | true =>
    -- `¬l` is false, so the true literal `k` of `d` survives
    refine ⟨k, ?_, hkv⟩
    have hne : k ≠ l.neg := by
      intro h
      rw [h, Lit.eval_neg, hl] at hkv
      simp at hkv
    simp [resolve, List.mem_filter, hk, hne]
  | false =>
    refine ⟨m, ?_, hmv⟩
    have hne : m ≠ l := by
      intro h
      rw [h, hl] at hmv
      simp at hmv
    simp [resolve, List.mem_filter, hm, hne]

/-- Width closure of 2-SAT, in its sharp form: if the resolved literals are really
present, the resolvent of two clauses with at most two literals has at most two literals.
(For 3-clauses the same bound is 4: that is Obstacle C.) -/
theorem resolvent_width (c d : Clause) (l : Lit) (hl : l ∈ c) (hl' : l.neg ∈ d) :
    ((c.erase l) ++ (d.erase l.neg)).length = c.length + d.length - 2 := by
  have h1 := List.length_erase_of_mem hl
  have h2 := List.length_erase_of_mem hl'
  have h3 : 0 < c.length := List.length_pos_of_mem hl
  have h4 : 0 < d.length := List.length_pos_of_mem hl'
  rw [List.length_append, h1, h2]
  omega

theorem two_sat_width_closed (c d : Clause) (l : Lit) (hl : l ∈ c) (hl' : l.neg ∈ d)
    (hc : c.length ≤ 2) (hd : d.length ≤ 2) : ((c.erase l) ++ (d.erase l.neg)).length ≤ 2 := by
  rw [resolvent_width c d l hl hl']
  omega

/-- A concrete pair of 3-clauses whose resolvent has four literals. -/
example :
    let x : Lit := ⟨0, true⟩
    let c : Clause := [x, ⟨1, true⟩, ⟨2, true⟩]
    let d : Clause := [x.neg, ⟨3, true⟩, ⟨4, true⟩]
    ((c.erase x) ++ (d.erase x.neg)).length = 4 := by decide

/-! ### A verified resolution-refutation checker -/

inductive Step where
  | res (i j : Nat) (l : Lit)

def stepClause (f : CNF) : Step → Option Clause
  | .res i j l =>
    match f[i]?, f[j]? with
    | some c, some d => some (resolve c d l)
    | _, _ => none

/-- Run a list of resolution steps; each step may use any earlier clause. -/
def run (f : CNF) : List Step → CNF
  | [] => f
  | s :: π =>
    match stepClause f s with
    | some c => run (f ++ [c]) π
    | none => run f π

def refutes (f : CNF) (π : List Step) : Bool := (run f π).any (fun c => c.isEmpty)

theorem run_sound (σ : Assignment) : ∀ (π : List Step) (f : CNF),
    f.eval σ = true → (run f π).eval σ = true := by
  intro π
  induction π with
  | nil => intro f h; simpa [run] using h
  | cons s π ih =>
    intro f h
    unfold run
    cases hs : stepClause f s with
    | none => simpa using ih f h
    | some c =>
      simp only
      apply ih
      rw [CNF.eval_true_iff] at h ⊢
      intro c' hc'
      rw [List.mem_append] at hc'
      cases hc' with
      | inl hin => exact h c' hin
      | inr hin =>
        have hcc : c' = c := by simpa using hin
        subst hcc
        cases s with
        | res i j l =>
          simp only [stepClause] at hs
          cases hi : f[i]? with
          | none => simp [hi] at hs
          | some ci =>
            cases hj : f[j]? with
            | none => simp [hi, hj] at hs
            | some cj =>
              simp [hi, hj] at hs
              subst hs
              exact resolve_sound σ ci cj l (h ci (List.getElem?_mem hi)) (h cj (List.getElem?_mem hj))

/-- Soundness of the checker: an accepted refutation certifies unsatisfiability. -/
theorem refutes_sound (f : CNF) (π : List Step) (h : refutes f π = true) : ¬ Satisfiable f := by
  rintro ⟨σ, hσ⟩
  have hrun := run_sound σ π f hσ
  rw [CNF.eval_true_iff] at hrun
  simp only [refutes, List.any_eq_true] at h
  obtain ⟨c, hc, hempty⟩ := h
  have hcnil : c = [] := by simpa using hempty
  have := hrun c hc
  rw [hcnil] at this
  simp [Clause.eval] at this

/-! ## 4. Obstacle D, in full generality: majority closure of 2-CNF -/

def maj (a b c : Bool) : Bool := (a && b) || (a && c) || (b && c)

/-- Coordinate-wise majority of three assignments. -/
def majA (σ₁ σ₂ σ₃ : Assignment) : Assignment := fun v => maj (σ₁ v) (σ₂ v) (σ₃ v)

theorem lit_maj (σ₁ σ₂ σ₃ : Assignment) (l : Lit) :
    l.eval (majA σ₁ σ₂ σ₃) = maj (l.eval σ₁) (l.eval σ₂) (l.eval σ₃) := by
  cases l with
  | mk v p =>
    simp only [Lit.eval, majA]
    cases p <;> cases σ₁ v <;> cases σ₂ v <;> cases σ₃ v <;> rfl

theorem maj_or (a₁ a₂ a₃ b₁ b₂ b₃ : Bool)
    (h₁ : (a₁ || b₁) = true) (h₂ : (a₂ || b₂) = true) (h₃ : (a₃ || b₃) = true) :
    (maj a₁ a₂ a₃ || maj b₁ b₂ b₃) = true := by
  cases a₁ <;> cases a₂ <;> cases a₃ <;> cases b₁ <;> cases b₂ <;> cases b₃ <;> simp [maj] at h₁ h₂ h₃ ⊢

/-- A clause with at most two literals is preserved by majority. -/
theorem clause2_maj (σ₁ σ₂ σ₃ : Assignment) (c : Clause) (hlen : c.length ≤ 2)
    (h₁ : c.eval σ₁ = true) (h₂ : c.eval σ₂ = true) (h₃ : c.eval σ₃ = true) :
    c.eval (majA σ₁ σ₂ σ₃) = true := by
  match c, hlen with
  | [], _ => simp [Clause.eval] at h₁
  | [l], _ =>
    simp only [Clause.eval, List.any_cons, List.any_nil, Bool.or_false] at h₁ h₂ h₃ ⊢
    rw [lit_maj, h₁, h₂, h₃]; rfl
  | [l, m], _ =>
    simp only [Clause.eval, List.any_cons, List.any_nil, Bool.or_false] at h₁ h₂ h₃ ⊢
    rw [lit_maj, lit_maj]
    exact maj_or _ _ _ _ _ _ h₁ h₂ h₃
  | _ :: _ :: _ :: _, h => simp at h

def Is2CNF (f : CNF) : Prop := ∀ c, c ∈ f → c.length ≤ 2

/-- **Majority closure.** The models of every 2-CNF are closed under coordinate-wise majority. -/
theorem cnf2_maj (f : CNF) (hf : Is2CNF f) (σ₁ σ₂ σ₃ : Assignment)
    (h₁ : f.eval σ₁ = true) (h₂ : f.eval σ₂ = true) (h₃ : f.eval σ₃ = true) :
    f.eval (majA σ₁ σ₂ σ₃) = true := by
  rw [CNF.eval_true_iff] at h₁ h₂ h₃ ⊢
  intro c hc
  exact clause2_maj σ₁ σ₂ σ₃ c (hf c hc) (h₁ c hc) (h₂ c hc) (h₃ c hc)

/-- The three assignments 100, 010, 001 on the variables 0, 1, 2. -/
def e (i : Nat) : Assignment := fun v => v == i

/-- No 2-CNF over the same variables is equivalent to `x₀ ∨ x₁ ∨ x₂`. -/
theorem or3_not_2cnf :
    ¬ ∃ f : CNF, Is2CNF f ∧ ∀ σ : Assignment, f.eval σ = (σ 0 || σ 1 || σ 2) := by
  rintro ⟨f, hf, h⟩
  have h0 : f.eval (e 0) = true := by rw [h]; rfl
  have h1 : f.eval (e 1) = true := by rw [h]; rfl
  have h2 : f.eval (e 2) = true := by rw [h]; rfl
  have hm := cnf2_maj f hf _ _ _ h0 h1 h2
  rw [h] at hm
  exact absurd hm (by decide)

/-- **No local 3→2 gadget, with any number of auxiliary variables.**
There is no 2-CNF `f` (over arbitrarily many extra variables) whose existential
projection onto the variables 0,1,2 is the clause `x₀ ∨ x₁ ∨ x₂`. -/
theorem or3_not_projection_of_2cnf :
    ¬ ∃ f : CNF, Is2CNF f ∧ ∀ σ : Assignment,
        ((σ 0 || σ 1 || σ 2) = true ↔
          ∃ τ : Assignment, τ 0 = σ 0 ∧ τ 1 = σ 1 ∧ τ 2 = σ 2 ∧ f.eval τ = true) := by
  rintro ⟨f, hf, h⟩
  obtain ⟨τ₀, a0, a1, a2, s0⟩ := (h (e 0)).mp rfl
  obtain ⟨τ₁, b0, b1, b2, s1⟩ := (h (e 1)).mp rfl
  obtain ⟨τ₂, c0, c1, c2, s2⟩ := (h (e 2)).mp rfl
  have hm := cnf2_maj f hf τ₀ τ₁ τ₂ s0 s1 s2
  have key := (h (majA τ₀ τ₁ τ₂)).mpr ⟨majA τ₀ τ₁ τ₂, rfl, rfl, rfl, hm⟩
  have z0 : majA τ₀ τ₁ τ₂ 0 = false := by simp [majA, a0, b0, c0, e, maj]
  have z1 : majA τ₀ τ₁ τ₂ 1 = false := by simp [majA, a1, b1, c1, e, maj]
  have z2 : majA τ₀ τ₁ τ₂ 2 = false := by simp [majA, a2, b2, c2, e, maj]
  rw [z0, z1, z2] at key
  exact absurd key (by decide)

/-- **Core of the (3/2)^r lower bound for flat disjunctions of 2-CNFs.**
Let `g` be a 2-CNF (auxiliary variables allowed) all of whose models satisfy the
clause on the block `{b, b+1, b+2}`.  Then `g` cannot have three models that
restrict to 100, 010 and 001 on that block: each piece of a flat cover sees at
most two of the three weight-one patterns of every block. -/
theorem block_two_of_three (g : CNF) (hg : Is2CNF g) (b : Nat)
    (himp : ∀ σ : Assignment, g.eval σ = true → (σ b || σ (b + 1) || σ (b + 2)) = true) :
    ¬ ∃ σ₁ σ₂ σ₃ : Assignment,
        g.eval σ₁ = true ∧ g.eval σ₂ = true ∧ g.eval σ₃ = true ∧
        (σ₁ b = true ∧ σ₁ (b + 1) = false ∧ σ₁ (b + 2) = false) ∧
        (σ₂ b = false ∧ σ₂ (b + 1) = true ∧ σ₂ (b + 2) = false) ∧
        (σ₃ b = false ∧ σ₃ (b + 1) = false ∧ σ₃ (b + 2) = true) := by
  rintro ⟨σ₁, σ₂, σ₃, h₁, h₂, h₃, ⟨p0, p1, p2⟩, ⟨q0, q1, q2⟩, ⟨r0, r1, r2⟩⟩
  have hm := himp _ (cnf2_maj g hg σ₁ σ₂ σ₃ h₁ h₂ h₃)
  simp [majA, maj, p0, p1, p2, q0, q1, q2, r0, r1, r2] at hm

/-- The nine points of `[3]²` (also used as the possible "excluded letter" vectors of a box). -/
def grid : List (Nat × Nat) := [(0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2)]

/-- The box with excluded vector `m` covers `p` iff `p` differs from `m` in every coordinate. -/
def covers (m p : Nat × Nat) : Bool := p.1 != m.1 && p.2 != m.2

/-- Smallest instance of the flat-cover number: two boxes never cover `[3]²`
(so two independent 3-clauses need at least three 2-CNF pieces). -/
theorem kappa_two_ge_three :
    grid.all (fun m₁ => grid.all (fun m₂ => grid.any (fun p => !covers m₁ p && !covers m₂ p))) = true := by
  decide

/-- …and three boxes do: the "diagonal" cover with excluded vectors (0,0), (1,1), (2,2). -/
theorem kappa_two_le_three :
    grid.all (fun p => [(0,0),(1,1),(2,2)].any (fun m => covers m p)) = true := by
  decide

/-! ## 5. Definitions are free: the extension rule is conservative -/

def Clause.mentions (c : Clause) (v : Nat) : Prop := ∃ l, l ∈ c ∧ l.var = v
def CNF.mentions (f : CNF) (v : Nat) : Prop := ∃ c, c ∈ f ∧ c.mentions v

def update (σ : Assignment) (v : Nat) (b : Bool) : Assignment := fun w => if w = v then b else σ w

theorem Clause.eval_update (σ : Assignment) (c : Clause) (v : Nat) (b : Bool)
    (h : ¬ c.mentions v) : c.eval (update σ v b) = c.eval σ := by
  induction c with
  | nil => rfl
  | cons l c ih =>
    have hl : l.var ≠ v := fun hv => h ⟨l, List.mem_cons_self _ _, hv⟩
    have hc : ¬ Clause.mentions c v := fun ⟨m, hm, hv⟩ => h ⟨m, List.mem_cons_of_mem _ hm, hv⟩
    have ih' := ih hc
    simp only [Clause.eval, List.any_cons] at ih' ⊢
    rw [ih']
    simp [Lit.eval, update, hl]

theorem CNF.eval_update (σ : Assignment) (f : CNF) (v : Nat) (b : Bool)
    (h : ¬ f.mentions v) : f.eval (update σ v b) = f.eval σ := by
  induction f with
  | nil => rfl
  | cons c f ih =>
    have hc : ¬ c.mentions v := fun hm => h ⟨c, List.mem_cons_self _ _, hm⟩
    have hf : ¬ CNF.mentions f v := fun ⟨d, hd, hm⟩ => h ⟨d, List.mem_cons_of_mem _ hd, hm⟩
    have ih' := ih hf
    simp only [CNF.eval, List.all_cons] at ih' ⊢
    rw [ih', Clause.eval_update σ c v b hc]

/-- CNF of the definition `q ↔ p ∨ (a ∧ b)` (the shape used in Cook's pigeonhole proof). -/
def defClauses (q p a b : Nat) : CNF :=
  [ [⟨q, true⟩, ⟨p, false⟩],
    [⟨q, true⟩, ⟨a, false⟩, ⟨b, false⟩],
    [⟨q, false⟩, ⟨p, true⟩, ⟨a, true⟩],
    [⟨q, false⟩, ⟨p, true⟩, ⟨b, true⟩] ]

/-- **Extension rule.** Adding the definition of a fresh variable never changes
satisfiability.  (This is why a vocabulary of new names is "free".) -/
theorem extension_conservative (f : CNF) (q p a b : Nat)
    (hfresh : ¬ f.mentions q) (hp : p ≠ q) (ha : a ≠ q) (hb : b ≠ q) :
    Satisfiable (f ++ defClauses q p a b) ↔ Satisfiable f := by
  constructor
  · rintro ⟨σ, h⟩
    refine ⟨σ, ?_⟩
    rw [CNF.eval_true_iff] at h ⊢
    intro c hc
    exact h c (List.mem_append_left _ hc)
  · rintro ⟨σ, h⟩
    refine ⟨update σ q (σ p || (σ a && σ b)), ?_⟩
    have hf := CNF.eval_update σ f q (σ p || (σ a && σ b)) hfresh
    have hall : ∀ g₁ g₂ : CNF, CNF.eval (update σ q (σ p || (σ a && σ b))) (g₁ ++ g₂) =
        (CNF.eval (update σ q (σ p || (σ a && σ b))) g₁ && CNF.eval (update σ q (σ p || (σ a && σ b))) g₂) := by
      intro g₁ g₂; simp [CNF.eval, List.all_append]
    rw [hall, hf, h]
    simp only [defClauses, CNF.eval, Clause.eval, List.all_cons, List.all_nil, List.any_cons, List.any_nil,
      Lit.eval, update, Bool.true_and, Bool.and_true, Bool.or_false, if_true, hp, ha, hb, if_false]
    cases σ p <;> cases σ a <;> cases σ b <;> rfl

/-! ## 5b. Factorisation: variable-disjoint factors are solved independently -/

theorem Clause.eval_congr (σ τ : Assignment) (c : Clause)
    (h : ∀ l, l ∈ c → σ l.var = τ l.var) : c.eval σ = c.eval τ := by
  induction c with
  | nil => rfl
  | cons l c ih =>
    have hl := h l (List.mem_cons_self _ _)
    have ih' := ih (fun m hm => h m (List.mem_cons_of_mem _ hm))
    simp only [Clause.eval, List.any_cons] at ih' ⊢
    rw [ih']
    simp [Lit.eval, hl]

theorem CNF.eval_congr (σ τ : Assignment) (f : CNF)
    (h : ∀ c, c ∈ f → ∀ l, l ∈ c → σ l.var = τ l.var) : f.eval σ = f.eval τ := by
  induction f with
  | nil => rfl
  | cons c f ih =>
    have hc := Clause.eval_congr σ τ c (h c (List.mem_cons_self _ _))
    have ih' := ih (fun d hd => h d (List.mem_cons_of_mem _ hd))
    simp only [CNF.eval, List.all_cons] at ih' ⊢
    rw [ih', hc]

/-- **Independent factors.** If `f` and `g` share no variable, then `f ∧ g` is
satisfiable iff both are: `r` independent factors cost `r` sub-problems, not `2^r`
branches.  (The formal version of "keep the product factorised".) -/
theorem independent_components (f g : CNF)
    (hdisj : ∀ v, ¬ (f.mentions v ∧ g.mentions v)) :
    Satisfiable (f ++ g) ↔ Satisfiable f ∧ Satisfiable g := by
  constructor
  · rintro ⟨σ, h⟩
    rw [CNF.eval_true_iff] at h
    exact ⟨⟨σ, (CNF.eval_true_iff σ f).mpr (fun c hc => h c (List.mem_append_left _ hc))⟩,
           ⟨σ, (CNF.eval_true_iff σ g).mpr (fun c hc => h c (List.mem_append_right _ hc))⟩⟩
  · rintro ⟨⟨σf, hf⟩, ⟨σg, hg⟩⟩
    classical
    let σ : Assignment := fun v => if f.mentions v then σf v else σg v
    refine ⟨σ, ?_⟩
    have h1 : f.eval σ = f.eval σf := by
      apply CNF.eval_congr
      intro c hc l hl
      have hm : f.mentions l.var := ⟨c, hc, l, hl, rfl⟩
      simp [σ, hm]
    have h2 : g.eval σ = g.eval σg := by
      apply CNF.eval_congr
      intro c hc l hl
      have hm : g.mentions l.var := ⟨c, hc, l, hl, rfl⟩
      have hn : ¬ f.mentions l.var := fun hfm => hdisj l.var ⟨hfm, hm⟩
      simp [σ, hn]
    have happ : CNF.eval σ (f ++ g) = (CNF.eval σ f && CNF.eval σ g) := by
      simp [CNF.eval, List.all_append]
    rw [happ, h1, h2, hf, hg]
    rfl

/-- Base case "Horn after unit propagation": a formula in which every clause contains a
negative literal is satisfied by the all-false assignment. -/
theorem all_false_satisfies (f : CNF) (h : ∀ c, c ∈ f → ∃ l, l ∈ c ∧ l.pos = false) :
    f.eval (fun _ => false) = true := by
  rw [CNF.eval_true_iff]
  intro c hc
  obtain ⟨l, hl, hneg⟩ := h c hc
  rw [Clause.eval_true_iff]
  exact ⟨l, hl, by simp [Lit.eval, hneg]⟩

/-! ## 6. Recurrences: why one recursive call is harmless and two are not -/

/-- Factorial-style recursion: `T(k+1) ≤ T(k) + c` gives a LINEAR number of steps. -/
theorem linear_recurrence (T : Nat → Nat) (c : Nat)
    (h : ∀ k, T (k + 1) ≤ T k + c) : ∀ k, T k ≤ T 0 + k * c := by
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
    have := h k
    rw [Nat.succ_mul]
    omega

/-- Shannon-style recursion: `T(k+1) ≥ 2·T(k)` forces at least `2^k` steps. -/
theorem branching_recurrence (T : Nat → Nat)
    (h0 : 1 ≤ T 0) (h : ∀ k, 2 * T k ≤ T (k + 1)) : ∀ k, 2 ^ k ≤ T k := by
  intro k
  induction k with
  | zero => simpa using h0
  | succ k ih =>
    have := h k
    rw [Nat.pow_succ]
    omega

/-- Obstacle E: multiplying a polynomial factor `n²` across `n` levels gives `n^(2n)`. -/
theorem repeated_polynomial_factor (n : Nat) : (n ^ 2) ^ n = n ^ (2 * n) := by
  rw [← Nat.pow_mul]

/-! ## 7. A worked refutation through the verified checker -/

/-- The four clauses of §6 of the brief, made contradictory by forcing `¬a`, `¬c`:
`(x∨a∨b) (¬x∨a∨b) (y∨¬b∨c) (¬y∨¬b∨c) (¬a) (¬c)` with x=0,a=1,b=2,y=3,c=4. -/
def exampleF : CNF :=
  [ [⟨0, true⟩, ⟨1, true⟩, ⟨2, true⟩],
    [⟨0, false⟩, ⟨1, true⟩, ⟨2, true⟩],
    [⟨3, true⟩, ⟨2, false⟩, ⟨4, true⟩],
    [⟨3, false⟩, ⟨2, false⟩, ⟨4, true⟩],
    [⟨1, false⟩],
    [⟨4, false⟩] ]

/-- Factor out `x`, factor out `y`, then finish with unit resolutions. -/
def examplePi : List Step :=
  [ .res 0 1 ⟨0, true⟩,   -- 6: a ∨ b ∨ a ∨ b
    .res 2 3 ⟨3, true⟩,   -- 7: ¬b ∨ c ∨ ¬b ∨ c
    .res 6 4 ⟨1, true⟩,   -- 8: b ∨ b
    .res 7 5 ⟨4, true⟩,   -- 9: ¬b ∨ ¬b
    .res 8 9 ⟨2, true⟩ ]  -- 10: empty clause

theorem exampleF_unsat : ¬ Satisfiable exampleF :=
  refutes_sound exampleF examplePi (by decide)

end FRSD
