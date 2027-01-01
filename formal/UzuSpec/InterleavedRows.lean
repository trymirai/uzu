/-!
# Interleaved-row W4 weight layout

Model of `InterleavedRowsLayout` (`matmul/layout/interleaved_rows_layout.h`) and of the in-place
relayout kernel `PrepareInterleavedRows`. The relayout overwrites the only copy of the weights, so a
mistake here silently corrupts a model. Proved: the two index maps are inverse on a strip, and the
kernel's threads cover every word of it.
-/
namespace UzuSpec.InterleavedRows

/-- `row_major_word_in_strip`: where the word stored at `index` comes from. -/
def source (rowWords index : Nat) : Nat :=
  (index % 32 % 4 * 8 + index % 32 / 4) * rowWords + index / 32

/-- `word_index` restricted to one strip: where word `word` of row `row` is stored. -/
def dest (row word : Nat) : Nat := word * 32 + row % 8 * 4 + row / 8 % 4

/-- The source of a stored word, written as (row, word). -/
def sourceRow (index : Nat) : Nat := index % 32 % 4 * 8 + index % 32 / 4

theorem sourceRow_lt (index : Nat) : sourceRow index < 32 := by unfold sourceRow; omega

/-- Reading back what the kernel stored finds the same word. -/
theorem dest_source (index : Nat) : dest (sourceRow index) (index / 32) = index := by
  have key : ∀ s < 32, (s % 4 * 8 + s / 4) % 8 * 4 + (s % 4 * 8 + s / 4) / 8 % 4 = s := by decide
  have := key (index % 32) (by omega)
  unfold dest sourceRow
  omega

/-- The relayout puts word `word` of row `row` where the GEMM looks for it. -/
theorem source_dest {row word rowWords : Nat} (hr : row < 32) :
    source rowWords (dest row word) = row * rowWords + word := by
  have key : ∀ r < 32, (r % 8 * 4 + r / 8 % 4) % 4 * 8 + (r % 8 * 4 + r / 8 % 4) / 4 = r := by decide
  have h0 : dest row word % 32 = row % 8 * 4 + row / 8 % 4 := by unfold dest; omega
  have h1 : dest row word % 32 % 4 * 8 + dest row word % 32 / 4 = row := by rw [h0]; exact key row hr
  have h2 : dest row word / 32 = word := by unfold dest; omega
  simp only [source, h1, h2]

theorem dest_lt {row word rowWords : Nat} (hw : word < rowWords) : dest row word < 32 * rowWords := by
  unfold dest; omega

theorem source_lt {index rowWords : Nat} (h : index < 32 * rowWords) :
    source rowWords index < 32 * rowWords := by
  have hr := sourceRow_lt index
  have hw : index / 32 < rowWords := by omega
  have : (sourceRow index + 1) * rowWords ≤ 32 * rowWords := Nat.mul_le_mul_right _ hr
  rw [Nat.add_mul] at this
  simp only [source]
  unfold sourceRow at this
  omega

/-- No word of a strip is lost or duplicated. -/
theorem source_injective {i j rowWords : Nat} (hi : i < 32 * rowWords) (hj : j < 32 * rowWords)
    (h : source rowWords i = source rowWords j) : i = j := by
  have hwi : i / 32 < rowWords := by omega
  have hwj : j / 32 < rowWords := by omega
  have hpos : 0 < rowWords := by omega
  have hmod := congrArg (· % rowWords) h
  have hdiv := congrArg (· / rowWords) h
  simp only [source, Nat.mul_comm _ rowWords, Nat.mul_add_mod, Nat.mod_eq_of_lt hwi,
    Nat.mod_eq_of_lt hwj] at hmod
  simp only [source, Nat.mul_comm _ rowWords, Nat.mul_add_div hpos, Nat.div_eq_of_lt hwi,
    Nat.div_eq_of_lt hwj] at hdiv
  omega

/-- `words_per_thread`: registers each of the 1024 threads needs, rounded up to a compiled variant. -/
def variant (rowWords : Nat) : Option Nat :=
  [16, 48, 96].find? (fun v => (32 * rowWords + 1023) / 1024 ≤ v)

/-- Each word of the strip is carried by exactly the thread and slot the kernel loops over. -/
theorem covered {rowWords v index : Nat} (hv : variant rowWords = some v) (h : index < 32 * rowWords) :
    index % 1024 < 1024 ∧ index / 1024 < v ∧ index / 1024 * 1024 + index % 1024 = index := by
  have := List.find?_some hv
  simp at this
  omega

end UzuSpec.InterleavedRows
