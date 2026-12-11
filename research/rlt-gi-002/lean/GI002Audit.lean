/- Axiom audit for GI002.lean. Run: lean --root=. GI002Audit.lean (after `lean -o GI002.olean GI002.lean`) -/
import GI002
open GI002
#print axioms strangEuler_expand
#print axioms strangEuler_z2_defect
#print axioms strangEuler_defect_zero_iff
#print axioms strangEuler_defect_neg
#print axioms lieEuler_expand
#print axioms lieEuler_z2_defect
#print axioms strangRK2_expand
#print axioms pow_sub_pow_eq
#print axioms global_from_local
#print axioms ula_stationary_factor
#print axioms ula_bias_numerator
#print axioms bw_linear_amp
#print axioms euler_mean_amp
#print axioms strangEuler_boundary
