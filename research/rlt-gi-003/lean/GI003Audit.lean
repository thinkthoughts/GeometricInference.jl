/- Axiom audit for GI003.lean: lean -o GI003.olean GI003.lean; LEAN_PATH=.:$(lean --print-libdir) lean GI003Audit.lean -/
import GI003
open GI003
#print axioms capped_step_nonneg
#print axioms capped_step_nonpos
#print axioms capped_step_invariant
#print axioms trajectory_bound
#print axioms stays_inside
#print axioms mahalanobis_component_identity
#print axioms mahalanobis_component_bound
#print axioms mode_stable
#print axioms local_stability_iff
#print axioms mean_modes_wider
#print axioms doubling_horizon
