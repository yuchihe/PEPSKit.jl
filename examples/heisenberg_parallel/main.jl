# Heisenberg ground-state optimization with maze-runner block parallelism.
#
# Usage:
#   julia --threads=auto main.jl
#
# The key setting is set_num_block_threads: it enables two things simultaneously:
#   1. parallel foreachblock — charge sectors processed by Julia tasks in parallel
#   2. MKL batched GEMM     — all sector GEMMs submitted in one cblas_?gemm_batch call
#
# Together these give ~3× speedup on mul! (and therefore on CTMRG) for typical
# U(1)-symmetric PEPS at D≥4, χ≥64 on a multi-core machine.
#
# BLAS thread count: set to 1 so that each Julia task gets uncontested BLAS access.
# The batched GEMM call handles cross-sector parallelism at the MKL level instead.

using TensorKit, PEPSKit, LinearAlgebra, Random, Printf

# ─── Threading setup ─────────────────────────────────────────────────────────
nthreads = Threads.nthreads()
BLAS.set_num_threads(1)              # one BLAS thread per Julia task; MKL batch handles the rest
set_num_block_threads(nthreads)      # parallel foreachblock + batched GEMM

@printf("Julia threads : %d\n", nthreads)
@printf("BLAS threads  : %d\n", BLAS.get_num_threads())
@printf("Block threads : %d\n", get_num_block_threads())
println()

# ─── Physical model ──────────────────────────────────────────────────────────
# Sublattice-rotated Heisenberg model: single-site unit cell, no sign problem.
Random.seed!(42)
H = heisenberg_XYZ(InfiniteSquare(); Jx=-1, Jy=1, Jz=-1)

# ─── Simulation parameters ───────────────────────────────────────────────────
Dbond = 4     # PEPS bond dimension
χenv  = 32    # environment (corner/edge) dimension

boundary_alg = (;
    tol     = 1e-9,
    maxiter = 100,
    trunc   = (; alg = :fixedspace),
)

optimizer_alg = (;
    alg          = :lbfgs,
    tol          = 1e-4,
    maxiter      = 200,
    lbfgs_memory = 16,
)

reuse_env = true
verbosity = 3

# ─── Initial state ───────────────────────────────────────────────────────────
Vphys = ℂ^2
Vpeps = ℂ^Dbond
Venv  = ℂ^χenv

peps₀ = InfinitePEPS(randn, ComplexF64, Vphys, Vpeps)
env₀  = CTMRGEnv(randn, ComplexF64, peps₀, Venv)

println("Converging initial environment …")
env₀, info = leading_boundary(env₀, peps₀; boundary_alg...)
@printf("  truncation error : %.2e\n\n", info.contraction_metrics.truncation_error)

# ─── Optimization ────────────────────────────────────────────────────────────
println("Starting optimization …")
peps, env, E, info_opt = fixedpoint(
    H, peps₀, env₀; boundary_alg, optimizer_alg, reuse_env, verbosity,
)

@printf("\nFinal energy per site : %.8f\n", E)
@printf("Reference (QMC)       : -0.66944468\n")
@printf("fg evaluations        : %d\n", info_opt.fg_evaluations)

# ─── Observables ─────────────────────────────────────────────────────────────
σz = TensorMap([1.0 0.0; 0.0 -1.0], ℂ^2, ℂ^2)
M  = LocalOperator(fill(ℂ^2, 1, 1), (CartesianIndex(1,1),) => σz)
mz = expectation_value(peps, M, env)
@printf("⟨σz⟩ = %.6f\n", real(mz))

ξ_h, ξ_v, _, _ = correlation_length(peps, env)
@printf("Correlation lengths  ξ_h=%.4f  ξ_v=%.4f\n", ξ_h[1,1], ξ_v[1,1])
