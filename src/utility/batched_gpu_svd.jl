"""
$(TYPEDEF)

Batched-block SVD designed for fully GPU-resident workflows.

Symmetric `TensorMap`s are block-diagonal in their symmetry sectors, so a
global SVD reduces to one dense SVD per sector. When the per-sector blocks are
small (as in CTMRG with U(1) / SU(2) symmetry, where each sector is at most a
few hundred dimensions), launching one cuSOLVER call per block leaves the
device under-utilised.

`BatchedGPUSVD` groups the blocks by shape, packs each group into a 3-D
`CuArray` and dispatches to cuSOLVER's batched SVD
(`gesvdjBatched` for `m, n ≤ 32`, `gesvdaStridedBatched` otherwise).

The actual GPU calls live in the `PEPSKitCUDAExt` package extension and only
load when `CUDA.jl` has been loaded by the user. The `BatchedGPUSVD` type
itself is plain Julia and can be constructed even without CUDA available, so
that algorithm configurations are portable.

## Fields

$(TYPEDFIELDS)

## Constructors

    BatchedGPUSVD(; kwargs...)

* `cpu_fallback::Bool=true` : if `true`, blocks whose data is not on the GPU
  fall back to LAPACK; if `false`, they error.
* `prefer_jacobi::Bool=true` : when all matrices in a shape group are square
  with `max(m, n) ≤ 32`, use the Jacobi `gesvdjBatched` (faster for tiny
  blocks) instead of `gesvdaStridedBatched`.

## Usage

The recommended way to enable this algorithm is via the `batched_svd=true`
keyword in [`SVDAdjoint`](@ref):

```julia
boundary_alg = (;
    alg = :simultaneous,
    trunc = (; alg = :fixedspace),
    decomposition_alg = (; alg = :sdd, batched_svd = true),
)
```

When the underlying tensor storage lives on the GPU, this routes every
projector SVD through `BatchedGPUSVD`; on the CPU, `batched_svd=true` is a
no-op and the chosen LAPACK algorithm is used instead.
"""
@kwdef struct BatchedGPUSVD
    cpu_fallback::Bool = true
    prefer_jacobi::Bool = true
end

"""
    batched_dense_svd(mats; alg = BatchedGPUSVD()) -> (Us, Ss, Vᴴs)

Batched SVD over a vector of dense matrices. Method bodies are provided by
the `PEPSKitCUDAExt` package extension and only become available once
`CUDA.jl` is loaded.
"""
function batched_dense_svd end

# `_svd_trunc!` for `BatchedGPUSVD` is provided by the `PEPSKitCUDAExt`
# extension. If CUDA is not loaded we still want a useful error message.
function _svd_trunc!(t, alg::BatchedGPUSVD, trunc)
    if alg.cpu_fallback
        return _svd_trunc!(t, LAPACK_DivideAndConquer(), trunc)
    end
    error(
        "`BatchedGPUSVD` requires CUDA. Either `using CUDA` (and put your " *
        "tensor data on the GPU) or set `cpu_fallback=true` to silently fall " *
        "back to LAPACK."
    )
end
