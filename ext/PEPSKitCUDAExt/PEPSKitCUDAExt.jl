module PEPSKitCUDAExt

using PEPSKit
using PEPSKit: BatchedGPUSVD, _svd_trunc!
using TensorKit
using TensorKit: SectorDict, similarstoragetype, DiagonalTensorMap,
                 blocks, block, blocksectors, scalartype, spacetype,
                 codomain, domain
using MatrixAlgebraKit
using MatrixAlgebraKit: TruncationStrategy, NoTruncation, truncate,
                        truncation_error, diagview, LAPACK_DivideAndConquer,
                        svd_trunc!
using LinearAlgebra
using CUDA
using CUDA.CUSOLVER: gesvdj!, gesvda!


# -----------------------------------------------------------------------------
# Pure batched SVD over a `Vector{Matrix}`-like collection of dense blocks.
#
# `mats` may be CPU or GPU matrices; the implementation moves data to the GPU,
# groups by shape, dispatches to cuSOLVER batched SVD, and returns the result
# matrices on the device that produced the input (CPU input → CPU output,
# CuArray input → GPU output) so that the caller does not pay for a redundant
# round trip in a fully-GPU pipeline.
# -----------------------------------------------------------------------------

const _Mat{T} = Union{Matrix{T}, AnyCuMatrix{T}}

_isgpu(::AnyCuMatrix) = true
_isgpu(::AbstractMatrix)   = false

function _stage_on_device(mats::Vector{<:AbstractMatrix{T}}, idxs) where {T}
    m, n = size(mats[idxs[1]])
    A = CuArray{T}(undef, m, n, length(idxs))
    for (b, i) in enumerate(idxs)
        copyto!(view(A, :, :, b), mats[i])
    end
    return A
end

function _scatter_back!(out::Vector{<:AbstractMatrix{T}}, U::CuArray, idxs;
                        gpu_input::Bool) where {T}
    if gpu_input
        for (b, i) in enumerate(idxs)
            out[i] = collect(view(U, :, :, b))   # keep on device? -> use copy
        end
    else
        Uh = Array(U)
        for (b, i) in enumerate(idxs)
            out[i] = Uh[:, :, b]
        end
    end
    return out
end

"""
    batched_dense_svd(mats; alg = BatchedGPUSVD())

Run a batched SVD on every matrix in `mats`. Matrices are grouped by shape,
each group is packed into a 3-D `CuArray`, and cuSOLVER's batched SVD is
called once per shape.

If the input matrices are already `CuMatrix`es, the outputs are returned as
`CuMatrix`es as well — host↔device traffic is avoided.
"""
function PEPSKit.batched_dense_svd(mats::Vector{<:AbstractMatrix{T}};
                                   alg::BatchedGPUSVD = BatchedGPUSVD()) where {T}
    n_b = length(mats)
    Us  = Vector{AbstractMatrix{T}}(undef, n_b)
    Ss  = Vector{Vector{real(T)}}(undef, n_b)
    Vᴴs = Vector{AbstractMatrix{T}}(undef, n_b)

    gpu_input = !isempty(mats) && _isgpu(mats[1])

    groups = Dict{Tuple{Int,Int},Vector{Int}}()
    for (i, A) in enumerate(mats)
        push!(get!(() -> Int[], groups, size(A)), i)
    end

    for ((m, n), idxs) in groups
        k = min(m, n)

        # stage shape group on the device
        A = if gpu_input
            A_d = CuArray{T}(undef, m, n, length(idxs))
            for (b, i) in enumerate(idxs)
                copyto!(view(A_d, :, :, b), mats[i])
            end
            A_d
        else
            _stage_on_device(mats, idxs)
        end

        # dispatch
        U, S, V = if alg.prefer_jacobi && m == n && max(m, n) <= 32
            gesvdj!('V', A)
        elseif m >= n
            gesvda!('V', A; rank = k)
        else
            # gesvdaStridedBatched needs m >= n: SVD A' instead
            At = CuArray(permutedims(conj.(Array(A)), (2, 1, 3)))
            X, S′, Y = gesvda!('V', At; rank = k)
            # A = Y S′ X' so:
            #   Us  ← Y  (m × k)
            #   Ss  ← S′
            #   Vᴴs ← X' (k × n)
            (Y, S′, X)
        end

        # scatter — Vᴴs[i] = adjoint of right singular vectors
        for (b, i) in enumerate(idxs)
            Ub = view(U, :, m == n && max(m, n) <= 32 && alg.prefer_jacobi ? (1:k) : (:), b)
            Vb = view(V, :, m == n && max(m, n) <= 32 && alg.prefer_jacobi ? (1:k) : (:), b)
            if gpu_input
                Us[i]  = CuArray(Ub)
                Vᴴs[i] = adjoint(CuArray(Vb))
                Ss[i]  = Array(view(S, :, b))   # singular values are tiny → keep on host
            else
                Us[i]  = Array(Ub)
                Vᴴs[i] = adjoint(Array(Vb))
                Ss[i]  = Array(view(S, :, b))
            end
        end
    end

    return Us, Ss, Vᴴs
end


# -----------------------------------------------------------------------------
# `_svd_trunc!` impl that fits the existing `SVDAdjoint` plumbing.
# -----------------------------------------------------------------------------

function _block_storage_is_gpu(t::AbstractTensorMap)
    sectors = blocksectors(t)
    isempty(sectors) && return false
    return _isgpu(block(t, first(sectors)))
end

function PEPSKit._svd_trunc!(t::TensorMap, alg::BatchedGPUSVD,
                             trunc::TruncationStrategy)
    if !_block_storage_is_gpu(t)
        # CPU storage → no batching benefit; fall back to LAPACK SDD if requested.
        alg.cpu_fallback || error(
            "BatchedGPUSVD called on CPU storage with cpu_fallback=false")
        return PEPSKit._svd_trunc!(t, LAPACK_DivideAndConquer(), trunc)
    end

    sectors  = collect(blocksectors(t))
    blockmat = [block(t, c) for c in sectors]
    Us, Ss, Vᴴs = PEPSKit.batched_dense_svd(blockmat; alg)

    T  = scalartype(t)
    Tr = real(T)
    S  = spacetype(t)
    dims = SectorDict{eltype(sectors), Int}()
    for (c, s) in zip(sectors, Ss); dims[c] = length(s); end
    W = S(dims)

    Utm  = similar(t, codomain(t) ← W)
    Σtm  = DiagonalTensorMap{Tr, S, similarstoragetype(t, Tr)}(undef, W)
    Vᴴtm = similar(t, W ← domain(t))

    for (c, U_c, S_c, Vᴴ_c) in zip(sectors, Us, Ss, Vᴴs)
        copy!(block(Utm,  c), U_c)
        copy!(block(Σtm,  c), Diagonal(S_c))
        copy!(block(Vᴴtm, c), Vᴴ_c)
    end

    # Apply truncation post-hoc (cheap because per-block).
    if trunc isa NoTruncation
        info = (;
            truncation_error = zero(Tr),
            condition_number = cond(Σtm),
            U_full = Utm, S_full = Σtm, V_full = Vᴴtm,
            truncation_indices = nothing,
        )
        return Utm, Σtm, Vᴴtm, info
    else
        (Ũ, S̃, Ṽ⁺), ind = truncate(MatrixAlgebraKit.svd_trunc!,
                                    (Utm, Σtm, Vᴴtm), trunc)
        terr = truncation_error(diagview(Σtm), ind)
        info = (;
            truncation_error = terr,
            condition_number = cond(Σtm),
            U_full = Utm, S_full = Σtm, V_full = Vᴴtm,
            truncation_indices = ind,
        )
        return Ũ, S̃, Ṽ⁺, info
    end
end

end # module
