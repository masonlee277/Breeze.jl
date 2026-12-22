#####
##### Per-kernel GPU compile hints
#####

mutable struct KernelCompileHints
    override_p3_always_inline :: Bool
    p3_always_inline :: Bool
    p3_maxregs :: Int
    fastmath :: Bool

    function KernelCompileHints(override_p3_always_inline::Bool, p3_always_inline::Bool, p3_maxregs::Integer, fastmath::Bool)
        (!(p3_maxregs isa Bool) && p3_maxregs >= 0) ||
            throw(ArgumentError("`p3_maxregs` must be `nothing` or a non-negative integer, got $(repr(p3_maxregs))"))
        return new(override_p3_always_inline, p3_always_inline, Int(p3_maxregs), fastmath)
    end
end

"""
$(Utils.TYPEDSIGNATURES_WITH_DEFAULTS)

Per-kernel GPU compile hints for Breeze: bitwise-preserving `p3_always_inline` (`nothing`,
`true`, or `false`) and `p3_maxregs` (`nothing`/`0` uncapped or positive `Int`) for P3,
and opt-in non-bitwise `fastmath` (`false` by default, `Float32` grids only) for P3,
auxiliary thermodynamics, tridiagonal column sweeps, and sedimentation kernels.

```jldoctest
using Breeze
Breeze.KernelCompileHints()

# output
Breeze.KernelCompileHints(false, false, 0, false)
```
"""
function KernelCompileHints(; p3_always_inline=nothing, p3_maxregs=nothing, fastmath=false)
    return KernelCompileHints(p3_always_inline !== nothing,
                              p3_always_inline === nothing ? false : Bool(p3_always_inline),
                              p3_maxregs === nothing ? 0 : p3_maxregs,
                              Bool(fastmath))
end

const kernel_compile_hints = KernelCompileHints()

function parse_optional_bool_env(name::String)
    raw = get(ENV, name, "")
    value = strip(lowercase(raw))
    isempty(value) && return nothing
    value in ("1", "true", "yes") && return true
    value in ("0", "false", "no") && return false
    throw(ArgumentError("Environment variable $name must be a boolean, got $(repr(raw))"))
end

const TRIDIAG_CODEGEN = Ref{Union{Nothing, Symbol}}(nothing)
const P3_CODEGEN = Ref{Union{Nothing, Symbol}}(nothing)

tridiag_codegen() = TRIDIAG_CODEGEN[]
p3_codegen() = P3_CODEGEN[]

function parse_optional_codegen_env(name::String)
    raw = strip(lowercase(get(ENV, name, "")))
    isempty(raw) && return nothing
    mode = Symbol(raw)
    mode in (:nvptx, :nvvm, :llvmgpu) ||
        throw(ArgumentError("Environment variable $name must be nvptx, nvvm, or llvmgpu, got $(repr(raw))"))
    return mode
end

function tridiag_codegen!(mode::Union{Nothing, Symbol})
    (isnothing(mode) || mode in (:nvptx, :nvvm, :llvmgpu)) ||
        throw(ArgumentError("`tridiag_codegen` must be nothing, :nvptx, :nvvm, or :llvmgpu, got $(repr(mode))"))
    TRIDIAG_CODEGEN[] = mode
    return mode
end

function p3_codegen!(mode::Union{Nothing, Symbol})
    (isnothing(mode) || mode in (:nvptx, :nvvm, :llvmgpu)) ||
        throw(ArgumentError("`p3_codegen` must be nothing, :nvptx, :nvvm, or :llvmgpu, got $(repr(mode))"))
    P3_CODEGEN[] = mode
    return mode
end

const HAS_WITH_KERNEL_HINTS_CODEGEN = hasmethod(Oceananigans.Utils.with_kernel_hints, Tuple{Any}, (:codegen,))

@inline function apply_codegen_hint(backend, codegen)
    if HAS_WITH_KERNEL_HINTS_CODEGEN && !isnothing(codegen)
        return Oceananigans.Utils.with_kernel_hints(backend; codegen)
    end
    return backend
end

function load_kernel_compile_hints_from_env!(hints::KernelCompileHints = kernel_compile_hints)
    raw_maxregs = strip(get(ENV, "BREEZE_P3_MAXREGS", ""))
    parsed = KernelCompileHints(
        p3_always_inline = parse_optional_bool_env("BREEZE_P3_ALWAYS_INLINE"),
        p3_maxregs = isempty(raw_maxregs) ? nothing : parse(Int, raw_maxregs),
        fastmath = something(parse_optional_bool_env("BREEZE_FASTMATH"), false),
    )
    hints.override_p3_always_inline, hints.p3_always_inline, hints.p3_maxregs, hints.fastmath =
        parsed.override_p3_always_inline, parsed.p3_always_inline, parsed.p3_maxregs, parsed.fastmath
    tridiag_codegen!(parse_optional_codegen_env("BREEZE_TRIDIAG_CODEGEN"))
    p3_codegen!(parse_optional_codegen_env("BREEZE_P3_CODEGEN"))
    return hints
end

const VerticalTridiagonalKernels = Union{
    typeof(AtmosphereModels._solve_density_weighted_tridiagonal_z!),
    typeof(CompressibleEquations._solve_density_weighted_columns_in_place_z!),
    typeof(CompressibleEquations._solve_tridiagonal_columns_in_place_z!),
    typeof(CompressibleEquations._build_and_solve_implicit_advection_predictors!),
    typeof(CompressibleEquations._solve_vertical_momentum_and_recover!),
}

const Float32FastMathKernels = Union{
    typeof(AtmosphereModels._compute_auxiliary_thermodynamic_variables!),
    typeof(AtmosphereModels._add_sedimentation_tendency!),
    typeof(AtmosphereModels._implicit_sedimentation_step!),
    VerticalTridiagonalKernels,
    typeof(Microphysics.PredictedParticleProperties._p3_warm_tendencies_kernel!),
    typeof(Microphysics.PredictedParticleProperties._p3_warm_tendencies_compact_kernel!),
    typeof(Microphysics.PredictedParticleProperties._p3_warm_tendencies_sparse_warp_kernel!),
}

const P3HeavyKernels = Union{
    typeof(Microphysics.PredictedParticleProperties._p3_add_tendencies_kernel!),
    typeof(Microphysics.PredictedParticleProperties._p3_ice_tendencies_kernel!),
    typeof(Microphysics.PredictedParticleProperties._p3_ice_tendencies_compacted_kernel!),
    typeof(Microphysics.PredictedParticleProperties._p3_ice_tendencies_sparse_warp_kernel!),
}

@inline function Oceananigans.Utils.kernel_backend(arch, grid, ::P3HeavyKernels)
    backend = Oceananigans.Architectures.device(arch)
    override_inline = kernel_compile_hints.override_p3_always_inline
    maxregs = kernel_compile_hints.p3_maxregs
    use_fastmath = kernel_compile_hints.fastmath && eltype(grid) === Float32
    codegen = P3_CODEGEN[]
    (!override_inline && maxregs == 0 && !use_fastmath && isnothing(codegen)) && return backend
    override_inline && (backend = Oceananigans.Utils.with_kernel_hints(backend; always_inline=kernel_compile_hints.p3_always_inline))
    use_fastmath    && (backend = Oceananigans.Utils.with_kernel_hints(backend; fastmath=true))
    maxregs > 0     && (backend = Oceananigans.Utils.with_kernel_hints(backend; maxregs))
    return apply_codegen_hint(backend, codegen)
end

@inline function Oceananigans.Utils.kernel_backend(arch, grid, ::VerticalTridiagonalKernels)
    backend = Oceananigans.Architectures.device(arch)
    use_fastmath = kernel_compile_hints.fastmath && eltype(grid) === Float32
    use_fastmath && (backend = Oceananigans.Utils.with_kernel_hints(backend; fastmath=true))
    return apply_codegen_hint(backend, TRIDIAG_CODEGEN[])
end

@inline function Oceananigans.Utils.kernel_backend(arch, grid, ::Float32FastMathKernels)
    backend = Oceananigans.Architectures.device(arch)
    return (kernel_compile_hints.fastmath && eltype(grid) === Float32) ? Oceananigans.Utils.with_kernel_hints(backend; fastmath=true) : backend
end
