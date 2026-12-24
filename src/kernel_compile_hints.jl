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

function load_kernel_compile_hints_from_env!(hints::KernelCompileHints = kernel_compile_hints)
    raw_maxregs = strip(get(ENV, "BREEZE_P3_MAXREGS", ""))
    parsed = KernelCompileHints(
        p3_always_inline = parse_optional_bool_env("BREEZE_P3_ALWAYS_INLINE"),
        p3_maxregs = isempty(raw_maxregs) ? nothing : parse(Int, raw_maxregs),
        fastmath = something(parse_optional_bool_env("BREEZE_FASTMATH"), false),
    )
    hints.override_p3_always_inline, hints.p3_always_inline, hints.p3_maxregs, hints.fastmath =
        parsed.override_p3_always_inline, parsed.p3_always_inline, parsed.p3_maxregs, parsed.fastmath
    return hints
end

const VerticalTridiagonalKernels = Union{
    typeof(AtmosphereModels._solve_density_weighted_tridiagonal_z!),
    typeof(CompressibleEquations._solve_density_weighted_columns_in_place_z!),
    typeof(CompressibleEquations._solve_tridiagonal_columns_in_place_z!),
    typeof(CompressibleEquations._build_and_solve_implicit_advection_predictors!),
    typeof(CompressibleEquations._solve_vertical_momentum!),
    typeof(CompressibleEquations._solve_vertical_momentum_and_recover!),
    typeof(CompressibleEquations._predict_and_solve_in_one_march!),
}

const Float32FastMathKernels = Union{
    typeof(AtmosphereModels._compute_auxiliary_thermodynamic_variables!),
    typeof(AtmosphereModels._add_sedimentation_tendency!),
    typeof(AtmosphereModels._visit_falling_levels!),
    typeof(AtmosphereModels._implicit_sedimentation_step!),
    typeof(AtmosphereModels._implicit_sedimentation_in_parts!),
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

const AcousticStageKernels = Union{
    typeof(CompressibleEquations._compute_linearization_basic_state!),
    typeof(CompressibleEquations._initialize_stage_perturbations!),
    typeof(CompressibleEquations._initialize_stage_perturbations_no_rewind!),
}

# Options for the compiler. `Oceananigans.Utils.approximate_math!` chooses the accuracy of the divisions and functions in `math_hints`.
@inline kernel_hints(::Union{Float32FastMathKernels, AcousticStageKernels}) = Oceananigans.Utils.math_hints()
@inline kernel_hints(::P3HeavyKernels) = (; Oceananigans.Utils.math_hints()..., cold_outline = :body, maxregs = 128)
@inline kernel_hints(::typeof(Microphysics.PredictedParticleProperties._p3_add_tendencies_kernel!)) = Oceananigans.Utils.math_hints()
@inline kernel_hints(::VerticalTridiagonalKernels) = (; codegen = :llvmgpu, lsr = false, AtmosphereModels.tridiagonal_division...)
# (this solve has always had the compiler's default division)
@inline kernel_hints(::typeof(CompressibleEquations._solve_density_weighted_columns_in_place_z!)) = (;)

@inline hinted_device(arch, kernel!) = Oceananigans.Utils.with_kernel_hints(Oceananigans.Architectures.device(arch); kernel_hints(kernel!)...)

@inline Oceananigans.Utils.kernel_backend(arch, grid, kernel!::AcousticStageKernels) = hinted_device(arch, kernel!)

@inline function Oceananigans.Utils.kernel_backend(arch, grid, kernel!::P3HeavyKernels)
    backend = hinted_device(arch, kernel!)
    override_inline = kernel_compile_hints.override_p3_always_inline
    maxregs = kernel_compile_hints.p3_maxregs
    use_fastmath = kernel_compile_hints.fastmath && eltype(grid) === Float32
    (!override_inline && maxregs == 0 && !use_fastmath) && return backend
    override_inline && (backend = Oceananigans.Utils.with_kernel_hints(backend; always_inline=kernel_compile_hints.p3_always_inline))
    use_fastmath    && (backend = Oceananigans.Utils.with_kernel_hints(backend; fastmath=true))
    maxregs > 0     && (backend = Oceananigans.Utils.with_kernel_hints(backend; maxregs))
    return backend
end

@inline function Oceananigans.Utils.kernel_backend(arch, grid, kernel!::Float32FastMathKernels)
    backend = hinted_device(arch, kernel!)
    return (kernel_compile_hints.fastmath && eltype(grid) === Float32) ? Oceananigans.Utils.with_kernel_hints(backend; fastmath=true) : backend
end
