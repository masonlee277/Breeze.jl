include(joinpath(@__DIR__, "setup.jl"))

#####
##### The launches that the microphysics doesn't need in another order, in which they can run beside it (`compute_tendencies_beside_microphysics!`)
#####

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.CompressibleEquations: CompressibleDynamics, SplitExplicitTimeDiscretization
using Breeze.Microphysics.PredictedParticleProperties: P3Microphysics
using Breeze.TimeSteppers: TimeSteppers
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Architectures: CPU, GPU
using Oceananigans.Units: kilometers
using Oceananigans.Utils: Utils
using Test

FT = Float32
constants = ThermodynamicConstants(FT)
weno(; kw...) = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)), kw...)

# A moist bubble in shear that reaches from warm rain into the ice, with turbulence
function deep_bubble()
    grid = RectilinearGrid(default_arch, FT; size = (32, 8, 16), halo = (5, 5, 5), x = (-6kilometers, 6kilometers),
                           y = (-2kilometers, 2kilometers), z = (0, 14kilometers), topology = (Periodic, Periodic, Bounded))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                            microphysics = P3Microphysics(FT), closure = TKEBasedTurbulenceClosure(FT),
                            momentum_advection = weno(), scalar_advection = weno())
    bubble(x, y, z) = exp(-(x^2 + y^2) / 2000^2) * exp(-(z - 5000)^2 / 5000^2)
    set!(model; ρ = (x, y, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, constants),
         θ = (x, y, z) -> 300 + 2bubble(x, y, z), qᵛ = (x, y, z) -> 0.016bubble(x, y, z), qᶜˡ = (x, y, z) -> 0.002bubble(x, y, z),
         qʳ = (x, y, z) -> 0.001bubble(x, y, z), nʳ = (x, y, z) -> 1000bubble(x, y, z), qⁱ = (x, y, z) -> z > 5000 ? 0.001bubble(x, y, z) : 0,
         nⁱ = (x, y, z) -> z > 5000 ? 10000bubble(x, y, z) : 0, u = (x, y, z) -> 5 + z / 1000, w = (x, y, z) -> 5bubble(x, y, z), ρe = 0.1, enforce_mass_conservation = false)
    return model
end

arrays(x::Oceananigans.Field) = [Array(Utils.active_data(parent(x)))]
arrays(x::Union{Tuple, NamedTuple}) = reduce(vcat, map(arrays, collect(Any, values(x))); init = Array[])
arrays(x) = Array[]

# What a step leaves behind: the state, the tendencies, and all that belongs to the turbulence, halos included
function after_steps(model, steps)
    foreach(_ -> time_step!(model, 2), 1:steps)
    ts = model.timestepper
    return arrays((Oceananigans.prognostic_fields(model), model.velocities, ts.Gⁿ, model.closure_fields, ts.substepper.transport_density_tendency))
end

same_bits(a, b) = length(a) == length(b) && all(map((x, y) -> all(isfinite, x) && all(x .=== y), a, b))

# `f()` with the other order of the launches. The microphysics comes first here, then its company, and where a kernel works through a list of warps
# with ice, that kernel once more for what is left of it. So none of them can read what another one writes
const COMPANIES = Ref(0)

function in_the_other_order(f)
    @eval TimeSteppers.launches_beside_microphysics(model, callbacks = ()) = TimeSteppers.can_reorder_tendencies(model)
    @eval Utils.launch_beside!(long::Function, others::Function, arch, threads) = (COMPANIES[] += 1; long(); others(); long(); nothing)
    @eval function AtmosphereModels.compute_microphysical_tendencies!(p3::P3Microphysics, model, others::Function)
        AtmosphereModels.takes_company(p3, model.microphysical_fields) && return invoke(AtmosphereModels.compute_microphysical_tendencies!, Tuple{P3Microphysics, Any, Any}, p3, model, others)
        COMPANIES[] += 1
        AtmosphereModels.compute_microphysical_tendencies!(p3, model)
        others()
        return nothing
    end
    return Base.invokelatest(f)
end

@testset "Launches beside the microphysics" begin
    model = deep_bubble()
    has_list = AtmosphereModels.takes_company(model.microphysics, model.microphysical_fields)
    @test has_list == Utils.supports_warp_compaction(default_arch)
    @test !AtmosphereModels.takes_company(nothing, (;))
    @test TimeSteppers.can_reorder_tendencies(model)
    @test !TimeSteppers.launches_beside_microphysics(model)      # (it is switched off)

    expected = after_steps(model, 3)
    if has_list
        listed, taken = Array(model.microphysical_fields.ice_active_count)
        @test 0 < listed <= taken
    end
    @test maximum(abs, last(expected)) > 0
    @test maximum(Array(Oceananigans.interior(model.microphysical_fields.ρqⁱ))) > 0
    @test same_bits(in_the_other_order(() -> after_steps(deep_bubble(), 3)), expected)
    @test COMPANIES[] == 9      # in each of three stages
end
