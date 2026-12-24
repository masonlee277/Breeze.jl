include(joinpath(@__DIR__, "setup.jl"))

#####
##### Which arrays of a model a GPU may hold in memory that it compresses
#####

using Breeze
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticlePropertiesMicrophysics
using Breeze.AtmosphereModels: AtmosphereModels, smooth_ratios, specific_prognostic_moisture, storage_of_visits, tracers_of_one_sweep
using Oceananigans
using Oceananigans.Advection: BoundsPreservation, tracer_lines
using Oceananigans.Utils: smooth_storage
using Test

flatten(x::Union{Tuple, NamedTuple}) = reduce(vcat, map(flatten, collect(Any, values(x))); init = Any[])
flatten(::Nothing) = Any[]
flatten(x) = Any[x]
has(storage, field) = any(x -> x === field, flatten(storage))

# As `with_tracer_lines` does it on a GPU, with anything that isn't `nothing` in place of the lines
function pretend_lines(scheme::WENO{N, FT, WCT}) where {N, FT, WCT}
    b = scheme.bounds
    bounds = BoundsPreservation(b.minimum_value, b.maximum_value, b.maximum_courant_number; b.limiter, lines = :lines)
    return WENO{N, FT, WCT}(bounds, scheme.boundary_extrapolation, scheme.advecting_velocity_scheme, scheme.time_discretization)
end

@testset "Smooth storage of an atmosphere model [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size = (32, 8, 8), halo = (5, 5, 5), x = (0, 1e3), y = (0, 1e3), z = (0, 1e3))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization()), tracers = (:ρc, :ρd),
                            scalar_advection = (; ρc = WENO(order = 5, bounds = (0, 1)), ρd = WENO(order = 5, bounds = (0, 1))))
    (; dynamics, timestepper, advection) = model
    storage = smooth_storage(model)
    @test has(storage, model.temperature) && has(storage, dynamics.pressure)
    @test !has(storage, model.momentum.ρu) && !has(storage, timestepper.Gⁿ.ρu)

    # Nobody leaves out lines here, so the fluxes go through several tracers at once, and what they touch stays where it is
    without = map(scheme -> tracer_lines(scheme), advection)
    if all(isnothing, without)
        @test isempty(storage_of_visits(advection, dynamics, timestepper))
        @test !has(storage, dynamics.total_density) && !has(storage, advection.ρc.bounds.limiter)
    end

    # One tracer has lines: its tendency joins, the one of the other tracer doesn't. The limiters of both do
    visited = storage_of_visits(merge(advection, (; ρc = pretend_lines(advection.ρc))), dynamics, timestepper)
    @test has(visited, dynamics.total_density) && all(q -> has(visited, q), dynamics.dry_mass_fraction)
    @test has(visited, advection.ρc.bounds.limiter) && has(visited, advection.ρd.bounds.limiter)
    @test has(visited, timestepper.Gⁿ.ρc) && !has(visited, timestepper.Gⁿ.ρd) && !has(visited, timestepper.Gⁿ.ρu)
    @test length(flatten(visited)) == 1 + 3 + 2 + 1
    # The tendencies of some tracers can stay in plain memory
    lines = merge(advection, (; ρc = pretend_lines(advection.ρc), ρd = pretend_lines(advection.ρd)))
    apart = storage_of_visits(lines, dynamics, timestepper, (:ρd,))
    @test has(apart, timestepper.Gⁿ.ρc) && !has(apart, timestepper.Gⁿ.ρd) && has(apart, advection.ρd.bounds.limiter)
    withenv("AEOLUS_INFRA_DISABLE" => "F156") do
        @test isempty(storage_of_visits(merge(advection, (; ρc = pretend_lines(advection.ρc))), dynamics, timestepper))
    end
end

# Speeds of fall by name: the two of ρa and ρb are the same object, ρc has one of its own, and ρv doesn't fall
struct FourSpeeds end
const COMMON_SPEED, OWN_SPEED = Ref(1), Ref(1)
AtmosphereModels.sedimentation_velocity(::FourSpeeds, fields, ::Union{Val{:ρa}, Val{:ρb}}) = COMMON_SPEED
AtmosphereModels.sedimentation_velocity(::FourSpeeds, fields, ::Val{:ρc}) = OWN_SPEED
AtmosphereModels.sedimentation_velocity(::FourSpeeds, fields, ::Val{:ρv}) = nothing

@testset "Tracers that fall at a speed of their own" begin
    model = (; microphysics = FourSpeeds(), microphysical_fields = (;), advection = (; ρa = 1, ρb = 1, ρc = 1, ρv = 1))
    @test withenv(() -> tracers_of_one_sweep(model), "AEOLUS_INFRA_ENABLE" => nothing) == ()
    @test withenv(() -> tracers_of_one_sweep(model), "AEOLUS_INFRA_ENABLE" => "F11,F140p") == (:ρc,)
end

@testset "The ratios of a scheme with ice in smooth storage" begin
    grid = RectilinearGrid(default_arch, Float32; size = (8, 8, 8), halo = (5, 5, 5), x = (0, 1e3), y = (0, 1e3), z = (0, 1e3))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization()), microphysics = PredictedParticlePropertiesMicrophysics(Float32))
    μ = model.microphysical_fields
    storage = smooth_storage(model)
    @test length(smooth_ratios(model)) == 6 && specific_prognostic_moisture(model) === μ.qᵛ
    @test all(name -> has(storage, μ[name]), (:qᵛ, :qᶜˡ, :nʳ, :nⁱ, :qᶠ, :bᶠ))
    @test !any(name -> has(storage, μ[name]), (:qʳ, :qⁱ, :qʷⁱ))      # the turbulence closure goes up the columns through these and vapor
    withenv("AEOLUS_INFRA_DISABLE" => "F187") do
        @test isempty(smooth_ratios(model)) && !has(smooth_storage(model), μ.qᵛ)
    end
    withenv("AEOLUS_INFRA_DISABLE" => "F187v") do
        @test length(smooth_ratios(model)) == 5 && !has(smooth_storage(model), μ.qᵛ) && has(smooth_storage(model), μ.qᶜˡ)
    end
    # The other three only if both are asked for: without `F200` the closure would load them on every level
    withenv("AEOLUS_INFRA_ENABLE" => "F200,F187r") do
        @test length(smooth_ratios(model)) == 9 && all(name -> has(smooth_storage(model), μ[name]), (:qʳ, :qⁱ, :qʷⁱ))
    end
    withenv(() -> (@test length(smooth_ratios(model)) == 6), "AEOLUS_INFRA_ENABLE" => "F187r")
    # Without ice only its ratios are missing, and a scheme that says nothing has none
    @test AtmosphereModels.smooth_ratios(model.microphysics, (; μ.qᵛ, μ.qᶜˡ, μ.nʳ, μ.qʳ)) === (μ.qᵛ, μ.qᶜˡ, μ.nʳ)
    @test AtmosphereModels.smooth_ratios(nothing, μ) === ()
end
