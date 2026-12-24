include(joinpath(@__DIR__, "setup.jl"))

#####
##### Which arrays of a model a GPU may hold in memory that it compresses
#####

using Breeze
using Breeze.AtmosphereModels: storage_of_visits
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
    withenv("AEOLUS_INFRA_DISABLE" => "F156") do
        @test isempty(storage_of_visits(merge(advection, (; ρc = pretend_lines(advection.ρc))), dynamics, timestepper))
    end
end
