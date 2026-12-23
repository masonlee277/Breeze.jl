include(joinpath(@__DIR__, "setup.jl"))

#####
##### The four launches at the end of an acoustic stage as one (`finish_stage_in_one_launch!`), and those at its start (`launch_stage_start!`)
#####

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.CompressibleEquations: CompressibleEquations, CompressibleDynamics, SplitExplicitTimeDiscretization,
                                    NoDivergenceDamping, ends_in_one_launch, starts_in_one_launch
using Breeze.TerrainFollowingDiscretization: TerrainFollowingVerticalDiscretization, LinearDecay, materialize_terrain!
using Breeze.TimeSteppers: AcousticRungeKutta3
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Units: kilometers
using Oceananigans.Utils: Utils
using Test

FT = Float32
constants = ThermodynamicConstants(FT)

implicit_weno(; kw...) = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)), kw...)

# A moist bubble in shear, with an updraft that reaches all of the split vertical advection
function moist_bubble(topology; size = (12, 10, 8), z = (0, 4kilometers), damping = nothing, advection = implicit_weno)
    grid = RectilinearGrid(default_arch, FT; size = map(first, filter(p -> last(p) !== Flat, collect(zip(size, topology)))) |> Tuple,
                           halo = Tuple(5 for T in topology if T !== Flat), z,
                           (name => (-6kilometers, 6kilometers) for (name, T) in zip((:x, :y), topology) if T !== Flat)..., topology)
    z isa Tuple || materialize_terrain!(grid, topology[2] === Flat ? x -> 400exp(-x^2 / 2000^2) : (x, y) -> 400exp(-(x^2 + y^2) / 2000^2))
    substeps = isnothing(damping) ? SplitExplicitTimeDiscretization() : SplitExplicitTimeDiscretization(; damping)
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(substeps; reference_potential_temperature = 300),
                            microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), tracers = :ρc,
                            momentum_advection = advection(), scalar_advection = advection())
    bubble(x, y, z) = exp(-(x^2 + y^2 + (z - 1500)^2) / 1500^2)
    on_grid(f) = topology[1] === Flat ? (y, z) -> f(0, y, z) : topology[2] === Flat ? (x, z) -> f(x, 0, z) : f
    set!(model; ρ = on_grid((x, y, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, constants)),
         θ = on_grid((x, y, z) -> 300 + 2bubble(x, y, z)), qᵗ = on_grid((x, y, z) -> 0.018bubble(x, y, z)), ρc = on_grid(bubble),
         w = on_grid((x, y, z) -> 5bubble(x, y, z) * sinpi(z / 4kilometers)))
    topology[1] === Flat || set!(model; u = on_grid((x, y, z) -> 5 + z / 1000))
    return model
end

# All fields that a step leaves behind, halos included
function after_steps(model, steps)
    foreach(_ -> time_step!(model, 3), 1:steps)
    fields_of_step = (Oceananigans.prognostic_fields(model)..., model.velocities..., model.timestepper.substepper.time_averaged_velocities...)
    return map(field -> Array(Utils.active_data(parent(field))), fields_of_step)
end

same_bits(a, b) = all(map((x, y) -> all(isfinite, x) && x == y && signbit.(x) == signbit.(y), a, b))

# `f()` with the launches one by one, and all fields in their own memory
function with_four_launches(f)
    @eval CompressibleEquations.spends_tendencies(::AcousticRungeKutta3) = false
    try
        return Base.invokelatest(f)
    finally
        @eval CompressibleEquations.spends_tendencies(::AcousticRungeKutta3) = true
    end
end

in_one_launch(model) = Base.invokelatest(ends_in_one_launch, model.timestepper.substepper, model)
starts_so(model) = Base.invokelatest(starts_in_one_launch, model.timestepper.substepper, model)

@testset "The end of an acoustic stage in one launch" begin
    @testset "Same bits $topology $(nameof(typeof(damping)))" for (topology, damping) in
            (((Periodic, Periodic, Bounded), nothing), ((Periodic, Flat, Bounded), nothing), ((Flat, Periodic, Bounded), nothing),
             ((Periodic, Flat, Bounded), NoDivergenceDamping()))
        model = moist_bubble(topology; damping)
        @test in_one_launch(model) && starts_so(model)
        expected = with_four_launches() do
            other = moist_bubble(topology; damping)
            @test !in_one_launch(other) && !starts_so(other)
            after_steps(other, 3)
        end
        @test same_bits(Base.invokelatest(after_steps, model, 3), expected)

        # One without the other
        withenv("AEOLUS_INFRA_DISABLE" => "F129b") do
            only_ends = moist_bubble(topology; damping)
            @test in_one_launch(only_ends) && !starts_so(only_ends)
            @test same_bits(Base.invokelatest(after_steps, only_ends, 3), expected)
        end

        # Nobody reads what the launch leaves out, nor the memory that it borrows
        Utils.SPOIL_UNREAD[] = true
        try
            @test same_bits(Base.invokelatest(after_steps, moist_bubble(topology; damping), 3), expected)
        finally
            Utils.SPOIL_UNREAD[] = false
        end
    end

    # The launch stores an average while the scalars still need the last one, from a copy that may share its memory
    @testset "Fields that share memory with their copies" begin
        topology = (Periodic, Flat, Bounded)
        expected = with_four_launches(() -> Base.invokelatest(after_steps, moist_bubble(topology), 3))
        AtmosphereModels.cow_scalar_swap!(true)
        model = try
            moist_bubble(topology)
        finally
            AtmosphereModels.cow_scalar_swap!(false)
        end
        @test in_one_launch(model)
        @test same_bits(Base.invokelatest(after_steps, model, 3), expected)
    end

    @testset "Where something happens between the launches" begin
        @test !in_one_launch(moist_bubble((Bounded, Periodic, Bounded)))
        @test !in_one_launch(moist_bubble((Periodic, Bounded, Bounded)))
        @test !in_one_launch(moist_bubble((Bounded, Flat, Bounded)))
        # the stage-entry density isn't kept
        @test !in_one_launch(moist_bubble((Periodic, Flat, Bounded); advection = () -> WENO(FT)))
        terrain = TerrainFollowingVerticalDiscretization(collect(range(0, 4000, length = 9)); formulation = LinearDecay())
        @test !in_one_launch(moist_bubble((Periodic, Flat, Bounded); z = terrain))
    end
end
