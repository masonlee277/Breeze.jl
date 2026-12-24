include(joinpath(@__DIR__, "setup.jl"))

#####
##### The four launches at the end of an acoustic stage as one (`finish_stage_in_one_launch!`), and those at its start (`launch_stage_start!`)
#####

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.CompressibleEquations: CompressibleEquations, CompressibleDynamics, SplitExplicitTimeDiscretization,
                                    NoDivergenceDamping, DirectDivergenceDamping, UpperSponge, ends_in_one_launch, starts_in_one_launch,
                                    known_start, sums_beside
using Breeze.TerrainFollowingDiscretization: TerrainFollowingVerticalDiscretization, LinearDecay, materialize_terrain!
using Breeze.TimeSteppers: TimeSteppers, AcousticRungeKutta3
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Units: kilometers
using Oceananigans.Utils: Utils
using Oceananigans: UpdateStateCallsite, prognostic_state, restore_prognostic_state!
using Oceananigans.TimeSteppers: complete_fields!, fields_were_written!, left_something, only_steps_write_fields
using Test

FT = Float32
constants = ThermodynamicConstants(FT)

implicit_weno(; kw...) = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)), kw...)

# A moist bubble in shear, with an updraft that reaches all of the split vertical advection
function moist_bubble(topology; size = (12, 10, 8), z = (0, 4kilometers), damping = nothing, advection = implicit_weno, substeps = nothing,
                      sponge = nothing, reference = (; reference_potential_temperature = 300), boundary_conditions = (;))
    grid = RectilinearGrid(default_arch, FT; size = map(first, filter(p -> last(p) !== Flat, collect(zip(size, topology)))) |> Tuple,
                           halo = Tuple(5 for T in topology if T !== Flat), z,
                           (name => (-6kilometers, 6kilometers) for (name, T) in zip((:x, :y), topology) if T !== Flat)..., topology)
    z isa Tuple || materialize_terrain!(grid, topology[2] === Flat ? x -> 400exp(-x^2 / 2000^2) : (x, y) -> 400exp(-(x^2 + y^2) / 2000^2))
    options = (; (name => value for (name, value) in pairs((; damping, substeps, sponge)) if !isnothing(value))...)
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; options...); reference...),
                            microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), tracers = :ρc,
                            momentum_advection = advection(), scalar_advection = advection(), boundary_conditions)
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

function sums_so(model)
    substepper = model.timestepper.substepper
    start = Base.invokelatest(known_start, model, nothing, Val(false))
    return Base.invokelatest(sums_beside, start, substepper.damping, in_one_launch(model))
end

@testset "The first two terms of the sums of a stage in two memories" begin
    without(f) = withenv(f, "AEOLUS_INFRA_DISABLE" => "F133")
    topology = (Periodic, Periodic, Bounded)

    # The stages of a step have a third, a half and all of these substeps: 1 to 7 of them here
    @testset "Same bits, $substeps substeps, $(nameof(typeof(damping)))" for (substeps, damping) in
            ((1, nothing), (2, nothing), (3, nothing), (4, nothing), (7, nothing), (3, NoDivergenceDamping()), (6, NoDivergenceDamping()))
        model, other = moist_bubble(topology; substeps, damping), moist_bubble(topology; substeps, damping)
        @test sums_so(model) && !without(() -> sums_so(other))
        # Nobody reads what is in the memory of the perturbations before a step
        s = model.timestepper.substepper
        forget!(model) = foreach(a -> fill!(parent(a), NaN), (s.momentum_perturbation.u, s.momentum_perturbation.v, s.density_perturbation,
                                                             s.density_potential_temperature_perturbation,
                                                             s.previous_density_potential_temperature_perturbation))
        expected = [without(() -> after_steps(other, 1)) for _ in 1:3]
        found = [(forget!(model); after_steps(model, 1)) for _ in 1:3]
        @test all(map(same_bits, found, expected))

        Utils.SPOIL_UNREAD[] = true
        try
            @test same_bits(after_steps(moist_bubble(topology; substeps, damping), 3), last(expected))
        finally
            Utils.SPOIL_UNREAD[] = false
        end
    end

    # A callback that keeps the velocities of every stage, and a model that takes over the state of another one
    @testset "What others read" begin
        kept(model) = (all = Any[]; keep(model) = push!(all, map(a -> Array(interior(a)), (; model.velocities..., ū = model.timestepper.substepper.time_averaged_velocities.u)));
                       foreach(_ -> time_step!(model, 3; callbacks = [Callback(keep, IterationInterval(1); callsite = Oceananigans.UpdateStateCallsite())]), 1:2); all)
        a, b = kept(moist_bubble(topology)), without(() -> kept(moist_bubble(topology)))
        @test length(a) == length(b) > 2 && all(map(same_bits, a, b))

        # (after `update_state!`, as `run!` with `pickup` has it: the velocities aren't a part of what is saved)
        first_part, went_on = moist_bubble(topology), moist_bubble(topology)
        after_steps(first_part, 2)
        Oceananigans.restore_prognostic_state!(went_on, deepcopy(Oceananigans.prognostic_state(first_part)))
        Oceananigans.TimeSteppers.update_state!(went_on)
        @test same_bits(after_steps(went_on, 2), after_steps(first_part, 2))
    end

    # A sum of two arrays in a launch that mustn't store one of them would keep the end of the stage from being one launch, and nobody would hear of it
    Utils.joins_launches(default_arch) && @testset "The end is still one launch" begin
        counts = Dict{Int, Int}()
        before = collect(methods(Utils.launch_together!))
        @eval Utils function launch_together!(arch::$(typeof(default_arch)), grid::$(RectilinearGrid), launches::Vararg{Tuple, N}; unread = ()) where N
            joined = GC.@preserve launches unread launches_joined!(arch, grid, launches, unread)
            joined ? ($counts[N] = get($counts, N, 0) + 1) : foreach(launch -> launch!(arch, grid, launch...), launches)
            return nothing
        end
        # (on a grid with whole groups of threads, or nothing is joined)
        joined_by(substeps) = (empty!(counts); Base.invokelatest(after_steps, moist_bubble(topology; substeps, size = (32, 16, 12)), 2); copy(counts))
        for substeps in (1, 3, 5)
            @test joined_by(substeps) == without(() -> joined_by(substeps)) != Dict{Int, Int}()
        end
        foreach(Base.delete_method, setdiff(methods(Utils.launch_together!), before))
    end

    # With damping between the substeps, the sum isn't that of the momenta in memory. The others don't end in one launch.
    @testset "Where it isn't so" begin
        @test !sums_so(moist_bubble(topology; damping = DirectDivergenceDamping()))
        @test !sums_so(moist_bubble((Bounded, Periodic, Bounded)))
        @test !sums_so(moist_bubble(topology; advection = () -> WENO(FT)))
        @test !withenv(() -> sums_so(moist_bubble(topology)), "AEOLUS_INFRA_DISABLE" => "F29")
        @test !with_four_launches(() -> sums_so(moist_bubble(topology)))
    end
end

@testset "A stage begins behind the tendency of the vertical momentum" begin
    without(f) = withenv(f, "AEOLUS_INFRA_DISABLE" => "F179")
    begins(model, callbacks = ()) = Base.invokelatest(TimeSteppers.begins_next_stage, model, callbacks)
    topology = (Periodic, Periodic, Bounded)

    @testset "Same bits $topology $(nameof(typeof(damping)))" for (topology, damping) in
            (((Periodic, Periodic, Bounded), nothing), ((Periodic, Flat, Bounded), nothing), ((Flat, Periodic, Bounded), nothing),
             ((Periodic, Periodic, Bounded), NoDivergenceDamping()))
        model = moist_bubble(topology; damping)
        @test begins(model) && !without(() -> begins(model))
        expected = without(() -> after_steps(moist_bubble(topology; damping), 3))
        @test same_bits(after_steps(model, 3), expected)

        Utils.SPOIL_UNREAD[] = true
        try
            @test same_bits(after_steps(moist_bubble(topology; damping), 3), expected)
        finally
            Utils.SPOIL_UNREAD[] = false
        end
    end

    # Two more kernels of the slow tendency, and more that it reads
    @testset "Same bits $name" for (name, options) in
            (("with a sponge", (; sponge = UpperSponge(damping_rate = 1/100, depth = 2000))), ("without a reference state", (; reference = (; reference_state = nothing))))
        model = moist_bubble(topology; options...)
        @test begins(model)
        found, plain = after_steps(model, 3), after_steps(moist_bubble(topology), 3)
        @test same_bits(found, without(() -> after_steps(moist_bubble(topology; options...), 3))) && !same_bits(found, plain)
    end

    # Nothing begins the next step: its first stage, or that of a model that is built from what is saved here, needs the tendencies
    @testset "The tendencies that a step leaves behind" begin
        tendencies(model) = (after_steps(model, 3); map(G -> Array(interior(G)), values(model.timestepper.Gⁿ)))
        @test same_bits(tendencies(moist_bubble(topology)), without(() -> tendencies(moist_bubble(topology))))
    end

    # What the stage finds is what it would have computed, and none of it is left from the stage before
    @testset "The launches behind the tendency" begin
        model = moist_bubble(topology)
        after_steps(model, 2)
        (; substepper, U⁰, Gⁿ) = model.timestepper
        made = (model.dynamics.dry_mass_fraction..., substepper.slow_vertical_momentum_tendency, substepper.momentum_perturbation.w)
        values_of(fields) = map(f -> Array(interior(f)), fields)
        behind_z = CompressibleEquations.vertical_start_launches(substepper, model, U⁰, 3)

        foreach(f -> fill!(parent(f), NaN), made)
        AtmosphereModels.compute_tendencies!(model)
        foreach(launch -> Utils.launch!(default_arch, model.grid, launch...), behind_z)
        expected = values_of((made..., Gⁿ.ρw))

        foreach(f -> fill!(parent(f), NaN), made)
        AtmosphereModels.compute_tendencies!(model; behind_z)
        found = values_of((made..., Gⁿ.ρw))
        # (neither way writes the faces of the lid, which keep their NaN)
        @test all(map((x, y) -> all(isequal.(x, y)), found, expected)) && all(x -> all(isfinite, x[:, :, 1:size(model.grid, 3)]), found)
        @test last(expected) == Array(interior(U⁰.ρw)) .- Array(interior(model.momentum.ρw))
    end

    # A callback may read or change the tendency of ρw, so it has to find it
    @testset "A callback $place" for (place, callsite, pushed_field) in
            (("behind the tendencies", Oceananigans.TendencyCallsite(), model -> model.timestepper.Gⁿ.ρw),
             ("before the tendencies", Oceananigans.UpdateStateCallsite(), model -> model.momentum.ρw))
        pushes(model) = (interior(pushed_field(model)) .+= FT(1//100); nothing)
        callbacks = [Callback(pushes, IterationInterval(1); callsite)]
        steps(model; kw...) = (foreach(_ -> time_step!(model, 3; kw...), 1:2); after_steps(model, 0))
        model = moist_bubble(topology)
        @test !begins(model, callbacks)
        pushed = steps(model; callbacks)
        @test same_bits(pushed, without(() -> steps(moist_bubble(topology); callbacks)))
        @test !same_bits(pushed, steps(moist_bubble(topology)))
    end

    @testset "Where it isn't so" begin
        @test !begins(moist_bubble((Bounded, Periodic, Bounded)))
        @test !begins(moist_bubble(topology; advection = () -> WENO(FT)))
        terrain = TerrainFollowingVerticalDiscretization(collect(range(0, 4000, length = 9)); formulation = LinearDecay())
        @test !begins(moist_bubble((Periodic, Flat, Bounded); z = terrain))
        # a source of the closure that is added to the tendency of ρw when the stage starts
        model = moist_bubble(topology)
        before = collect(methods(AtmosphereModels.closure_tendency_names))
        @eval AtmosphereModels closure_tendency_names(::$(typeof(model.closure))) = (:ρw,)
        @test !begins(model)
        foreach(Base.delete_method, setdiff(methods(AtmosphereModels.closure_tendency_names), before))
        @test begins(model)
    end
end

@testset "A stage starts from a difference that nobody stores" begin
    # The outermost corner halos of v aren't finite between walls, whatever is switched on: a NaN has to be where it was.
    same_values(a, b) = all(map((x, y) -> all(isequal.(x, y)), a, b))
    finite_inside(model) = all(f -> all(isfinite, interior(f)), Oceananigans.prognostic_fields(model))
    without(f, what) = withenv(f, "AEOLUS_INFRA_DISABLE" => what)
    deferred(model, no_rewind) = (s = model.timestepper.substepper; start = Base.invokelatest(known_start, model, nothing, no_rewind);
                                  CompressibleEquations.starts_from_difference(start, nothing, model.timestepper.U⁰, s.momentum_perturbation))
    for topology in ((Periodic, Periodic, Bounded), (Bounded, Periodic, Bounded)), substeps in (1, 2, 3, 6)
        model = moist_bubble(topology; substeps)
        @test deferred(model, Val(false)) && !deferred(model, Val(true)) && !without(() -> deferred(model, Val(false)), "F142")
        s = model.timestepper.substepper
        # A store in another type of number rounds the difference, so it has to stay
        other = FT === Float32 ? Float64 : Float32
        stored = (u = XFaceField(model.grid, other), v = YFaceField(model.grid, other), w = nothing)
        @test !CompressibleEquations.starts_from_difference(CompressibleEquations.KnownStart{false}(), nothing, model.timestepper.U⁰, stored)
        forget!() = foreach(a -> fill!(parent(a), NaN), (s.momentum_perturbation.u, s.momentum_perturbation.v))
        expected = without(() -> after_steps(moist_bubble(topology; substeps), 3), "F142,F133")
        @test same_values([(forget!(); after_steps(model, 1)) for _ in 1:3][end], expected)
        @test finite_inside(model)
        @test same_values(without(() -> after_steps(moist_bubble(topology; substeps), 3), "F133"), expected)
        @test same_values(without(() -> after_steps(moist_bubble(topology; substeps), 3), "F142"), expected)
    end
end

@testset "The predictors and the column solve of a substep in one march" begin
    without(f, what) = withenv(f, "AEOLUS_INFRA_DISABLE" => what)
    function marching(model; no_rewind = Val(false))
        (; substepper) = model.timestepper
        start = Base.invokelatest(known_start, model, nothing, no_rewind)
        advection = AtmosphereModels.field_advection_scheme(model.advection, :ρθ)
        return CompressibleEquations.marches(model, substepper, advection, start)
    end
    # Nobody may read ρ′ before the start of a stage stores it, nor factors that a march hasn't made
    function after_marches(model, steps)
        (; density_perturbation, vertical_solver) = model.timestepper.substepper
        spoiled = (density_perturbation, vertical_solver.t, vertical_solver.factors.a, vertical_solver.factors.β)
        for _ in 1:steps-1
            foreach(a -> fill!(parent(a), NaN), spoiled)
            time_step!(model, 3)
        end
        foreach(a -> fill!(parent(a), NaN), spoiled)
        return after_steps(model, 1)
    end

    topology = (Periodic, Periodic, Bounded)
    for substeps in (1, 2, 3, 6)
        model = moist_bubble(topology; substeps)
        @test marching(model) && marching(model; no_rewind = Val(true)) && !without(() -> marching(model), "F166")
        @test same_bits(after_marches(model, 3), without(() -> after_steps(moist_bubble(topology; substeps), 3), "F166"))
        # (columns that go up once, and columns that go up twice)
        identity = Array(model.timestepper.substepper.implicit_advection_solver.factors.identity)
        @test any(identity) && !all(identity)
    end

    # With a sponge, with other dampings (one is implicit in the column solve), on one level less, and without any implicit part
    for options in ((; damping = CompressibleEquations.ThermalDivergenceDamping(coefficient = 0.2)), (; damping = NoDivergenceDamping()), (; size = (12, 10, 7)),
                    (; damping = CompressibleEquations.ThermalDivergenceDamping(coefficient = 0.05, damp_vertical = true)),
                    (; advection = () -> WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//2)))))
        model = moist_bubble(topology; options...)
        @test marching(model)
        @test same_bits(after_marches(model, 2), without(() -> after_steps(moist_bubble(topology; options...), 2), "F166"))
    end

    @testset "Where it isn't so" begin
        @test !marching(moist_bubble((Bounded, Periodic, Bounded)))
        @test !marching(moist_bubble(topology; advection = () -> WENO(FT)))
        @test !marching(moist_bubble(topology; damping = DirectDivergenceDamping()))
        @test !marching(moist_bubble(topology; z = TerrainFollowingVerticalDiscretization((0, 4kilometers); formulation = LinearDecay())))
        model = moist_bubble(topology)
        for part in ("F29", "F16t", "F133")
            @test !without(() -> marching(model), part)
        end
    end

    # Whoever asks for ρ′ from outside hears that nobody stores it
    model = moist_bubble(topology)
    @test_throws ArgumentError AtmosphereModels.acoustic_divergences(model)
    for part in ("F166", "F133", "F16t")      # (each of them alone turns the marches off, so ρ′ is stored)
        @test !isnothing(without(() -> AtmosphereModels.acoustic_divergences(model), part))
    end
    @test !isnothing(AtmosphereModels.acoustic_divergences(moist_bubble((Bounded, Periodic, Bounded))))
end

@testset "Small savings of a stage leave every bit as it is" begin
    topology = (Periodic, Periodic, Bounded)
    expected = after_steps(moist_bubble(topology), 3)

    @testset "The tracers' ratios with the diagnosis (F188)" begin
        withenv("AEOLUS_INFRA_ENABLE" => "F188") do
            model = moist_bubble(topology)
            @test AtmosphereModels.converts_tracers_with_diagnosis(model)
            @test same_bits(after_steps(model, 3), expected)
            # where not all halos of the tracers are filled again, they are converted as before
            @test !AtmosphereModels.converts_tracers_with_diagnosis(moist_bubble((Bounded, Periodic, Bounded)))
        end
        @test !AtmosphereModels.converts_tracers_with_diagnosis(moist_bubble(topology))

        # A condition may read the tracers beside its cell when the halos of the wind are filled. A flux is computed later
        beside(i, j, grid, clock, fields) = @inbounds fields.ρc[i-1, j, 1]
        @testset "$(nameof(condition)) of the wind that reads a tracer" for (condition, converts) in ((ValueBoundaryCondition, false), (FluxBoundaryCondition, true))
            conditions = (; ρu = FieldBoundaryConditions(bottom = condition(beside, discrete_form = true)))
            function steps()
                model = moist_bubble(topology; boundary_conditions = conditions)
                set!(model; ρc = (x, y, z) -> 1 + x / 10kilometers)
                return AtmosphereModels.converts_tracers_with_diagnosis(model), after_steps(model, 2)
            end
            (_, apart), (converted, together) = steps(), withenv(steps, "AEOLUS_INFRA_ENABLE" => "F188")
            @test converted == converts && same_bits(together, apart)
        end
    end

    @testset "Their densities in the memory of the step's start (F188)" begin
        # which of the two memories of its pair each prognostic field and its copy have
        memories(model) = [cow_id(field) for name in keys(model.timestepper.U⁰) for field in (Oceananigans.prognostic_fields(model)[name], model.timestepper.U⁰[name])]
        cow_id(field) = parent(field) isa Utils.CoWPointerSwapArray ? Utils.slot_id(parent(field)) : 0
        AtmosphereModels.cow_scalar_swap!(true)
        try
            withenv("AEOLUS_INFRA_ENABLE" => "F188") do
                model = moist_bubble(topology)
                tracer, start = model.tracers.ρc, model.timestepper.U⁰.ρc
                @test same_bits(after_steps(model, 3), expected)
                @test AtmosphereModels.have_two_memories(tracer, start)
                # its memory comes back in each step, that of the others changes
                before, own = memories(model), cow_id(tracer)
                snapshot = TimeSteppers.snapshot_cow_slots(model)
                time_step!(model, 3)
                after = memories(model)
                @test own != 0 && cow_id(tracer) == own && after != before
                # a recorded step runs no code of the host when it is repeated, so `advance_cow_slots!` has to do the same
                TimeSteppers.restore_cow_slots!(model, snapshot)
                @test memories(model) == before
                TimeSteppers.advance_cow_slots!(model)
                @test memories(model) == after
            end
            # with a callback, which may change the tracers in between, they are converted back
            withenv("AEOLUS_INFRA_ENABLE" => "F188") do
                changed, plain = moist_bubble(topology), moist_bubble(topology)
                double!(model) = (parent(model.tracers.ρc) .*= 2; nothing)
                callback = (Callback(double!, IterationInterval(1); callsite = UpdateStateCallsite()),)
                foreach(model -> time_step!(model, 3; callbacks = model === changed ? callback : ()), (changed, plain))
                @test !same_bits((Array(interior(changed.tracers.ρc)),), (Array(interior(plain.tracers.ρc)),))
            end
        finally
            AtmosphereModels.cow_scalar_swap!(false)
        end
    end

    @testset "No first-order flux without an implicit wind (F203)" begin
        with(definition, back) = (Core.eval(CompressibleEquations, definition); try Base.invokelatest(after_steps, moist_bubble(topology), 3) finally Core.eval(CompressibleEquations, back) end)
        @test same_bits(with(:(leaves_out_absent_base_fluxes() = true), :(leaves_out_absent_base_fluxes() = false)), expected)
        # (left out in every cell, they are missed: so there are cells with an implicit wind)
        everywhere = :(@inline apply_implicit_advection_base!(i, j, k, grid, Gρᵡ, ρθ, ρᵈ, base::Tuple{Any, Any, Any}) = @inbounds Gρᵡ[i, j, k])
        nowhere = :(@inline apply_implicit_advection_base!(i, j, k, grid, Gρᵡ, ρθ, ρᵈ, base::Tuple{Any, Any, Any}) =
                    invoke(apply_implicit_advection_base!, Tuple{Any, Any, Any, Any, Any, Any, Any, Tuple}, i, j, k, grid, Gρᵡ, ρθ, ρᵈ, base))
        @test !same_bits(with(everywhere, nowhere), expected)
    end
end

@testset "A step leaves to the next one what its first stage computes in one launch with its start" begin
    topology = (Periodic, Periodic, Bounded)
    leaving(f) = withenv(f, "AEOLUS_INFRA_ENABLE" => "F227")
    what_is_left(model) = (model.dynamics.dry_mass_fraction..., model.timestepper.substepper.transport_density_tendency)
    leaves(model) = left_something(model.timestepper.last_step)
    values_of(model) = (after_steps(model, 0)..., map(field -> Array(parent(field)), what_is_left(model))...)

    # A step, and NaN in all that it has left
    function step!(model; kw...)
        time_step!(model, 3; kw...)
        leaves(model) && foreach(field -> fill!(parent(field), NaN), what_is_left(model))
        return leaves(model)
    end

    density(model) = interior(model.dynamics.dry_density)
    more_air!(model::AtmosphereModel) = (density(model)[3:5, :, 2:4] .*= FT(1.001); nothing)
    more_air!(simulation) = more_air!(simulation.model)
    makes_steps!(simulation) = (more_air!(simulation); foreach(_ -> time_step!(simulation.model, 3), 1:2); more_air!(simulation))

    function runs!(model, callback)
        simulation = Simulation(model; Δt = 3, stop_iteration = model.clock.iteration + 5, verbose = false)
        add_callback!(simulation, callback, IterationInterval(3))
        run!(simulation)
    end

    function restarts!(model)
        state = deepcopy(prognostic_state(model))
        step!(model)
        restore_prognostic_state!(model, state)
        Oceananigans.TimeSteppers.update_state!(model)
    end

    @testset "Same bits $name" for (name, between!) in
            (("after steps", model -> nothing), ("after set!", model -> set!(model; ρᵈ = 1.001 .* density(model))),
             ("after somebody wrote", model -> (complete_fields!(model); more_air!(model); fields_were_written!(model))),
             ("after a restart", restarts!), ("after another promise", model -> only_steps_write_fields(() -> step!(model), model)),
             ("after a run with a callback that writes", model -> runs!(model, more_air!)),
             ("after a run with a callback that makes steps", model -> runs!(model, makes_steps!)))
        found = map((false, true)) do left
            model = moist_bubble(topology)
            steps() = only_steps_write_fields(model) do
                @test all(_ -> step!(model) == left, 1:2)
                between!(model)
                @test all(_ -> step!(model) == left, 1:2)
            end
            left ? leaving(steps) : steps()
            @test !leaves(model)
            values_of(model)
        end
        @test same_bits(found...)
    end

    @testset "Where nothing is left" begin
        nothing_left(model; kw...) = leaving(() -> !step!(model; kw...))
        inside(f, model) = only_steps_write_fields(() -> f(model), model)
        model = moist_bubble(topology)
        @test nothing_left(model)
        reads(model) = nothing
        @test inside(model -> nothing_left(model; callbacks = [Callback(reads, IterationInterval(1); callsite = UpdateStateCallsite())]), model)
        @test inside(model -> !step!(model), model)
        @test !inside(nothing_left, model)
        @test inside(nothing_left, moist_bubble((Bounded, Periodic, Bounded)))
        # Whoever writes before what was left is there, is told
        @test_throws ArgumentError inside(model -> (nothing_left(model); more_air!(model); fields_were_written!(model)), model)
    end
end
