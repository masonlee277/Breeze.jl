include(joinpath(@__DIR__, "setup.jl"))

using Adapt: Adapt
using Breeze
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Oceananigans
using Oceananigans: UpdateStateCallsite, TendencyCallsite, TimeStepCallsite
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, NormalFlowBoundaryCondition
using Oceananigans.Models: update_model_field_time_series!
using Oceananigans.OutputReaders: extract_field_time_series, InMemory
using Oceananigans.TimeSteppers: Clock, only_steps_write_fields
using Test

# Stands among the microphysical fields for something that a scheme remembers about them, and counts how often it had to forget
struct Notebook
    forgotten :: Base.RefValue{Int}
end

Oceananigans.TimeSteppers.fields_were_written!(notebook::Notebook) = (notebook.forgotten[] += 1; nothing)
Oceananigans.TimeSteppers.remembers_fields(::Notebook) = true
Adapt.adapt_structure(to, ::Notebook) = nothing
Oceananigans.BoundaryConditions.fill_halo_regions!(::Notebook, args...; kwargs...) = nothing      # (a real scheme takes it out before)

function with_notebook(model, notebook)
    microphysical_fields = merge(model.microphysical_fields, (; notebook))
    return AtmosphereModel(map(name -> name == :microphysical_fields ? microphysical_fields : getfield(model, name), fieldnames(AtmosphereModel))...)
end

only_reads(model) = nothing
only_reads(particles, model, Δt) = nothing
Oceananigans.TimeSteppers.may_write_fields(::typeof(only_reads)) = false

@testset "AtmosphereModel callbacks [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                           x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Bounded, Bounded, Bounded))

    @testset "UpdateStateCallsite and TendencyCallsite fire" begin
        model = AtmosphereModel(grid)
        fired_update = Ref(0)
        fired_tend   = Ref(0)
        fired_step   = Ref(0)
        update_cb(m)  = (fired_update[] += 1; nothing)
        tend_cb(m)    = (fired_tend[]   += 1; nothing)
        step_cb(sim)  = (fired_step[]   += 1; nothing)

        sim = Simulation(model; Δt=FT(0.01), stop_iteration=2, verbose=false)
        add_callback!(sim, update_cb, IterationInterval(1); callsite = UpdateStateCallsite())
        add_callback!(sim, tend_cb,   IterationInterval(1); callsite = TendencyCallsite())
        add_callback!(sim, step_cb,   IterationInterval(1); callsite = TimeStepCallsite())
        run!(sim)

        @test fired_update[] > 0
        @test fired_tend[]   > 0
        @test fired_step[]   > 0
        # UpdateStateCallsite and TendencyCallsite fire from the same per-stage
        # update_state!/compute_tendencies! call, so their counts must match.
        @test fired_update[] == fired_tend[]
    end

    @testset "What a scheme remembers about its fields is forgotten when somebody else may have written them" begin
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        acoustic_grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 1000), y=(0, 1000), z=(0, 1000), topology=(Periodic, Periodic, Bounded))
        forgotten = Ref(0)
        @test !Oceananigans.TimeSteppers.remembers_fields(AtmosphereModel(grid))
        model = with_notebook(AtmosphereModel(acoustic_grid; dynamics, timestepper=:AcousticRungeKutta3), Notebook(forgotten))
        set!(model; ρ=model.dynamics.reference_state.density, θ=300)
        @test Oceananigans.TimeSteppers.remembers_fields(model)
        count_during(f) = (before = forgotten[]; f(); forgotten[] - before)
        step(; callbacks = []) = time_step!(model, FT(1); callbacks)

        # Before each step, because somebody may have written into a field since the last one. (The very first one also computes the state)
        @test count_during(step) == 2
        @test count_during(() -> foreach(_ -> step(), 1:3)) == 3
        @test count_during(() -> Oceananigans.TimeSteppers.update_state!(model)) == 1

        # Where nobody else writes: before the first of these steps, but not in those that go on from the last one
        only_steps_write_fields(model) do
            @test count_during(step) == 0      # (it goes on from a step outside)
            @test count_during(() -> foreach(_ -> step(), 1:3)) == 0

            # After somebody changed the clock, as a restart does
            model.clock.iteration += 1
            @test count_during(step) == 1
            model.clock.time += 1
            @test count_during(step) == 1
            @test count_during(step) == 0

            # After `set!` and after a restart of the model alone, though the clock stays the same, and after a step that ended with an error
            @test count_during(() -> set!(model; θ=300)) ≥ 1
            @test count_during(step) == 0
            state = deepcopy(Oceananigans.prognostic_state(model))
            @test count_during(() -> Oceananigans.restore_prognostic_state!(model, state)) == 1
            @test count_during(step) == 0
            # and when a callback has written and then failed, for whoever catches the error and goes on: once at the beginning, once after the callback
            fails(m) = error("a step that ends in the middle")
            @test count_during() do
                failing = [Callback(fails, IterationInterval(1); callsite=UpdateStateCallsite())]
                @test_throws ErrorException Oceananigans.TimeSteppers.update_state!(model, failing)
            end == 2
            @test_throws ErrorException step(callbacks = [Callback(fails, IterationInterval(1); callsite=UpdateStateCallsite())])
            @test count_during(step) == 1

            # After each callback inside of a step, once a stage, unless it only reads
            for callsite in (UpdateStateCallsite(), TendencyCallsite())
                fired = Ref(0)
                may_write(m) = (fired[] += 1; nothing)
                times = count_during(() -> step(callbacks = [Callback(may_write, IterationInterval(1); callsite)]))
                @test times == fired[] == 3
                @test count_during(() -> step(callbacks = [Callback(only_reads, IterationInterval(1); callsite)])) == 0
            end
        end

        # In a run: when it begins, and after each callback that may write. Not after the three that every simulation has (stop time, stop
        # iteration, wall time), and not after one that only reads
        run_steps(steps; callbacks...) = begin
            # (not until a time: the step that ended in the middle left a third of a second on the clock, and rounding makes one step more of it)
            simulation = Simulation(model; Δt=FT(1), stop_iteration=model.clock.iteration + steps, verbose=false)
            foreach(((name, (func, schedule)),) -> add_callback!(simulation, func, schedule isa Integer ? IterationInterval(schedule) : schedule; name), pairs(callbacks))
            run!(simulation)
        end
        writes(simulation) = (interior(simulation.model.temperature, 1, 1, 1) .= 300; nothing)
        first_iteration = model.clock.iteration
        @test count_during(() -> run_steps(4)) == 2
        @test model.clock.iteration == first_iteration + 4
        @test count_during(() -> run_steps(4; reads=(only_reads, 1))) == 2
        multiples_of_2 = count(iseven, model.clock.iteration+1:model.clock.iteration+4)
        @test count_during(() -> run_steps(4; writes=(writes, 2))) == 2 + multiples_of_2

        # After each question to a schedule that a user has written
        @test count_during(() -> run_steps(4; asked=(only_reads, simulation_model -> false))) == 2 + 4

        # After the `dynamics` of particles, which a user has written, unless they only read. They run once in each step, at its end
        for (dynamics, times) in ((:none, 0), (only_reads, 0), ((particles, model, Δt) -> nothing, 1))
            options = dynamics === :none ? (;) : (; dynamics)
            on_architecture(x) = Oceananigans.Architectures.on_architecture(default_arch, FT[x])
            particles = LagrangianParticles(; x=on_architecture(500), y=on_architecture(500), z=on_architecture(500), options...)
            model = with_notebook(AtmosphereModel(acoustic_grid; dynamics=CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300),
                                                  timestepper=:AcousticRungeKutta3, particles), Notebook(forgotten))
            set!(model; ρ=model.dynamics.reference_state.density, θ=300)
            time_step!(model, FT(1))
            only_steps_write_fields(model) do
                time_step!(model, FT(1))
                @test count_during(() -> foreach(_ -> time_step!(model, FT(1)), 1:3)) == 3 * times
            end
        end

        # In each step with a time stepper that doesn't know, also where nobody else writes
        model = with_notebook(AtmosphereModel(grid), Notebook(forgotten))
        only_steps_write_fields(model) do
            @test all(_ -> count_during(() -> time_step!(model, FT(0.01))) > 0, 1:3)
        end
    end

    @testset "TendencyCallsite modifies the tendencies AcousticRungeKutta3 applies" begin
        # A horizontally uniform rest state, so a uniform tendency is the only source:
        # after one step, ρu and ρc each equal c Δt. A stage that rebuilt the momentum tendency
        # after the callback would leave ρu at zero; firing it twice per stage would double ρc.
        acoustic_grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                                        x=(0, 1000), y=(0, 1000), z=(0, 1000),
                                        topology=(Periodic, Periodic, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        model = AtmosphereModel(acoustic_grid; dynamics, timestepper=:AcousticRungeKutta3, tracers=:ρc)
        set!(model; ρ=model.dynamics.reference_state.density, θ=300)

        c = FT(1e-3)
        Δt = FT(1)
        function add_tendency!(m)
            interior(m.timestepper.Gⁿ.ρu) .+= c
            interior(m.timestepper.Gⁿ.ρc) .+= c
            return nothing
        end

        callbacks = [Callback(add_tendency!, IterationInterval(1); callsite=TendencyCallsite())]
        time_step!(model, Δt; callbacks)

        ρu = model.momentum.ρu
        ρc = model.tracers.ρc
        @test isapprox(maximum(ρu), c * Δt)
        @test isapprox(minimum(ρu), c * Δt)
        @test isapprox(maximum(ρc), c * Δt)
        @test isapprox(minimum(ρc), c * Δt)
    end

    @testset "A TendencyCallsite callback keeps the tendency pass before DCMIP2016 Kessler" begin
        # Kessler rebuilds the tendencies after its update, through an `update_state!` that does
        # not forward the time stepper's callbacks, so the pass before it can be skipped only when
        # no callback needs it. Without the guard this callback would fire once less per step.
        acoustic_grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                                        x=(0, 1000), y=(0, 1000), z=(0, 1000),
                                        topology=(Periodic, Periodic, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        microphysics = DCMIP2016KesslerMicrophysics(FT)
        thermodynamic_constants = ThermodynamicConstants(FT; saturation_vapor_pressure=Breeze.Thermodynamics.TetensFormula(FT))
        model = AtmosphereModel(acoustic_grid; dynamics, microphysics, thermodynamic_constants, timestepper=:AcousticRungeKutta3)
        set!(model; ρ=model.dynamics.reference_state.density, θ=300)

        tendency_calls = Ref(0)
        count_tendency_call!(m) = (tendency_calls[] += 1; nothing)
        callbacks = [Callback(count_tendency_call!, IterationInterval(1); callsite=TendencyCallsite())]

        time_step!(model, FT(1); callbacks) # first step: one extra pass from `maybe_prepare_first_time_step!`
        @test tendency_calls[] == 4

        tendency_calls[] = 0
        time_step!(model, FT(1); callbacks) # one pass after each of the three stages
        @test tendency_calls[] == 3

        skip = Breeze.TimeSteppers.skip_pre_microphysics_tendencies
        update_state_callback = Callback(count_tendency_call!, IterationInterval(1); callsite=UpdateStateCallsite())
        @test skip(microphysics, 1, [])
        @test skip(microphysics, 1, [update_state_callback])
        @test !skip(microphysics, 1, callbacks)
        @test !skip(microphysics, 0, [])  # Kessler returns early and does not rebuild the tendencies
        @test !skip(microphysics, NaN, [])
        @test !skip(microphysics, Inf, [])
        @test !skip(nothing, 1, [])       # other schemes keep the pass
    end
end

@testset "AtmosphereModel FieldTimeSeries discovery [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                           x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Bounded, Bounded, Bounded))

    @testset "update_model_field_time_series! dispatches to AtmosphereModels method" begin
        model = AtmosphereModel(grid)
        m = which(update_model_field_time_series!, (typeof(model), Clock))
        @test m.module === Breeze.AtmosphereModels
        # A model with no embedded FTS still executes without error.
        update_model_field_time_series!(model, model.clock)
    end

    @testset "Embedded FTS is reachable via the model walk" begin
        # `(fields(model), model.forcing)` — the tuple the extension walks — must carry
        # an embedded `FieldTimeSeries` through `extract_field_time_series`.
        times = collect(FT(0):FT(1):FT(3))
        fts = FieldTimeSeries{Nothing, Center, Center}(grid, times)
        model = AtmosphereModel(grid)
        walked = extract_field_time_series((fields(model), model.forcing, fts))
        @test any(x -> x === fts, walked)
    end

    @testset "Chunked FTS Open BC advances through update_state!" begin
        # End-to-end: a partly-in-memory (chunked) FieldTimeSeries Open BC on momentum.
        # As the model steps past the in-memory window, `update_state!` must call
        # `update_model_field_time_series!` (the #719 extension) to slide the backend
        # window forward. Without the extension the call hits the no-op `::AbstractModel`
        # fallback and `backend.start` never moves.
        # Boundary *values* are not asserted: a memory-only chunked FTS has no parent
        # file to reload slices from, so data outside the initial window is unreliable —
        # the time-pointer advance is the #719 signal here.
        cgrid = RectilinearGrid(default_arch; size=(8, 8, 4),
                                x=(0, 1000), y=(0, 1000), z=(0, 200),
                                topology=(Bounded, Bounded, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature=FT(300),
                                        base_pressure=FT(1e5))

        times = [FT(0), FT(10), FT(20), FT(30)]
        fts = FieldTimeSeries{Nothing, Center, Center}(cgrid, times; backend=InMemory(2))
        for n in eachindex(times)
            set!(fts[n], (y, z) -> FT(n) / FT(10))   # small momenta, ~0.1–0.4
        end

        ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(fts))
        model = AtmosphereModel(cgrid; dynamics, boundary_conditions=(; ρu=ρu_bcs))
        set!(model; θ=FT(300), ρ=FT(1.17))

        start_before = fts.backend.start
        # Step past the first in-memory window (t > 10 needs a later chunk).
        time_step!(model, FT(12))
        @test model.clock.iteration == 1
        @test fts.backend.start > start_before          # update_model_field_time_series! fired
        @test !any(isnan, parent(model.momentum.ρu))
    end
end
