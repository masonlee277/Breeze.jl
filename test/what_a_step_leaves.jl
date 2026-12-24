include(joinpath(@__DIR__, "setup.jl"))

#####
##### What a step leaves to the next one (`F227`), and who computes it if somebody else comes in between
#####

using Breeze
using Breeze.CompressibleEquations: CompressibleEquations, CompressibleDynamics, NoDivergenceDamping, SplitExplicitTimeDiscretization
using Oceananigans
using Oceananigans: UpdateStateCallsite, prognostic_fields, prognostic_state, restore_prognostic_state!
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.TimeSteppers: complete_fields!, fields_were_written!, finish_step!, left_something, only_steps_write_fields
using Oceananigans.Units: kilometers
using Test

const FT = Float32

# A moist bubble in shear, with an updraft
function moist_bubble(; topology = (Periodic, Periodic, Bounded), options...)
    flat = topology[2] === Flat
    grid = RectilinearGrid(default_arch, FT; size = flat ? (12, 8) : (12, 10, 8), halo = flat ? (5, 5) : (5, 5, 5), x = (-6kilometers, 6kilometers),
                           (flat ? (;) : (; y = (-6kilometers, 6kilometers)))..., z = (0, 4kilometers), topology)
    advection = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; options...); reference_potential_temperature = 300),
                            microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), advection)
    bubble(x, y, z) = exp(-(x^2 + y^2 + (z - 1500)^2) / 1500^2)
    on_grid(f) = flat ? (x, z) -> f(x, 0, z) : f
    set!(model; ρ = on_grid((x, y, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, ThermodynamicConstants(FT))),
         θ = on_grid((x, y, z) -> 300 + 2bubble(x, y, z)), qᵗ = on_grid((x, y, z) -> 0.018bubble(x, y, z)), u = on_grid((x, y, z) -> 5 + z / 1000),
         w = on_grid((x, y, z) -> 5bubble(x, y, z) * sinpi(z / 4kilometers)))
    return model
end

@testset "Held off, the switch changes nothing" begin
    steps(model) = only_steps_write_fields(model; nobody_reads = true) do
        all(1:3) do _
            time_step!(model, 3)
            !left_something(model.timestepper.last_step)
        end
    end
    withenv("AEOLUS_INFRA_ENABLE" => "F227") do
        @test @test_logs (:warn, r"F227 is listed and changes nothing") match_mode=:any steps(moist_bubble())
    end
end

@eval Breeze.TimeSteppers may_leave_work_to_next_step() = true

@testset "A step leaves to the next one what its first stage computes in one launch with its start" begin
    leaving(f) = withenv(f, "AEOLUS_INFRA_ENABLE" => "F227")
    what_is_left(model) = (model.dynamics.dry_mass_fraction..., model.timestepper.substepper.transport_density_tendency)
    leaves(model) = left_something(model.timestepper.last_step)
    named(model) = merge(NamedTuple(prognostic_fields(model)), (; model.velocities...),
                         NamedTuple(Symbol(:mean_, name) => field for (name, field) in pairs(model.timestepper.substepper.time_averaged_velocities)),
                         NamedTuple{(:fraction_x, :fraction_y, :fraction_z, :tendency)}(what_is_left(model)))
    values_of(model) = map(field -> (; whole = Array(parent(field)), inside = Array(interior(field))), named(model))

    # The names of the arrays with other bits, and where they are
    differing(a, b) = [(name, all(a[name].inside .=== b[name].inside) ? "only in the halos" : "inside", count(a[name].whole .!== b[name].whole))
                       for name in keys(a) if !all(a[name].whole .=== b[name].whole)]

    # Where today's launches write, halos included
    function written_cells(model)
        fields = map(parent, what_is_left(model))
        before = map(copy, fields)
        foreach(field -> fill!(field, NaN), fields)
        finish_step!(model.timestepper.last_step, model.clock, true)
        complete_fields!(model)
        written = map(field -> .!isnan.(field), fields)
        foreach(copyto!, fields, before)
        return written
    end

    # A step, and NaN in all that it has left
    function step!(model; kw...)
        time_step!(model, 3; kw...)
        leaves(model) || return false
        foreach((field, written) -> parent(field) .= ifelse.(written, FT(NaN), parent(field)), what_is_left(model), cells)
        return true
    end

    cells = written_cells(moist_bubble())
    @test all(written -> count(written) ≥ 12 * 10 * 8, cells) && count(first(cells)) > 12 * 10 * 8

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
             ("after a restart", restarts!), ("after another promise", model -> only_steps_write_fields(() -> step!(model), model; nobody_reads = true)),
             ("after a run with a callback that writes", model -> runs!(model, more_air!)),
             ("after a run with a callback that makes steps", model -> runs!(model, makes_steps!)))
        found = map((false, true)) do left
            model = moist_bubble()
            steps() = only_steps_write_fields(model; nobody_reads = true) do
                @test all(_ -> step!(model) == left, 1:2)
                between!(model)
                @test all(_ -> step!(model) == left, 1:2)
            end
            left ? leaving(steps) : steps()
            @test !leaves(model)
            @test all(field -> all(isfinite, interior(field)), (prognostic_fields(model)..., what_is_left(model)...))
            values_of(model)
        end
        @test isempty(differing(found...))      # (halos that nobody fills hold NaN in both)
    end

    @testset "Where nothing is left" begin
        nothing_left(model; kw...) = leaving(() -> !step!(model; kw...))
        inside(f, model; nobody_reads = true) = only_steps_write_fields(() -> f(model), model; nobody_reads)
        model = moist_bubble()
        @test nothing_left(model)
        reads(model) = nothing
        @test inside(model -> nothing_left(model; callbacks = [Callback(reads, IterationInterval(1); callsite = UpdateStateCallsite())]), model)
        @test inside(model -> !step!(model), model)
        @test inside(nothing_left, model; nobody_reads = false)
        @test !inside(nothing_left, model)
        @test inside(nothing_left, moist_bubble(topology = (Bounded, Periodic, Bounded)))
        # Whoever writes before what was left is there, is told
        @test_throws ArgumentError inside(model -> (nothing_left(model); more_air!(model); fields_were_written!(model)), model)
    end
end

@testset "Held off, F225 changes nothing" begin
    start = CompressibleEquations.KnownStart{true}()
    withenv("AEOLUS_INFRA_ENABLE" => "F225") do
        @test @test_logs (:warn, r"F225 is listed and changes nothing") !CompressibleEquations.steps_with_start(start, (:slow,))
    end
end

@eval Breeze.CompressibleEquations may_step_with_start() = true

# The first horizontal step of a stage in the launch that starts it (`F225`), with what a step leaves to the next one and without it
@testset "The first horizontal step at the start of a stage" begin
    everything(model) = (; merge(prognostic_fields(model), model.velocities)...,
                         (Symbol(:mean_, name) => field for (name, field) in pairs(model.timestepper.substepper.time_averaged_velocities))...,
                         (Symbol(:G_, name) => field for (name, field) in pairs(model.timestepper.Gⁿ))...)

    function after_steps(switches; steps = 4, options...)
        withenv("AEOLUS_INFRA_ENABLE" => switches) do
            model = moist_bubble(; options...)
            only_steps_write_fields(() -> foreach(_ -> time_step!(model, 3), 1:steps), model; nobody_reads = true)
            map(field -> Array(parent(field)), everything(model))
        end
    end

    same(a, b) = [name for name in keys(a) if !all(a[name] .=== b[name])]

    # Which launches a first stage starts with
    function steps_with_start(switches; options...)
        model = moist_bubble(; options...)
        start = CompressibleEquations.known_start(model, nothing, Val(true))
        before = CompressibleEquations.starts_in_one_launch(model.timestepper.substepper, model) ? (:slow,) : ()
        return withenv(() -> CompressibleEquations.steps_with_start(start, before), "AEOLUS_INFRA_ENABLE" => switches)
    end

    @testset "$name" for (name, options) in (("as it is by default", (;)), ("without damping", (; damping = NoDivergenceDamping())), ("with one substep", (; substeps = 1)),
                                             ("with an odd number of substeps", (; substeps = 5)), ("in a slice", (; topology = (Periodic, Flat, Bounded))))
        @test steps_with_start("F225"; options...) && !steps_with_start(""; options...)
        today = after_steps(""; options...)
        @test all(name -> all(isfinite, today[name]), (:ρu, :ρv, :ρw, :ρᵈ))
        @test isempty(same(after_steps("F225"; options...), today))
        @test isempty(same(after_steps("F225,F227"; options...), today))
    end

    @test !steps_with_start("F225"; topology = (Bounded, Periodic, Bounded))
    @test CompressibleEquations.known_start(moist_bubble(), nothing, Val(false)) isa CompressibleEquations.KnownStart{false}      # (a stage behind another one)
end
