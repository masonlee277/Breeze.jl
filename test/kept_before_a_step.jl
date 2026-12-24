include(joinpath(@__DIR__, "setup.jl"))

#####
##### What is made from a field before a step shows the present state after it, also where a field takes turns with its start state
#####

using Breeze
using Breeze: BulkDrag
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.CompressibleEquations: CompressibleDynamics, SplitExplicitTimeDiscretization
using Breeze.TimeSteppers: is_cow_parent
using JLD2
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.OutputWriters: WindowedTimeAverage
using Oceananigans.Units: kilometers
using Test

FT = Float32
constants = ThermodynamicConstants(FT)
Δt = 3

function shared(f)
    AtmosphereModels.cow_scalar_swap!(true)
    try
        return f()
    finally
        AtmosphereModels.cow_scalar_swap!(false)
    end
end

bubble_grid() = RectilinearGrid(default_arch, FT; size = (12, 8), halo = (5, 5), x = (-6kilometers, 6kilometers), z = (0, 4kilometers),
                                topology = (Periodic, Flat, Bounded))

# A moist bubble in shear with a passive tracer, with or without fields that share memory with their start state
function sheared_bubble(share; grid = bubble_grid(), forcing = NamedTuple(), tracer_flux = nothing, kw...)
    weno = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)))
    boundary_conditions = isnothing(tracer_flux) ? NamedTuple() : (; ρc = FieldBoundaryConditions(bottom = tracer_flux))
    build() = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                              microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), tracers = :ρc, forcing,
                              boundary_conditions, momentum_advection = weno, scalar_advection = weno, kw...)
    model = share ? shared(build) : build()
    bubble(x, z) = exp(-(x^2 + (z - 1500)^2) / 1500^2)
    set!(model; ρ = (x, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, constants), θ = (x, z) -> 300 + 2bubble(x, z),
         qᵗ = (x, z) -> 0.018bubble(x, z), ρc = bubble, u = (x, z) -> 5 + z / 1000, w = (x, z) -> 5bubble(x, z) * sinpi(z / 4kilometers))
    return model
end

# The prognostic fields, and the velocity that shares memory with a copy of itself
state(model) = merge(prognostic_fields(model), (; w = model.velocities.w))
contents(model) = map(field -> Array(interior(field)), state(model))

# The states after each of some steps, for a model that shares nothing
function states_after_steps(model, steps)
    return map(1:steps) do _
        time_step!(model, Δt)
        contents(model)
    end
end

# What somebody may keep from a field: how it is made, and which part of the present contents it has to show
kinds = (interior        = (interior, identity),
         row             = (f -> interior(f, :, :, 2), a -> a[:, :, 2]),
         window          = (f -> interior(view(f, :, :, 2:3)), a -> a[:, :, 2:3]),
         view_of_parent  = (f -> view(parent(f), 6:17, 1:1, 6:5+size(f, 3)), identity),
         reshaped        = (f -> reshape(view(parent(f), 6:17, 1:1, 6:5+size(f, 3)), 12, :), a -> reshape(a, 12, :)),
         operation       = (f -> Field(2f), a -> 2a),
         average         = (f -> Field(Average(f, dims = 1)), a -> sum(a, dims = 1) / 12),
         moved           = (f -> on_architecture(architecture(f.grid), f), identity),
         moved_window    = (f -> on_architecture(architecture(f.grid), interior(f, :, :, 2)), a -> a[:, :, 2]))

present(kept::Field) = Array(interior(compute!(kept)))
present(kept) = Array(kept)

@testset "What is kept from a field before a step" begin
    steps = 4 # memories take turns every two or three
    expected = states_after_steps(sheared_bubble(false), steps)
    @test all(n -> expected[n] != expected[n+1], 1:steps-1)

    @testset "$kind" for (kind, (make, part)) in pairs(kinds)
        model = sheared_bubble(true)
        @test is_cow_parent(parent(model.moisture_density)) && is_cow_parent(parent(model.tracers.ρc))
        kept = map(make, state(model))
        for step in 1:steps
            time_step!(model, Δt)
            @test contents(model) == expected[step]
            for name in keys(kept)
                @test (name, present(kept[name])) == (name, part(expected[step][name])) ||
                      kind === :average && present(kept[name]) ≈ part(expected[step][name])
            end
        end
    end

    @testset "Output writers and averages over time" begin
        written(share) = mktempdir() do dir
            model = sheared_bubble(share)
            simulation = Simulation(model; Δt, stop_iteration = steps, verbose = false)
            outputs = merge(state(model), (; mean = Average(model.tracers.ρc, dims = 1), twice = 2model.momentum.ρu))
            for (name, schedule, options) in (("whole", IterationInterval(1), (;)), ("row", IterationInterval(1), (; indices = (:, :, 2))),
                                              ("averaged", AveragedTimeInterval(4Δt, window = 4Δt), (;)))
                simulation.output_writers[Symbol(name)] = JLD2Writer(model, outputs; schedule, filename = joinpath(dir, name), options...)
            end
            run!(simulation)
            return map(("whole", "row", "averaged")) do name
                jldopen(joinpath(dir, name * ".jld2")) do file
                    [file["timeseries/$output/$iteration"] for output in keys(outputs), iteration in keys(file["timeseries/t"])]
                end
            end
        end
        apart, together = written(false), written(true)
        @test size(apart[1], 2) == steps + 1 && size(apart[3], 2) >= 1
        @test all(map(isequal, apart, together))
    end

    @testset "Forcing and boundary conditions that depend on fields" begin
        options = (; forcing = (; ρc = Forcing((x, z, t, ρu, ρθ, ρc) -> 1f-6 * ρu * ρθ - 1f-2 * ρc, field_dependencies = (:ρu, :ρθ, :ρc))),
                     tracer_flux = FluxBoundaryCondition((x, t, ρc) -> -1f-1 * ρc, field_dependencies = :ρc))
        with_forcing = states_after_steps(sheared_bubble(false; options...), steps)
        @test with_forcing != expected
        @test states_after_steps(sheared_bubble(true; options...), steps) == with_forcing
    end

    # The second model reads a field of the first one, which steps on
    @testset "A second model that reads $kind of the first" for (kind, read) in
            pairs((; field = f -> Relaxation(rate = FT(1e-1), target = f),
                     interior = f -> Forcing((i, j, k, grid, clock, fields, target) -> @inbounds(1f-1 * (target[i, j, k] - fields.ρc[i, j, k])),
                                             discrete_form = true, parameters = interior(f))))
        function coupled(share)
            first_model = sheared_bubble(share)
            second_model = sheared_bubble(share; forcing = (; ρc = read(first_model.tracers.ρc)))
            time_step!(first_model, Δt)     # so that the two aren't in step
            return map(1:steps) do step
                time_step!(first_model, Δt)
                isodd(step) || time_step!(first_model, Δt)
                time_step!(second_model, Δt)
                contents(second_model)
            end
        end
        apart = coupled(false)
        @test apart[end].ρc != expected[end].ρc
        @test coupled(true) == apart
    end

    @testset "A field that is handed to the model" begin
        grid = bubble_grid()
        moisture_density = CenterField(grid)
        model = sheared_bubble(true; grid, moisture_density)
        for step in 1:steps
            time_step!(model, Δt)
            @test Array(interior(moisture_density)) == Array(interior(model.moisture_density)) == expected[step].ρqᵉ
        end
    end
end
