include(joinpath(@__DIR__, "setup.jl"))

#####
##### P3 remembers from one stage to the next which lines of its diagnosed fields hold nothing, and how fast something falls there. In a `run!`,
##### a schedule or the `dynamics` of particles may be a function of a user that writes into these fields
#####

using Breeze
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticlePropertiesMicrophysics, sparse_warp_sedimentation, sparse_warp_sedimentation!
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.TimeSteppers: may_write_fields, only_steps_write_fields, remembers_fields
using Oceananigans.Utils: supports_warp_compaction
using Test

const FT = Float32

# Rain and vapor in the lowest level only, and warm air. A stage carries them up by one level at most, so in 4 steps they get to level 13,
# and above there is neither ice nor vapor from which it could grow
function small_storm(; options...)
    grid = RectilinearGrid(default_arch, FT; size = (64, 8, 16), halo = (5, 5, 5), x = (0, 64000), y = (0, 8000), z = (0, 16000),
                           topology = (Periodic, Periodic, Bounded))
    thermodynamic_constants = ThermodynamicConstants(FT)
    microphysics = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants, microphysics, options...)
    lowest(z) = z < 1000
    set!(model; ρ = model.dynamics.reference_state.density, θ = (x, y, z) -> 300 + z / 200, u = 10, qᵛ = (x, y, z) -> lowest(z) ? 5e-3 : 0,
         qʳ = (x, y, z) -> lowest(z) ? 3e-4 : 0, nʳ = (x, y, z) -> lowest(z) ? 700 : 0)
    return model
end

# After the second step, into lines that hold nothing: ice, and its fall speed
function writes_after_step_2(model)
    model.clock.iteration == 2 || return false
    interior(model.microphysical_fields.qⁱ, 5:5, 2:2, 15:15) .= 1e-3
    interior(model.microphysical_fields.wⁱ, 5:5, 2:2, 15:16) .= -20
    return false
end

only_reads(simulation) = nothing
Oceananigans.TimeSteppers.may_write_fields(::typeof(only_reads)) = false

schedule_that_writes() = (; schedule = writes_after_step_2)

function particles_that_write()
    position(x) = on_architecture(default_arch, FT[x])
    dynamics(particles, model, Δt) = writes_after_step_2(model)
    return (; particles = LagrangianParticles(; x = position(1000), y = position(1000), z = position(1000), dynamics))
end

# The fields after 4 steps, which `make_steps` makes
function after_4_steps(make_steps; schedule = IterationInterval(1), options...)
    model = small_storm(; options...)
    @test remembers_fields(model) == supports_warp_compaction(default_arch)
    simulation = Simulation(model; Δt = 2, stop_iteration = 4, verbose = false)
    add_callback!(simulation, only_reads, schedule)
    make_steps(simulation)
    @test model.clock.iteration == 4
    return map(field -> Array(interior(field)), Oceananigans.fields(model))
end

differing(a, b) = [name => count(a[name] .!== b[name]) for name in keys(a) if !all(a[name] .=== b[name])]

# In a run nobody writes but whom it calls. A step outside of a run relies on nothing
in_a_run(simulation) = run!(simulation)
step_by_step(simulation) = foreach(_ -> time_step!(simulation), 1:4)

function nobody_tells(simulation)
    only_steps_write_fields(simulation.model) do
        for _ in 1:4
            time_step!(simulation.model, 2)
            writes_after_step_2(simulation.model)
        end
    end
end

@testset "A function of a user writes into what P3 has diagnosed" begin
    before = sparse_warp_sedimentation()
    sparse_warp_sedimentation!(true)
    try
        withenv("AEOLUS_INFRA_ENABLE" => "F141,F144,F210") do
            # The test can see it: here somebody has promised not to write
            if supports_warp_compaction(default_arch)
                found = differing(after_4_steps(nobody_tells), after_4_steps(step_by_step; schedule_that_writes()...))
                @test :qⁱ in first.(found)
            end

            for options in (schedule_that_writes, particles_that_write)
                @testset "$options" begin
                    reference = after_4_steps(step_by_step; options()...)
                    @test all(field -> all(isfinite, field), reference)
                    @test isempty(differing(after_4_steps(in_a_run; options()...), reference))
                end
            end
        end
    finally
        sparse_warp_sedimentation!(before)
    end
end
