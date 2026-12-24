include(joinpath(@__DIR__, "setup.jl"))

#####
##### A cell without ice asks all its questions at once (`ask_at_once`), and gets the answers that it gets one after the other
#####

using Breeze, Oceananigans, Test
using Breeze.Thermodynamics: PlanarLiquidSurface, dry_air_gas_constant, saturation_specific_humidity
using Random: MersenneTwister

const AM = Breeze.AtmosphereModels
const PPP = Breeze.Microphysics.PredictedParticleProperties

function storm_and_stage(FT, rng)
    grid = RectilinearGrid(CPU(), FT; size = (32, 16, 8), halo = (5, 5, 5), x = (0, 32000), y = (0, 16000), z = (0, 16000),
                           topology = (Periodic, Periodic, Bounded))
    thermodynamic_constants = Breeze.Thermodynamics.ThermodynamicConstants(FT)
    microphysics = PPP.PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants, microphysics)

    μ = model.microphysical_fields
    names = keys(PPP.p3_warm_tendency_fields(model.timestepper.Gⁿ, microphysics))
    fields() = NamedTuple{names}(Tuple(CenterField(grid) for _ in names))
    start, G = fields(), fields()
    now = NamedTuple{names}(Tuple(name === :ρqᵛ ? model.moisture_density : μ[name] for name in names))
    plant_cells!(rng, model, start, now, G, FT)
    return model, AM.StageStart(start, now, true, FT(8/3)), G
end

# Most cells are dry. The others have water or numbers of any size and sign, now, at the start of the stage or in a tendency, and vapor
# on both sides of saturation
function plant_cells!(rng, model, start, now, G, FT)
    (; grid, dynamics, formulation, temperature, thermodynamic_constants) = model
    ρ, p, qᵛ = AM.total_density(dynamics), AM.dynamics_pressure(dynamics), model.microphysical_fields.qᵛ
    amount(name) = FT(rand(rng, (-1, 1, 1)) * exp10(name in (:ρnʳ, :ρnⁱ) ? 8rand(rng) - 3 : -18rand(rng) - 3))

    for k in 1:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
        temperature[i, j, k] = T = FT(195 + 105rand(rng))
        p[i, j, k] = FT(1e4 + 9e4 * rand(rng))
        ρ[i, j, k] = p[i, j, k] / (FT(dry_air_gas_constant(thermodynamic_constants)) * T)
        formulation.potential_temperature[i, j, k] = T * (FT(1e5) / p[i, j, k])^FT(0.286)
        saturated = saturation_specific_humidity(T, ρ[i, j, k], thermodynamic_constants, PlanarLiquidSurface())
        qᵛ[i, j, k] = FT(rand(rng, (rand(rng), 1 + 0.01 * randn(rng)))) * saturated
        now.ρqᵛ[i, j, k] = ρ[i, j, k] * qᵛ[i, j, k]
        start.ρqᵛ[i, j, k] = now.ρqᵛ[i, j, k] * FT(1 + 0.02 * rand(rng, (0, randn(rng))))
        for name in filter(!=(:ρqᵛ), keys(G))
            rand(rng) < 0.08 && (now[name][i, j, k] = amount(name))
            rand(rng) < 0.08 && (start[name][i, j, k] = amount(name))
            rand(rng) < 0.08 && (G[name][i, j, k] = amount(name) / 100)
        end
    end
    return nothing
end

# The questions of `ask_at_once` one after the other, as the kernel asks them without it
function ask_one_by_one(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ_field, temperature, stage, G)
    ρ, T, qᵛ = ρ_field[i, j, k], temperature[i, j, k], μ.qᵛ[i, j, k]
    PPP.p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G) && return true
    is_clear = T <= PPP.p3_ice_temperature_gate(p3.process_rates) ||
               first(PPP.p3_clear_liquid_state(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G))
    return is_clear, AM.stage_remainder(i, j, k, G.ρnʳ, stage, Val(:ρnʳ)), AM.stage_remainder(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ))
end

function ask_together(args...)
    needs_ice, answers... = PPP.ask_at_once(args...)
    return needs_ice || answers
end

function answers(ask, model, stage, G, lines...)
    (; grid, formulation, dynamics, temperature, thermodynamic_constants) = model
    p3 = PPP.warm_only_p3(model.microphysics)
    μ = PPP.p3_warm_microphysical_fields(model.microphysics, model.microphysical_fields)
    ρ = AM.total_density(dynamics)
    return map(CartesianIndices(size(grid))) do cell
        ask(Tuple(cell)..., grid, p3, μ, formulation, dynamics, thermodynamic_constants, ρ, temperature, stage, G, lines...)
    end
end

@testset "P3 asks all questions about a cell without ice at once [$FT]" for FT in all_float_types()
    rng = MersenneTwister(199)
    for _ in 1:4
        model, stage, G = storm_and_stage(FT, rng)
        today = answers(ask_one_by_one, model, stage, G)
        @test all(today .=== answers(ask_together, model, stage, G))
        # Every answer occurs
        @test count(==(true), today) > 100
        @test all(is_clear -> count(answer -> answer !== true && answer[1] == is_clear, today) > 100, (true, false))

        # Stages that start from what is there now, without or with the memory of the start, and tendencies held apart
        apart = map(field -> set!(similar(field), 2 .* interior(field)), G)
        for other in (AM.StageStart(stage.initial, stage.current, false, stage.Δt), AM.StageStart(nothing, stage.current, false, stage.Δt),
                      AM.StageStart(stage.initial, stage.current, true, stage.Δt, apart))
            @test all(answers(ask_one_by_one, model, other, G) .=== answers(ask_together, model, other, G))
        end

        # A stage that begins with what is there now gives other answers
        present = AM.StageStart(stage.current, stage.current, true, stage.Δt)
        @test count(today .!== answers(ask_together, model, present, G)) > 100
    end
end

# Takes the water that is there now, and its tendencies, out of every second line. Returns the words that say which lines still have some
function dry_lines!(stage, G)
    lines = zeros(UInt32, 1, 1, 16)
    for j in 1:16, k in 1:8
        if isodd(j + k)
            lines[1, 1, j] |= UInt32(1) << (k - 1)
        else
            foreach(name -> (interior(stage.current[name])[:, j, k] .= 0; interior(G[name])[:, j, k] .= -0.0), map(PPP.name_of, PPP.WATER))
        end
    end
    return lines
end

@testset "A line without water asks only what the stage starts from [$FT, from the start of the step: $from_initial]" for FT in all_float_types(), from_initial in (true, false)
    model, stage, G = storm_and_stage(FT, MersenneTwister(164))
    lines = dry_lines!(stage, G)
    stage = AM.StageStart(stage.initial, stage.current, from_initial, stage.Δt)
    today = answers(ask_one_by_one, model, stage, G)
    @test all(today .=== answers(ask_together, model, stage, G, lines))
    @test count(today .!== answers(ask_together, model, stage, G, zero(lines))) > 100       # with all lines called dry
    # What was there at the start matters if the stage starts from it, and otherwise nobody asks
    nothing_begun = AM.StageStart(map(zero ∘ interior, stage.initial), stage.current, from_initial, stage.Δt)
    @test (count(today .!== answers(ask_together, model, nothing_begun, G, lines)) > 100) == from_initial
end
