include(joinpath(@__DIR__, "setup.jl"))

#####
##### Which cells need the rates of ice? A stage that began with more vapor than the cell has now (`asks_about_start_vapor`)
#####
##### A storm can't show a mistake here: few of its cells lie at the edge. So these cells are planted there.
#####

using Breeze, Oceananigans, Test
using Breeze.Thermodynamics: MoistureMassFractions, PlanarLiquidSurface, density, dry_air_gas_constant, saturation_specific_humidity,
                             vapor_gas_constant

const AM = Breeze.AtmosphereModels
const PPP = Breeze.Microphysics.PredictedParticleProperties

# A small deterministic generator, as in `predicted_particle_properties_positivity.jl`
mutable struct UniformNumbers
    state :: UInt64
end

function uniform!(generator::UniformNumbers)
    generator.state = generator.state * 6364136223846793005 + 1442695040888963407
    return (generator.state >> 11) / 2^53
end

signed!(generator) = 2 * uniform!(generator) - 1

function small_storm(FT; options...)
    grid = RectilinearGrid(CPU(), FT; size = (32, 16, 8), halo = (5, 5, 5), x = (0, 32000), y = (0, 16000), z = (0, 16000),
                           topology = (Periodic, Periodic, Bounded))
    thermodynamic_constants = Breeze.Thermodynamics.ThermodynamicConstants(FT)
    microphysics = PPP.PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants, options...)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300)
    return AtmosphereModel(grid; dynamics, thermodynamic_constants, microphysics)
end

# Dry cells, from the coldest to the warmest. In half of them, the vapor that the stage began with, with its latent heat, reaches
# saturation up to a few last digits, on both sides. Some hold numbers without mass, some condensate.
function plant_cells!(rng, model, start, G, FT)
    (; grid, formulation, dynamics) = model
    constants, μ = model.thermodynamic_constants, model.microphysical_fields
    ρ, T, p = AM.total_density(dynamics), model.temperature, AM.dynamics_pressure(dynamics)
    Rᵈ, Rᵛ = FT(dry_air_gas_constant(constants)), FT(vapor_gas_constant(constants))
    others = filter(!=(:ρqᵛ), keys(G))
    foreach(name -> (parent(μ[name]) .= 0; parent(start[name]) .= 0; parent(G[name]) .= 0), others)

    for k in 1:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
        T[i, j, k] = Tᵢ = FT(195 + 105 * uniform!(rng))
        p[i, j, k] = pᵢ = FT(Tᵢ > 260 ? 7e4 + 3e4 * uniform!(rng) : 1e4 + 9e4 * uniform!(rng))
        formulation.potential_temperature[i, j, k] = Tᵢ * (FT(1e5) / pᵢ)^FT(0.286)
        ρ[i, j, k] = ρᵢ = pᵢ / (Rᵈ * Tᵢ)
        qᵛ⁺ = saturation_specific_humidity(Tᵢ, ρᵢ, constants, PlanarLiquidSurface())
        μ.qᵛ[i, j, k] = qᵛ = FT(uniform!(rng) < 0.5 ? 1 - 10.0^(-7 + 6 * uniform!(rng)) : uniform!(rng)) * qᵛ⁺

        𝒰 = AM.diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, MoistureMassFractions(qᵛ, zero(FT), zero(FT)))
        qᵛ⁺ˡ = saturation_specific_humidity(Tᵢ, density(𝒰, constants, Tᵢ), constants, PlanarLiquidSurface())
        ξˡ = PPP.liquid_psychrometric_correction(constants, PPP.vaporization_latent_heat(constants, Tᵢ), qᵛ⁺ˡ, Rᵛ, Tᵢ)
        to_the_edge = (qᵛ⁺ˡ - qᵛ) / ξˡ * ρᵢ
        more = uniform!(rng) < 0.5 ? to_the_edge * FT(1 + 10.0^(-7 + 3 * uniform!(rng)) * signed!(rng)) : to_the_edge * FT(2 * uniform!(rng))
        model.moisture_density[i, j, k] = ρqᵛ = ρᵢ * qᵛ
        start.ρqᵛ[i, j, k] = ρqᵛ + max(0, more)
        G.ρqᵛ[i, j, k] = FT(1e-8 * signed!(rng))

        uniform!(rng) < 0.1 && (μ.ρnʳ[i, j, k] = FT(1e3 * uniform!(rng)))
        uniform!(rng) < 0.1 && (μ.ρnⁱ[i, j, k] = FT(1e3 * uniform!(rng)))
        uniform!(rng) < 0.1 && (start.ρnⁱ[i, j, k] = FT(1e3 * uniform!(rng)))
        uniform!(rng) < 0.05 && (μ[rand_mass(rng)][i, j, k] = FT(10.0^(-12 + 8 * uniform!(rng))))
    end
    return nothing
end

rand_mass(rng) = (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ)[1 + floor(Int, 4 * uniform!(rng))]

# What the ballot and the two kernels do, cell by cell. Returns which cells took the rates of ice
function add_tendencies!(G, model, stage)
    (; grid, formulation, dynamics) = model
    p3, constants, μ = model.microphysics, model.thermodynamic_constants, model.microphysical_fields
    ρ, T, velocities = AM.total_density(dynamics), model.temperature, (; w = model.velocities.w)
    warm(fields) = PPP.p3_warm_tendency_fields(fields, p3)
    ice_μ, ice_p3 = PPP.p3_process_rate_fields(p3, μ), PPP.p3_kernel_microphysics(p3)
    warm_μ, warm_p3 = PPP.p3_warm_microphysical_fields(p3, μ), PPP.warm_only_p3(p3)
    warm_G, warm_stage = warm(G), AM.StageStart(warm(stage.initial), warm(stage.current), stage.from_initial, stage.Δt)
    needs_ice = falses(size(grid))

    for k in 1:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
        ρᵢ, Tᵢ, qᵛ = ρ[i, j, k], T[i, j, k], warm_μ.qᵛ[i, j, k]
        needs_ice[i, j, k] = PPP.p3_cell_needs_ice(i, j, k, grid, warm_p3, warm_μ, formulation, dynamics, constants, ρᵢ, Tᵢ, qᵛ, warm_stage, warm_G)
        if needs_ice[i, j, k]
            PPP.add_p3_cell_tendencies!(i, j, k, G, stage, ice_μ, formulation, dynamics, grid, constants, ice_p3, ρ, T, velocities, nothing)
        else
            PPP.add_p3_warm_or_clear_tendencies!(i, j, k, warm_G, warm_stage, warm_μ, formulation, dynamics, grid, constants, warm_p3, ρ, T,
                                                 velocities, nothing, ρᵢ, Tᵢ, qᵛ)
        end
    end
    return needs_ice
end

# In how many cells the sharper question gives another value than today's (`-0.0 == 0.0`), only another sign of zero, and how many leave the ice
function sharper_against_today(model, stages)
    values_differ = signs_differ = leave = 0
    for (; stage, G, before, plant!) in stages
        plant!()
        Core.eval(PPP, :(asks_about_start_vapor() = false))
        today_needs = Base.invokelatest(add_tendencies!, G, model, stage)
        today = map(g -> copy(interior(g)), G)
        foreach((g, b) -> interior(g) .= b, G, before)
        Core.eval(PPP, :(asks_about_start_vapor() = true))
        needs = Base.invokelatest(add_tendencies!, G, model, stage)
        Core.eval(PPP, :(asks_about_start_vapor() = false))
        other_value, other_sign = falses(size(needs)), falses(size(needs))
        for (a, g) in zip(today, G)
            other_value .|= .!(a .== interior(g))
            other_sign .|= a .!== interior(g)
        end
        values_differ += count(other_value); signs_differ += count(other_sign .& .!other_value); leave += count(today_needs .& .!needs)
        @test !any(needs .& .!today_needs)
    end
    return (; values_differ, signs_differ, leave)
end

function planted_stages(model, FT, rounds)
    names = keys(PPP.p3_tendency_fields(model.timestepper.Gⁿ, model.microphysics))
    fields() = NamedTuple{names}(Tuple(CenterField(model.grid) for _ in names))
    current = merge((; ρqᵛ = model.moisture_density), NamedTuple{filter(!=(:ρqᵛ), names)}(Tuple(model.microphysical_fields[n] for n in names if n != :ρqᵛ)))
    start, G = fields(), fields()
    return map(1:rounds) do round
        plant!() = plant_cells!(UniformNumbers(149 + round), model, start, G, FT)
        plant!()
        stage = AM.StageStart(start, NamedTuple{names}(current), true, FT((8/3, 4, 8)[mod1(round, 3)]))
        (; stage, G, before = map(g -> copy(interior(g)), G), plant!)
    end
end

# The question with a mistake in it: without the vapor of the start, or without its latent heat
plant_fault!(FT, excess) = Core.eval(PPP, :(
    @inline function start_vapor_stays_dry(i::Int, j::Int, k::Int, p3, μ, constants, ρ::$FT, T, qᵛ, qᵛ⁺ˡ, Δρqᵛ)
        no_numbers = (μ.ρnʳ[i, j, k] == 0) & (μ.ρnⁱ[i, j, k] == 0)
        ξˡ = liquid_psychrometric_correction(constants, vaporization_latent_heat(constants, T), qᵛ⁺ˡ, $FT(vapor_gas_constant(constants)), T)
        return no_numbers & ($excess <= 0)
    end))

@testset "Dry cells leave the rates of ice with the same tendencies [$FT]" for FT in all_float_types() # the edge lies in other digits
    model = small_storm(FT)
    stages = planted_stages(model, FT, 3)
    result = sharper_against_today(model, stages)
    @test result.values_differ == 0
    @test result.leave > 1000
    # Only a cell that takes the other way may have another sign of zero (none here: a storm with -0.0 in its fields has them)
    @test result.signs_differ <= result.leave

    for excess in (:(qᵛ - qᵛ⁺ˡ), :(qᵛ - qᵛ⁺ˡ + Δρqᵛ / ρ))
        plant_fault!(FT, excess)
        @test sharper_against_today(model, stages).values_differ > 0
        Base.delete_method(only(m for m in methods(PPP.start_vapor_stays_dry) if m.sig.parameters[2] === Int))
    end

    # By type, today's question stays where the full rates see more than the vapor
    Core.eval(PPP, :(asks_about_start_vapor() = true))
    p3 = model.microphysics
    aerosol = PPP.PredictedParticlePropertiesMicrophysics(FT; aerosol = PPP.AerosolActivation(PPP.AerosolMode(FT)))
    @test Base.invokelatest(PPP.asks_about_start_vapor, p3)
    @test !Base.invokelatest(PPP.asks_about_start_vapor, aerosol)
    Core.eval(PPP, :(asks_about_start_vapor() = false))
end
