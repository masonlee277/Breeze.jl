include(joinpath(@__DIR__, "setup.jl"))

#####
##### The rates of P3 are the same, bit by bit, where they ask first which parts are read (`ask_first`)
#####

using Breeze
using KernelAbstractions: @kernel, @index
using Oceananigans.Architectures: device, on_architecture
using Breeze.Thermodynamics: ThermodynamicConstants, MoistureMassFractions, LiquidIcePotentialTemperatureState,
                             PlanarLiquidSurface, saturation_specific_humidity, density, with_temperature
using Test

const PPP = Breeze.Microphysics.PredictedParticleProperties

# A small deterministic generator, as in `predicted_particle_properties_positivity.jl`: a test dependency less
mutable struct UniformNumbers
    state :: UInt64
end

function uniform!(generator::UniformNumbers)
    generator.state = generator.state * 6364136223846793005 + 1442695040888963407
    return (generator.state >> 11) / 2^53
end

pick!(generator, choices) = choices[1 + floor(Int, length(choices) * uniform!(generator))]
signed!(generator) = 4 * uniform!(generator) - 2

# Nothing, a mass at (or next to) a threshold of the scheme, a negative remainder of advection, or any amount
function random_amount(rng, FT, thresholds, exponents)
    kind = uniform!(rng)
    kind < 0.25 && return zero(FT)
    kind < 0.40 && return pick!(rng, (prevfloat, identity, nextfloat))(FT(pick!(rng, thresholds)))
    kind < 0.47 && return -FT(10^(-16 + 8 * uniform!(rng)))
    return FT(10^(exponents[1] + (exponents[2] - exponents[1]) * uniform!(rng)))
end

# The arguments of `compute_p3_process_rates` for a cell. Mass and number don't know of each other, so there is
# number without mass, water on ice without ice, and rime without ice.
function random_cell(rng, p3, constants, FT)
    (; freezing_temperature, homogeneous_freezing_temperature, autoconversion_threshold,
       tiny_mass_evaporation_threshold) = p3.process_rates
    masses = (p3.minimum_mass_mixing_ratio, tiny_mass_evaporation_threshold, autoconversion_threshold)
    mass() = random_amount(rng, FT, masses, (-15, -2))
    number() = random_amount(rng, FT, (p3.minimum_number_mixing_ratio,), (-2, 8))

    temperatures = (freezing_temperature, homogeneous_freezing_temperature)
    T = uniform!(rng) < 0.2 ? pick!(rng, (prevfloat, identity, nextfloat))(FT(pick!(rng, temperatures))) : FT(200 + 105 * uniform!(rng))
    qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ = mass(), mass(), mass(), mass(), mass()
    # Ice and its coat of water that reach the smallest mass only together
    uniform!(rng) < 0.02 && (qⁱ = qʷⁱ = FT(p3.minimum_mass_mixing_ratio) / 2)
    p = FT(2e4 + 8e4 * uniform!(rng))
    state(qᵛ) = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), MoistureMassFractions(qᵛ, qᶜˡ + qʳ + qʷⁱ, qⁱ),
                                                                    FT(1e5), p), T, constants)
    qᵛ⁺ = saturation_specific_humidity(T, density(state(zero(FT)), constants), constants, PlanarLiquidSurface())
    qᵛ = min(FT(0.4 + 0.8 * uniform!(rng)) * qᵛ⁺, FT(0.05))
    𝒰 = state(qᵛ)
    ρ = density(𝒰, constants)
    ℳ = PPP.P3MicrophysicalState(qᶜˡ, FT(p3.cloud.number_concentration), qʳ, number(), qⁱ, number(), qᶠ,
                                 max(0, qᶠ) / FT(50 + 900 * uniform!(rng)), qʷⁱ, zero(FT), FT(1e9), FT(signed!(rng)))

    remainder(q) = q * FT(2 * uniform!(rng))
    Δt = FT(pick!(rng, (4, 10, 45)))
    stage = PPP.LiquidRelaxationStage(Δt, remainder(qᶜˡ), FT(1e8), uniform!(rng) < 0.9, FT(1e-4 * signed!(rng)) * qᵛ,
                                      remainder(qʳ), remainder(qʷⁱ), FT(1e-5 * signed!(rng)) * qᵛ)
    return ρ, ℳ, 𝒰, T, FT(1e-3 * signed!(rng)), FT(signed!(rng)), stage
end

# Cloud a little above freezing with small ice, whose coat of water gains vapor and sheds. The limits of the vapor and of the coat
# cut both, so a product goes into a sum. On a GPU it is rounded once there, and twice if a branch hands it out
function shedding_cell(rng, p3, constants, FT)
    T = FT(273.15 + 10^(-4 + 4.5 * uniform!(rng)))
    amount(low, high) = FT(10^(low + (high - low) * uniform!(rng)))
    qᶜˡ, qʳ, qⁱ = amount(-5, -3), amount(-8, -5), amount(-12, -8)
    qʷⁱ = qⁱ * FT(0.3 + uniform!(rng))
    qᶠ = qⁱ * FT(uniform!(rng))
    p = FT(5e4 + 3e4 * uniform!(rng))
    state(qᵛ) = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), MoistureMassFractions(qᵛ, qᶜˡ + qʳ + qʷⁱ, qⁱ),
                                                                    FT(1e5), p), T, constants)
    qᵛ⁺ = saturation_specific_humidity(T, density(state(zero(FT)), constants), constants, PlanarLiquidSurface())
    qᵛ = qᵛ⁺ * FT(1 + 10^(-2 + 1.5 * uniform!(rng)))
    𝒰 = state(qᵛ)
    ℳ = PPP.P3MicrophysicalState(qᶜˡ, FT(p3.cloud.number_concentration), qʳ, qʳ * FT(1e10), qⁱ, qⁱ / amount(-14, -9), qᶠ,
                                 qᶠ / FT(600), qʷⁱ, zero(FT), FT(1e9), zero(FT))
    remainder(q) = q * FT(1 + 0.4 * uniform!(rng))
    stage = PPP.LiquidRelaxationStage(FT(pick!(rng, (4, 8))), remainder(qᶜˡ), FT(1e8), true, FT(1e-3 * signed!(rng)) * qᵛ,
                                      remainder(qʳ), remainder(qʷⁱ), FT(1e-4 * signed!(rng)) * qᵛ)
    return density(𝒰, constants), ℳ, 𝒰, T, FT(1e-3 * signed!(rng)), FT(signed!(rng)), stage
end

function rates_of(p3, constants, (ρ, ℳ, 𝒰, T, ∂ₜT, ∂ₜp, stage), ask_first)
    properties = PPP.p3_process_properties(p3, ρ, ℳ, ask_first)
    return PPP.compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, T, ∂ₜT, ∂ₜp, nothing, stage, T, ask_first)
end

# With a prescribed droplet number there is no field that this correction could go to
compared_rates(p3) = filter(name -> !(isnothing(p3.aerosol) && name === :cloud_number_correction),
                            fieldnames(PPP.P3ProcessRates))

# In how many cells each rate has other bits
function other_rates(p3, constants, cells, expected)
    names = compared_rates(p3)
    others = Dict{Symbol, Int}()
    for (cell, today) in zip(cells, expected)
        rates = rates_of(p3, constants, cell, Val(true))
        for name in names
            getfield(rates, name) === getfield(today, name) || (others[name] = get(others, name, 0) + 1)
        end
    end
    return others
end

# All rates of all cells on `default_arch`: a processor can't show how a GPU rounds
@kernel function compute_rates!(rates, cells, p3, constants, ask_first, ::Val{N}) where N
    n = @index(Global, Linear)
    @inbounds cell_rates = rates_of(p3, constants, cells[n], ask_first)
    ntuple(m -> (@inbounds rates[m, n] = getfield(cell_rates, m); nothing), Val(N))
end

function rates_on_architecture(p3, constants, cells, ask_first, FT)
    names = fieldnames(PPP.P3ProcessRates)
    rates = on_architecture(default_arch, zeros(FT, length(names), length(cells)))
    compute_rates!(device(default_arch), 64)(rates, on_architecture(default_arch, cells), on_architecture(default_arch, p3), constants,
                                             ask_first, Val(length(names)); ndrange = length(cells))
    return on_architecture(CPU(), rates)[findall(in(compared_rates(p3)), names), :]
end

# A warm rain scheme in which rain forms from any amount of cloud
struct RainFromAnyCloud <: PPP.AbstractWarmRainScheme end
const KK2000 = PPP.KhairoutdinovKogan2000()

PPP.rain_autoconversion_rate(::RainFromAnyCloud, p3, qᶜˡ, Nᶜˡ, ρ, qʳ) = oftype(qᶜˡ, 1e-3) * max(0, qᶜˡ) * oftype(qᶜˡ, 1e8) / Nᶜˡ
PPP.cloud_self_collection_rate(::RainFromAnyCloud, args...) = PPP.cloud_self_collection_rate(KK2000, args...)
PPP.cloud_number_loss_from_autoconversion(::RainFromAnyCloud, args...) = PPP.cloud_number_loss_from_autoconversion(KK2000, args...)
PPP.rain_accretion_rate(::RainFromAnyCloud, args...) = PPP.rain_accretion_rate(KK2000, args...)
PPP.rain_self_collection_rate(::RainFromAnyCloud, args...) = PPP.rain_self_collection_rate(KK2000, args...)
PPP.rain_seed_drop_mass(::RainFromAnyCloud, args...) = PPP.rain_seed_drop_mass(KK2000, args...)

@testset "P3 rates that ask first [$FT, $name]" for FT in all_float_types(), # the exits compare factors to one after a rounded division
                                                    (name, options) in (("prescribed droplets", (;)),
                                                                        ("aerosol", (; aerosol = PPP.AerosolActivation(PPP.AerosolMode(FT); prognostic = true))),
                                                                        ("prognostic vapor excess", (; vapor_excess = PPP.PrognosticVaporExcess())),
                                                                        ("another warm rain scheme", (; warm_rain_scheme = RainFromAnyCloud())),
                                                                        ("rain from less than the smallest mass",
                                                                         (; process_rates = PPP.ProcessRate(FT; autoconversion_threshold = 1e-16))),
                                                                        ("cells without ice", (;)))
    p3 = PPP.PredictedParticlePropertiesMicrophysics(FT; options...)
    # The kernel for cells without ice has a scheme without the tables of ice
    has_ice = name != "cells without ice"
    has_ice || (p3 = PPP.warm_only_p3(p3))
    constants = ThermodynamicConstants(FT)
    rng = UniformNumbers(135)
    cells = [random_cell(rng, p3, constants, FT) for _ in 1:20000]
    expected = [rates_of(p3, constants, cell, Val(false)) for cell in cells]
    @test isempty(other_rates(p3, constants, cells, expected))

    # The cells reach both answers of every question
    masses(cell) = (; cell[2].qᶜˡ, qⁱ = cell[2].qⁱ + cell[2].qʷⁱ)
    @test 0.1 < count(cell -> PPP.droplet_sizes_are_read(p3, masses(cell).qᶜˡ), cells) / length(cells)
    @test any(rates -> rates.coating_condensation > 0, expected) == has_ice
    @test any(rates -> rates.deposition != 0, expected) == has_ice
    @test any(rates -> rates.autoconversion > 0, expected)

    name == "prescribed droplets" || continue

    append!(cells, [shedding_cell(rng, p3, constants, FT) for _ in 1:20000])
    expected = [rates_of(p3, constants, cell, Val(false)) for cell in cells]
    @test isempty(other_rates(p3, constants, cells, expected))
    @test all(rates_on_architecture(p3, constants, cells, Val(false), FT) .=== rates_on_architecture(p3, constants, cells, Val(true), FT))

    # A question with a wrong answer is found
    @testset "$question answers $answer" for (question, answer) in ((:droplet_sizes_are_read, false),
                                                                     (:relaxes_as_dry_ice, false),
                                                                     (:all_within_budget, true))
        arguments = question === :all_within_budget ? (:(::$FT), :(::$FT), :(::$FT), :(::$FT)) :
                    question === :relaxes_as_dry_ice ? (:(::$FT),) :
                    (:(::$(typeof(p3))), :(::$FT))
        Core.eval(PPP, :(@inline $question($(arguments...)) = $answer))
        wrong = Base.invokelatest(other_rates, p3, constants, cells, expected)
        types = map(argument -> argument.args[end], arguments)
        Base.delete_method(which(getproperty(PPP, question), Tuple{types...}))
        @test !isempty(wrong)
    end

    @test isempty(Base.invokelatest(other_rates, p3, constants, cells, expected))
end
