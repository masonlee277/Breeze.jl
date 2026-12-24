include(joinpath(@__DIR__, "setup.jl"))

using Breeze, Oceananigans, Test
using KernelAbstractions: @kernel, @index
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization, BoundsPreservingWENO
using Oceananigans.Operators: Azᶜᶜᶠ, V⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶠ, ℑzᵃᵃᶠ
using Oceananigans.TimeSteppers: fields_were_written!, update_state!
using Oceananigans.Utils: KernelParameters, LineWords, NormalDivision, SumOfArrays, launch!, pack_bounds, store_line_word!

const AM = Breeze.AtmosphereModels
const TH = Breeze.Thermodynamics
const ADV = Breeze.Advection
const CE = Breeze.CompressibleEquations

# A test-only scheme: one condensate, prescribed velocity, no phase changes/sources.
struct SedimentationOnly{P, FT}
    phase :: P
    fall_speed :: FT
    closed_bottom :: Bool
end

AM.prognostic_field_names(::SedimentationOnly) = (:ρqʳ,)
AM.moisture_prognostic_name(::SedimentationOnly) = :ρqᵛ
AM.condensate_liquid_fraction(::SedimentationOnly{Val{:liquid}}, ::Val{:ρqʳ}) = 1
AM.condensate_liquid_fraction(::SedimentationOnly{Val{:ice}}, ::Val{:ρqʳ}) = 0
AM.sedimentation_velocity(::SedimentationOnly, μ, ::Val{:ρqʳ}) = μ.wʳ
AM.compute_microphysical_tendencies!(::SedimentationOnly, model) = nothing
AM.microphysics_model_update!(::SedimentationOnly, model) = nothing
@inline AM.maybe_adjust_thermodynamic_state(state, ::SedimentationOnly, vapor, constants) = state
@inline AM.microphysical_state(::SedimentationOnly, ρ, μ::NamedTuple, state, velocities) = (; qʳ=μ.ρqʳ / ρ)
@inline AM.moisture_fractions(::SedimentationOnly{Val{:liquid}}, state::NamedTuple, vapor) = TH.MoistureMassFractions(vapor, state.qʳ, oftype(vapor, 0))
@inline AM.moisture_fractions(::SedimentationOnly{Val{:ice}}, state::NamedTuple, vapor) = TH.MoistureMassFractions(vapor, oftype(vapor, 0), state.qʳ)
AM.liquid_mass_fraction(::SedimentationOnly{Val{:liquid}}, model) = model.microphysical_fields.qʳ
AM.liquid_mass_fraction(::SedimentationOnly{Val{:ice}}, model) = nothing
AM.ice_mass_fraction(::SedimentationOnly{Val{:ice}}, model) = model.microphysical_fields.qʳ
AM.ice_mass_fraction(::SedimentationOnly{Val{:liquid}}, model) = nothing

function AM.materialize_microphysical_fields(::SedimentationOnly, grid, bcs)
    return (; ρqʳ=CenterField(grid; boundary_conditions=bcs.ρqʳ),
              qʳ=CenterField(grid), qᵛ=CenterField(grid), wʳ=AM.sedimentation_velocity_field(grid))
end

@inline function AM.update_microphysical_auxiliaries!(μ, i, j, k, grid, m::SedimentationOnly, state, ρ, thermo, constants)
    @inbounds μ.qʳ[i, j, k] = state.qʳ
    @inbounds μ.qᵛ[i, j, k] = thermo.moisture_mass_fractions.vapor
    speed = ifelse(m.closed_bottom & (k == 1), 0, -m.fall_speed)
    @inbounds μ.wʳ[i, j, k] = speed
    return nothing
end

# No resolved flow, phase changes, or gravity. The only scalar/thermal tendencies are
# sedimentation. Both open and closed bottoms distinguish inflow from net mass gain.
function sedimentation_column(FT, phase, donor_temperature, closed, speed; compressible=true)
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch, FT; size=(1, 1, 2), x=(0, 1), y=(0, 1), z=(0, 200))
    constants = ThermodynamicConstants(FT; gravitational_acceleration=0)
    reference = ReferenceState(grid, constants; base_pressure=1e5, potential_temperature=280)
    dynamics = compressible ? CompressibleDynamics(ExplicitTimeStepping(); reference_potential_temperature=280) :
                             AnelasticDynamics(reference)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants,
                            microphysics=SedimentationOnly(Val(phase), FT(speed), closed),
                            scalar_advection=(; ρqʳ=UpwindBiased(FT; order=1)))
    condensate(x, y, z) = ifelse(z > 100, FT(0.01), FT(0.001))
    temperature(x, y, z) = ifelse(z > 100, FT(donor_temperature), FT(280))
    if compressible
        density(x, y, z) = FT(1e5) / (((1 - FT(0.005) - condensate(x, y, z)) * TH.dry_air_gas_constant(constants) +
                                       FT(0.005) * TH.vapor_gas_constant(constants)) * temperature(x, y, z))
        set!(model; ρ=density, T=temperature, qᵛ=FT(0.005), qʳ=condensate)
    else
        set!(model; T=temperature, qᵛ=FT(0.005), qʳ=condensate)
    end
    update_state!(model)
    AM.compute_tendencies!(model)
    return model
end

sedimentation_column_values(f) = Float64.(vec(Array(interior(f))))

# Independent host Float64 differences of the executable state definition, not of the
# callback's closed-form coefficient. The tendencies themselves use the selected FT/device.
function sedimentation_temperature_rates(model, phase, compressible)
    column = sedimentation_column_values
    constants = ThermodynamicConstants(Float64; gravitational_acceleration=0)
    ρ, ρv, ρx = column(AM.total_density(model.dynamics)), column(model.moisture_density), column(model.microphysical_fields.ρqʳ)
    T = column(model.temperature)
    mass_rate, theta_rate = column(model.timestepper.Gⁿ.ρqʳ), column(model.timestepper.Gⁿ.ρθ)
    properties = phase === :liquid ? constants.liquid : constants.ice
    cx, L = properties.heat_capacity, TH.absolute_zero_latent_heat(constants, properties)
    cd, cv = constants.dry_air.heat_capacity, constants.vapor.heat_capacity
    gas = (ρ .- ρv .- ρx) .* TH.dry_air_gas_constant(constants) .+ ρv .* TH.vapor_gas_constant(constants)
    capacity = (ρ .- ρv .- ρx) .* cd .+ ρv .* cv .+ ρx .* cx .- (compressible ? gas : zero(gas))
    pressure = compressible ? gas .* T : column(model.dynamics.reference_state.pressure)
    weighting_density = column(AM.continuity_density(model.dynamics))
    function theta_density(k, temperature, condensate)
        density = compressible ? ρ[k] + condensate - ρx[k] : ρ[k]
        q = phase === :liquid ? TH.MoistureMassFractions(ρv[k] / density, condensate / density, 0.0) :
                               TH.MoistureMassFractions(ρv[k] / density, 0.0, condensate / density)
        p = compressible ? gas[k] * temperature : pressure[k]
        state = TH.LiquidIcePotentialTemperatureState(0.0, q, Float64(AM.standard_pressure(model.dynamics)), p)
        return weighting_density[k] * TH.with_temperature(state, temperature, constants).potential_temperature
    end
    derivative_T = [(theta_density(k, T[k] + 1e-3, ρx[k]) - theta_density(k, T[k] - 1e-3, ρx[k])) / 2e-3 for k in 1:2]
    derivative_mass = [(theta_density(k, T[k], ρx[k] + 1e-6) - theta_density(k, T[k], ρx[k] - 1e-6)) / 2e-6 for k in 1:2]
    rate = (theta_rate .- derivative_mass .* mass_rate) ./ derivative_T
    # Self-temperature outflow gives no sensible excess; use donor loss for incoming mass.
    heat_capacity = compressible ? cx : cx - cd
    reference_rate = [heat_capacity * (T[2] - T[1]) * (-mass_rate[2]) / capacity[1], 0.0]
    enthalpy = heat_capacity .* T .- L
    energy_rate = capacity .* rate .+ enthalpy .* mass_rate
    boundary_energy_rate = enthalpy[1] * sum(mass_rate) * 100
    return (; rate, reference_rate, mass_rate, energy_rate, boundary_energy_rate, capacity)
end

@testset "Isolated sedimentation temperature and thermal budget [$FT]" for FT in test_float_types()
    for compressible in (true, false), phase in (:liquid, :ice), donor_temperature in (275, 280, 285),
        closed in (true, false), speed in (0, 1)
        model = sedimentation_column(FT, phase, donor_temperature, closed, speed; compressible)
        data = sedimentation_temperature_rates(model, phase, compressible)
        # The reference rate is exactly zero in the second cell and whenever nothing falls
        # (speed = 0), so the comparison needs an absolute tolerance: the FT roundoff of the
        # device tendencies plus the error of the host finite differences, in K/s.
        tolerance = FT === Float32 ? 2e-6 : 2e-9
        @test maximum(abs.(data.rate .- data.reference_rate)) < tolerance
        @test abs(sum(data.energy_rate) * 100 - data.boundary_energy_rate) < sum(data.capacity) * 100 * tolerance
        if closed
            @test abs(sum(data.mass_rate)) < 100eps(FT) * max(maximum(abs, data.mass_rate), eps(FT))
        end
        if speed == 0
            @test maximum(abs, data.rate) < tolerance
        end
    end
end

# Multi-level prescribed sedimentation profile with mixed zero and nonzero fall speeds.
struct ProfileSedimentation{P, V}
    phase :: P
    fall_speeds :: V
end

AM.prognostic_field_names(::ProfileSedimentation) = (:ρqʳ,)
AM.moisture_prognostic_name(::ProfileSedimentation) = :ρqᵛ
AM.condensate_liquid_fraction(::ProfileSedimentation{Val{:liquid}}, ::Val{:ρqʳ}) = 1
AM.condensate_liquid_fraction(::ProfileSedimentation{Val{:ice}}, ::Val{:ρqʳ}) = 0
AM.sedimentation_velocity(::ProfileSedimentation, μ, ::Val{:ρqʳ}) = μ.wʳ
AM.compute_microphysical_tendencies!(::ProfileSedimentation, model) = nothing
AM.microphysics_model_update!(::ProfileSedimentation, model) = nothing
@inline AM.maybe_adjust_thermodynamic_state(state, ::ProfileSedimentation, vapor, constants) = state
@inline AM.microphysical_state(::ProfileSedimentation, ρ, μ::NamedTuple, state, velocities) = (; qʳ=μ.ρqʳ / ρ)
@inline AM.moisture_fractions(::ProfileSedimentation{Val{:liquid}}, state::NamedTuple, vapor) = TH.MoistureMassFractions(vapor, state.qʳ, oftype(vapor, 0))
@inline AM.moisture_fractions(::ProfileSedimentation{Val{:ice}}, state::NamedTuple, vapor) = TH.MoistureMassFractions(vapor, oftype(vapor, 0), state.qʳ)
AM.liquid_mass_fraction(::ProfileSedimentation{Val{:liquid}}, model) = model.microphysical_fields.qʳ
AM.liquid_mass_fraction(::ProfileSedimentation{Val{:ice}}, model) = nothing
AM.ice_mass_fraction(::ProfileSedimentation{Val{:ice}}, model) = model.microphysical_fields.qʳ
AM.ice_mass_fraction(::ProfileSedimentation{Val{:liquid}}, model) = nothing

function AM.materialize_microphysical_fields(::ProfileSedimentation, grid, bcs)
    return (; ρqʳ=CenterField(grid; boundary_conditions=bcs.ρqʳ),
              qʳ=CenterField(grid), qᵛ=CenterField(grid), wʳ=AM.sedimentation_velocity_field(grid))
end

@inline function AM.update_microphysical_auxiliaries!(μ, i, j, k, grid, m::ProfileSedimentation, state, ρ, thermo, constants)
    @inbounds μ.qʳ[i, j, k] = state.qʳ
    @inbounds μ.qᵛ[i, j, k] = thermo.moisture_mass_fractions.vapor
    @inbounds μ.wʳ[i, j, k] = m.fall_speeds[k]
    return nothing
end

@inline function unbranched_explicit_fluxes(i, j, k, grid, condensate, wᵗ, ρ)
    advection = condensate.advection
    wˢ = condensate.velocity
    q = condensate.specific_humidity
    w = SumOfArrays{2}(wᵗ, wˢ)
    c₋ᴸ, c₋ᴿ, c₊ᴸ, c₊ᴿ = ADV.bounded_face_reconstructions(i, j, k, grid, advection, q)
    F⁻ = (ADV.bounded_sedimentation_mass_flux(i, j, k,     grid, advection, w,  q, c₋ᴸ, c₋ᴿ),
          ADV.bounded_sedimentation_mass_flux(i, j, k,     grid, advection, wᵗ, q, c₋ᴸ, c₋ᴿ))
    F⁺ = (ADV.bounded_sedimentation_mass_flux(i, j, k + 1, grid, advection, w,  q, c₊ᴸ, c₊ᴿ),
          ADV.bounded_sedimentation_mass_flux(i, j, k + 1, grid, advection, wᵗ, q, c₊ᴸ, c₊ᴿ))
    return F⁻, F⁺
end

@inline function unbranched_implicit_fluxes(i, j, k, grid, condensate, wᵗ, ρ)
    advection = condensate.advection
    advection isa AM.AIVA || return ((zero(grid), zero(grid)), (zero(grid), zero(grid)))
    wˢ = condensate.velocity
    ρq = condensate.density
    w = SumOfArrays{2}(wᵗ, wˢ)
    F⁻ = (AM.implicit_sedimentation_mass_flux(i, j, k,     grid, advection, w,  ρq, ρ),
          AM.implicit_sedimentation_mass_flux(i, j, k,     grid, advection, wᵗ, ρq, ρ))
    F⁺ = (AM.implicit_sedimentation_mass_flux(i, j, k + 1, grid, advection, w,  ρq, ρ),
          AM.implicit_sedimentation_mass_flux(i, j, k + 1, grid, advection, wᵗ, ρq, ρ))
    return F⁻, F⁺
end

@kernel function _unbranched_sedimentation_tendency!(G, grid, condensate, wᵗ, flux_fn, ρ, formulation, dynamics,
                                                     constants, microphysics, microphysical_fields,
                                                     specific_prognostic_moisture, temperature)
    i, j, k = @index(Global, NTuple)
    args = (grid, formulation, dynamics, constants, microphysics, microphysical_fields,
            specific_prognostic_moisture, temperature)
    c⁰ = AM.condensate_content(i, j, k, args...)
    h⁻ = ifelse(k == 1,       c⁰.h, AM.condensate_content(i, j, k - 1, args...).h)
    h⁺ = ifelse(k == grid.Nz, c⁰.h, AM.condensate_content(i, j, k + 1, args...).h)
    F⁻, F⁺ = flux_fn(i, j, k, grid, condensate, wᵗ, ρ)
    f = condensate.liquid_fraction[]
    χ = AM.liquid_fraction_content(f, c⁰.χ)
    below_h = AM.liquid_fraction_content(f, h⁻)
    h⁰ = AM.liquid_fraction_content(f, c⁰.h)
    above_h = AM.liquid_fraction_content(f, h⁺)
    Φ⁻ = AM.condensate_content_flux(i, j, k,     wᵗ, condensate.velocity, F⁻, χ, c⁰.∂φ∂h, h⁰, below_h, h⁰)
    Φ⁺ = AM.condensate_content_flux(i, j, k + 1, wᵗ, condensate.velocity, F⁺, χ, c⁰.∂φ∂h, h⁰, h⁰, above_h)
    ρᶠ⁻ = AM.densityᶜᶜᶠ(i, j, k,     grid, ρ)
    ρᶠ⁺ = AM.densityᶜᶜᶠ(i, j, k + 1, grid, ρ)
    ρᵈ = AM.continuity_density(dynamics)
    @inbounds density_ratio = ρᵈ[i, j, k] / AM.densityᶜᶜᶜ(i, j, k, grid, ρ)
    @inbounds G[i, j, k] = -(density_ratio * V⁻¹ᶜᶜᶜ(i, j, k, grid) * (ρᶠ⁺ * Φ⁺ - ρᶠ⁻ * Φ⁻))
end

@kernel function _unbranched_precipitation_flux!(P, grid, condensate, ρ, wᵗ)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    kᶜ = min(k, Nz)
    top = k > Nz
    Fᵉ⁻, Fᵉ⁺ = unbranched_explicit_fluxes(i, j, kᶜ, grid, condensate, wᵗ, ρ)
    Fⁱ⁻, Fⁱ⁺ = unbranched_implicit_fluxes(i, j, kᶜ, grid, condensate, wᵗ, ρ)
    F⁻ = (Fᵉ⁻[1] - Fᵉ⁻[2]) + (Fⁱ⁻[1] - Fⁱ⁻[2])
    F⁺ = (Fᵉ⁺[1] - Fᵉ⁺[2]) + (Fⁱ⁺[1] - Fⁱ⁺[2])
    F = ifelse(top, F⁺, F⁻)
    ρᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρ)
    @inbounds P[i, j, k] = -ρᶠ * F / Azᶜᶜᶠ(i, j, k, grid)
end

@testset "Sparse vs unbranched sedimentation fluxes and tendencies [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = 10
    grid = RectilinearGrid(default_arch, FT; size=Nz, halo=4, z=(0, 1000), topology=(Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference = ReferenceState(grid, constants; base_pressure=1e5, potential_temperature=290)

    # Mix zero and nonzero fall speeds across faces 1:Nz (face 1 open so bottom precipitation_flux > 0;
    # faces 5 & 6 both zero so cell 5 exercises the zero-sedimentation early exit).
    fall_speeds = FT.((-3.0, 0.0, -2.0, -5.0, 0.0, 0.0, -4.0, 0.0, -1.0, 0.0))
    # Mix upward and downward transport velocities including W and wᵗ of opposite sign (faces 4, 9),
    # both upward (face 3), and both downward (face 7).
    transport_profile = FT.((0.0, 0.5, 4.0, 2.0, -1.5, 1.0, -2.0, 3.0, 0.5, -1.0, 0.0))
    Δt = FT(12)

    advections = (
        ("explicit BoundsPreservingWENO", WENO(FT; order=5, bounds=(zero(FT), one(FT)))),
        ("AIVA BoundsPreservingWENO", WENO(FT; order=5, bounds=(zero(FT), one(FT)),
                                           time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.2)))),
    )

    configs = (
        (:LiquidIcePotentialTemperature, AnelasticDynamics(reference)),
        (:LiquidIcePotentialTemperature, CompressibleDynamics(ExplicitTimeStepping(); reference_potential_temperature=290)),
        (:StaticEnergy, AnelasticDynamics(reference)),
    )

    for (formulation_name, dynamics) in configs, (adv_label, advection) in advections
        microphysics = ProfileSedimentation(Val(:liquid), fall_speeds)
        model = AtmosphereModel(grid; dynamics, formulation=formulation_name, thermodynamic_constants=constants,
                                microphysics, scalar_advection=(; ρqʳ=advection))
        if dynamics isa CompressibleDynamics
            set!(model; ρ=FT(1),
                        T=z -> FT(295) - FT(0.015) * z,
                        qᵛ=z -> FT(0.008) * exp(-z / FT(1500)),
                        qʳ=z -> FT(1e-4) + FT(4e-3) * sin(FT(π) * z / FT(1000))^2)
        else
            set!(model; T=z -> FT(295) - FT(0.015) * z,
                        qᵛ=z -> FT(0.008) * exp(-z / FT(1500)),
                        qʳ=z -> FT(1e-4) + FT(4e-3) * sin(FT(π) * z / FT(1000))^2)
        end
        copyto!(interior(model.velocities.w), reshape(collect(transport_profile), 1, 1, Nz + 1))
        model.clock.last_Δt = Δt
        update_state!(model)

        condensate = first(values(model.sedimentation))
        ρ = AM.total_density(model.dynamics)
        wᵗ = model.velocities.w

        # 1. Explicit sedimentation tendency: sparse vs unbranched
        G_sparse = CenterField(grid)
        AM.add_sedimentation_tendency!(G_sparse, model, wᵗ)

        G_unbranched = CenterField(grid)
        launch!(default_arch, grid, :xyz, _unbranched_sedimentation_tendency!,
                G_unbranched, grid, condensate, wᵗ, unbranched_explicit_fluxes, ρ,
                model.formulation, model.dynamics, model.thermodynamic_constants,
                model.microphysics, model.microphysical_fields,
                AM.specific_prognostic_moisture(model), model.temperature)

        g_sparse = vec(Array(interior(G_sparse)))
        g_ref = vec(Array(interior(G_unbranched)))
        @test any(!=(0), g_ref)
        @test g_sparse[5] == 0
        @test g_ref[5] == 0
        scale = max(maximum(abs, g_ref), one(FT))
        @test isapprox(g_sparse, g_ref; atol=100eps(FT) * scale, rtol=100eps(FT))

        # 2. Precipitation flux (including non-zero bottom flux and zero-wˢ faces)
        P_sparse = compute!(Field(precipitation_flux(model)))
        P_unbranched = ZFaceField(grid)
        launch!(default_arch, grid, (1, 1, Nz + 1), _unbranched_precipitation_flux!,
                P_unbranched, grid, condensate, ρ, wᵗ)
        p_sparse = vec(Array(interior(P_sparse)))
        p_ref = vec(Array(interior(P_unbranched)))
        @test p_sparse[1] > 0
        @test any(>(0), p_sparse)
        p_scale = max(maximum(abs, p_ref), one(FT))
        @test isapprox(p_sparse, p_ref; atol=100eps(FT) * p_scale, rtol=100eps(FT))

        # 3. Implicit sedimentation step (AIVA)
        if condensate.advection isa AM.AIVA
            φ_field = AM.thermodynamic_density(model.formulation)
            φ_before = vec(Array(interior(φ_field)))
            AM.implicit_sedimentation_step!(model, Δt, model.velocities)
            Δφ_sparse = vec(Array(interior(φ_field))) .- φ_before

            G_imp_ref = CenterField(grid)
            launch!(default_arch, grid, :xyz, _unbranched_sedimentation_tendency!,
                    G_imp_ref, grid, condensate, wᵗ, unbranched_implicit_fluxes, ρ,
                    model.formulation, model.dynamics, model.thermodynamic_constants,
                    model.microphysics, model.microphysical_fields,
                    AM.specific_prognostic_moisture(model),
                    AM.content_temperature(model.formulation, model.temperature))
            Δφ_ref = Δt .* vec(Array(interior(G_imp_ref)))
            @test any(!=(0), Δφ_ref)
            @test Δφ_sparse[5] == 0
            @test Δφ_ref[5] == 0
            imp_scale = max(maximum(abs, Δφ_ref), one(FT))
            @test isapprox(Δφ_sparse, Δφ_ref; atol=100eps(FT) * imp_scale, rtol=100eps(FT))
        end

        # 4. A second condensate that falls at the speed of the first one, with something of it in one level or in none:
        # asking first whether it is there leaves every bit as it is
        rider_humidity = CenterField(grid)
        rider(rides) = AM.SedimentingCondensate(condensate.velocity, rider_humidity, condensate.density,
                                                condensate.liquid_fraction, condensate.advection, Val(rides))
        tendency(rides, k) = @allowscalar AM.sedimentation_tendency(
            1, 1, k, grid, (condensate, rider(rides)), wᵗ, model.formulation, model.dynamics, model.thermodynamic_constants,
            model.microphysics, model.microphysical_fields, AM.specific_prognostic_moisture(model), model.temperature)
        is_present(k) = @allowscalar AM.is_present(1, 1, k, grid, rider(true), Val(true), AM.explicit_condensate_mass_fluxes)

        without = [tendency(false, k) for k in 1:Nz]
        different = 0
        for occupied in 0:Nz, value in (FT(1e-3), FT(NaN)), zeros in (zero(FT), -zero(FT))
            fill!(rider_humidity, zeros)
            occupied > 0 && (@allowscalar rider_humidity[1, 1, occupied] = value)
            always = [tendency(false, k) for k in 1:Nz]
            asked = [tendency(true, k) for k in 1:Nz]
            @test all(asked .=== always)
            @test [is_present(k) for k in 1:Nz] == [occupied > 0 && abs(k - occupied) <= 3 for k in 1:Nz]
            different += count(always .!== without)
        end
        @test different > 4Nz
    end
end

#####
##### Which lines of 32 cells can fall implicitly? (`FastestFalls`)
#####

# The word of the falls stands behind that of somebody else, as when the diagnosis also keeps a book of its empty lines
new_falls(grid) = AM.FastestFalls{3, 2}(LineWords{2}(CPU(), grid; levels_above = 6))
store_falls!(falls, i, j, k, speeds) = store_line_word!(falls.words, Val(2), i, j, k, pack_bounds(speeds))

# An array that checks its bounds also where a kernel says `@inbounds`
struct ChecksBounds{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    array :: A
end
Base.size(a::ChecksBounds) = size(a.array)
Base.getindex(a::ChecksBounds{T, N}, I::Vararg{Int, N}) where {T, N} = (checkbounds(Bool, a.array, I...) || throw(BoundsError(a.array, I)); a.array[I...])

# What the kernel of the fall speeds leaves on a GPU, from the finished fields. `scale` below one plants a fault
function fastest_falls(grid, speeds; scale = 1, faces = grid.Nz + 1)
    falls = new_falls(grid)
    for k in 1:faces, j in 1:grid.Ny, i₁ in 1:32:grid.Nx
        largest = map(w -> maximum(abs(w[i, j, k]) for i in i₁:(i₁ + 31)), speeds)
        store_falls!(falls, i₁, j, k, map(w -> scale * w, largest))
    end
    return falls
end

@testset "The fastest fall of a line never hides an implicit fall [$FT]" for FT in all_float_types() # a sum rounded up in one precision only
    grid = RectilinearGrid(CPU(), FT; size = (64, 8, 12), x = (0, 64e3), y = (0, 8e3), z = [100 * k * (1 + FT(0.1) * k) for k in 0:12],
                           topology = (Periodic, Periodic, Bounded))
    td = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.5))
    td.Δt[] = 8
    advection = WENO(FT; order = 5, time_discretization = td)
    w, cloud, rain, ice = (Field{Center, Center, Face}(grid) for _ in 1:4)
    seed = UInt64(141)
    random() = (seed = seed * 6364136223846793005 + 1442695040888963407; FT((seed >> 11) / 2^53))

    for k in 1:13, j in 1:8, i in 1:64
        w[i, j, k] = k == 1 ? 0 : FT(3) * (2random() - 1)
        limit = td.cfl / td.Δt[] / Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
        # Nothing, a slow fall, a fast one, and with the wind a few roundings beside the limit
        fall() = (r = random(); r < 0.5 ? zero(FT) : r < 0.98 ? -random() : r < 0.99 ? -40random() :
                                -limit * (1 + 4eps(FT) * (2random() - 1)) - w[i, j, k])
        line_falls = isodd((i - 1) ÷ 32 + j + k)
        quiet = i > 32 && ((j == 2 && k < 3) || (j == 4 && 4 < k < 8))
        cloud[i, j, k], rain[i, j, k], ice[i, j, k] = 0, line_falls && !quiet ? fall() : 0, j > 4 ? fall() : 0
    end

    condensate(velocity) = AM.SedimentingCondensate(velocity, nothing, nothing, nothing, advection)
    condensates = map(condensate, (cloud, rain, ice, ice))      # ice and the water on it fall together
    speeds = (cloud, rain, ice)
    question(falls) = (i, j, k) -> AM.may_fall_implicitly(falls, i, j, k, grid, condensates, numbers, w)
    implicit(i, j, k) = AM.has_implicit_sedimentation(i, j, k, grid, condensates, w)
    cells = [(i, j, k) for k in 1:12 for j in 1:8 for i in 1:64]
    hidden(falls) = count(c -> implicit(c...) && !question(falls)(c...), cells)

    falls = fastest_falls(grid, speeds)
    numbers = AM.condensate_speed_numbers(falls, condensates, speeds)
    @test numbers == (Val(1), Val(2), Val(3), Val(3))
    @test hidden(falls) == 0
    @test count(c -> implicit(c...), cells) > 100
    @test count(c -> !question(falls)(c...), cells) > 1000

    # The marks of the implicit solve have the same answers with the bounds (F210), also for a field that doesn't fall
    falling(speeds) = (map(speed -> AM.OutflowEnabledVelocity(SumOfArrays{2}(w, speed)), speeds)..., w)
    question_of_marks(asked, ws) = CE.question_of_marks(asked, ws, map(_ -> td, ws))
    marks(asked, ws = falling(speeds)) = [CE.advection_may_be_implicit(c..., grid, question_of_marks(asked, ws)...) for c in cells]
    @test last(question_of_marks((falls, speeds), falling(speeds))) == (Val(1), Val(2), Val(3), nothing)
    @test marks((falls, speeds)) == marks(nothing)
    @test marks((fastest_falls(grid, speeds; scale = 1/2), speeds)) != marks(nothing)
    # one test for all fields if they have the same limit, and one for each if not
    @test question_of_marks((falls, speeds), falling(speeds))[3] === td
    tight = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.2)); tight.Δt[] = 8
    limits = (td, tight, td, tight)
    apart(asked) = [CE.advection_may_be_implicit(c..., grid, CE.question_of_marks(asked, falling(speeds), limits)...) for c in cells]
    @test CE.question_of_marks((falls, speeds), falling(speeds), limits)[3] === limits
    @test apart((falls, speeds)) == apart(nothing) != marks(nothing)
    # where a bound decides, no speed is loaded: NaN in its place would be a yes
    unknown = map(speed -> fill!(similar(speed), NaN), speeds)
    @test count(!any, marks((falls, unknown), falling(unknown))) > 1000
    # the marks also ask the uppermost face. There the word says "anything", and nothing behind it may be read, not even by the last line
    checked = AM.FastestFalls{3, 2}(LineWords{2}(ChecksBounds(falls.words.array)))
    uppermost(asked) = [CE.advection_may_be_implicit(i, j, 13, grid, question_of_marks(asked, falling(speeds))...) for i in (1, 33, 64), j in (1, 8)]
    @test uppermost((checked, speeds)) == uppermost(nothing)
    @test marks((checked, speeds)) == marks(nothing)
    # speeds without a bound, and fields in different winds
    @test marks((falls, ())) == marks(nothing)
    @test marks((falls, speeds), (falling(speeds)..., ice)) == marks(nothing, (falling(speeds)..., ice))

    # Numbers that are too small are noticed, and those of the fields before a change, too
    @test hidden(fastest_falls(grid, speeds; scale = 1/2)) > 0
    rain[64, 2, 1] = -50      # at the ground, where there is no wind, in the last cell of its line
    @test implicit(64, 2, 1)
    @test hidden(falls) > 0
    @test hidden(fastest_falls(grid, speeds)) == 0

    # A state from a file, whose rain falls faster than that of the storm that stood in memory before: the numbers are those of the
    # old speeds, until somebody says that the fields were written
    falls = fastest_falls(grid, speeds)
    for i in 33:64
        rain[i, 4, 6] = -45
    end
    @test hidden(falls) > 0
    fields_were_written!(falls)
    @test hidden(falls) == 0
    @test all(c -> question(falls)(c...), cells)

    # The explicit part, too, asks whether a mass falls: the speeds of numbers of particles, behind the masses, don't count
    active(i, j, k) = AM.warp_active(falls, i, j, k, grid.Nx, grid.Ny)
    falls = fastest_falls(grid, speeds)
    @test all(active(i, j, k) == any(w[l, j, m] != 0 for w in speeds, l in (32 * ((i - 1) ÷ 32) + 1):(32 * ((i - 1) ÷ 32) + 32), m in k:(k + 1))
              for i in (1, 40), j in 1:8, k in 1:12)
    numbers_only = new_falls(grid)
    foreach(k -> store_falls!(numbers_only, 1, 1, k, (0f0, 0f0, 0f0, 5f0, 5f0)), 1:2)
    @test !AM.warp_active(numbers_only, 1, 1, 1, grid.Nx, grid.Ny)

    # Where there are no warps, the kernel itself only leaves "anything"
    AM.store_fastest_falls!(numbers_only, 1, 1, 1, (0f0, 0f0, 0f0, 0f0, 0f0))
    @test AM.warp_active(numbers_only, 1, 1, 1, grid.Nx, grid.Ny)

    # NaN says "yes" for all of its line
    ice[33, 1, 5] = FT(NaN)
    falls = fastest_falls(grid, speeds)
    @test all(question(falls)(i, 1, k) for i in 33:64, k in 4:5)
    @test hidden(falls) == 0
    @test marks((falls, speeds)) == marks(nothing)
end

@testset "Visiting only the levels where something falls changes no bit [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    constants = ThermodynamicConstants(FT)
    seed = UInt64(232)
    random() = (seed = seed * 6364136223846793005 + 1442695040888963407; FT((seed >> 11) / 2^53))
    random!(field) = map!(_ -> random(), parent(field), parent(field))
    same(a, b) = all(isequal.(a, b))      # (NaN is NaN, and 0 isn't -0)

    # Heights that end within six levels, that can't be halved, and whose halves begin anywhere in the six levels
    for (Nz, compressible) in ((5, true), (12, true), (25, true), (13, false))
        grid = RectilinearGrid(CPU(), FT; size = (64, 4, Nz), halo = (4, 4, 4), x = (0, 64e3), y = (0, 4e3),
                               z = [100 * k * (1 + FT(0.05) * k) for k in 0:Nz], topology = (Periodic, Periodic, Bounded))
        td = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.5))
        # (the fast division gives a processor other last digits in another kernel)
        advection = WENO(FT; order = 5, bounds = (zero(FT), one(FT)), time_discretization = td, weight_computation = NormalDivision)
        dynamics = compressible ? CompressibleDynamics(ExplicitTimeStepping(); reference_potential_temperature = 290) :
                                  AnelasticDynamics(ReferenceState(grid, constants; base_pressure = 1e5, potential_temperature = 290))
        model = AtmosphereModel(grid; dynamics, formulation = compressible ? :LiquidIcePotentialTemperature : :StaticEnergy,
                                thermodynamic_constants = constants, microphysics = SedimentationOnly(Val(:liquid), FT(3), false),
                                scalar_advection = (; ρqʳ = advection))
        set!(model; T = (x, y, z) -> 295 - FT(0.01) * z + sin(x), qᵛ = FT(0.008), qʳ = (x, y, z) -> FT(1e-3) * (1 + cos(x)),
             (compressible ? (; ρ = 1) : (;))...)
        update_state!(model)
        fall = first(values(model.sedimentation))
        fall.advection.time_discretization.Δt[] = 12      # so that a part of the fast falls is left to the implicit solve
        random!(fall.advection.bounds.limiter)

        cloud, rain, ice, wᵗ = (Field{Center, Center, Face}(grid) for _ in 1:4)
        humidities = ntuple(_ -> CenterField(grid), 4)
        condensates = map((w, q, f) -> AM.SedimentingCondensate(w, q, fall.density, f, fall.advection), (cloud, rain, ice, ice), humidities, (1, 1, 0, 1))
        speeds, numbers = (cloud, rain, ice), (Val(1), Val(2), Val(3), Val(3))
        start = CenterField(grid)
        arguments = (wᵗ, model.formulation, model.dynamics, model.thermodynamic_constants, model.microphysics, model.microphysical_fields,
                     AM.specific_prognostic_moisture(model), model.temperature)

        everywhere() = (G = deepcopy(start); launch!(CPU(), grid, :xyz, AM._add_sedimentation_tendency!, G, grid, condensates, arguments..., nothing); parent(G))
        function by_words(falls, parts; speeds = speeds)
            G = deepcopy(start)
            launch!(CPU(), grid, KernelParameters((64, 4, parts), (0, 0, 0)), AM._visit_falling_levels!, G, grid, Val(parts), falls, condensates,
                    numbers, speeds, arguments...; workgroup = Val((32, 4)))
            return parent(G)
        end
        # The implicit part: a warp for each part of a line (`F152`), and each cell by itself, which asks no word
        implicit_arguments(φ, falls) = (φ, grid, FT(12), condensates, wᵗ, AM.total_density(model.dynamics), Base.tail(arguments)..., falls, numbers)
        cell_by_cell() = (φ = deepcopy(start); launch!(CPU(), grid, :xyz, AM._implicit_sedimentation_step!, implicit_arguments(φ, nothing)...); parent(φ))
        function in_parts(falls, parts)
            φ = deepcopy(start)
            launch!(CPU(), grid, KernelParameters((64, 4, parts), (0, 0, 0)), AM._implicit_sedimentation_in_parts!, Val(parts),
                    implicit_arguments(φ, falls)...; workgroup = Val((32, 1)))
            return parent(φ)
        end
        parts_agree(falls = fastest_falls(grid, speeds)) = all(parts -> same(in_parts(falls, parts), cell_by_cell()), (1, 3, 4))
        agree(falls = fastest_falls(grid, speeds); right = everywhere(), options...) = all(parts -> same(by_words(falls, parts; options...), right), 1:2)
        # NaN in the speeds at each face that lies between two levels without a fall: whoever uses them stores another number. (Loading one
        # for nothing doesn't show here. And a level has one bit for both of its faces, so at the end of a fall the 0 of the next face is used)
        function unknown_where_nothing_falls()
            map(speeds) do w
                hidden = deepcopy(w)
                for k in 1:(Nz + 1), j in 1:4, line in (1:32, 33:64)
                    all(w[i, j, m] == 0 for i in line, m in max(k - 1, 1):min(k + 1, Nz + 1)) && foreach(i -> hidden[i, j, k] = NaN, line)
                end
                hidden
            end
        end

        foreach(random!, (start, humidities...))
        wind(i, j, k) = k == 1 ? 0 : 20random() - 10
        fast(share) = random() < share ? -FT(30) * random()^3 : -zero(FT)
        for share_of_levels in (0, 0.2, 0.6, 1), share in (0.1, 1)
            for k in 1:(Nz + 1), j in 1:4, line in (1:32, 33:64), w in speeds
                falls_here = random() < share_of_levels
                foreach(i -> w[i, j, k] = falls_here ? fast(share) : 0, line)
            end
            for q in humidities, k in -3:(Nz + 4), j in 1:4, i in 1:64      # layers with nothing, and with a zero of either sign
                r = random()
                q[i, j, k] = isodd(fld(k, 5)) ? copysign(zero(FT), r - FT(0.5)) : r / 100
            end
            for k in 1:(Nz + 1), j in 1:4, i in 1:64      # some falls stand still in the wind
                wᵗ[i, j, k] = random() < 0.1 ? -rain[i, j, k] : wind(i, j, k)
            end
            @test parts_agree()
            @test share_of_levels == 0 || share < 1 || !same(cell_by_cell(), parent(start))      # (something falls implicitly)
            @test share_of_levels == 0 || share < 1 || !parts_agree(fastest_falls(grid, speeds; scale = 0))
            right = everywhere()
            @test agree(; right)
            @test agree(fastest_falls(grid, speeds; faces = Nz); right)      # nobody writes the word of the uppermost face: it says "anything"
            unknown = unknown_where_nothing_falls()
            @test share_of_levels > 0.2 || any(w -> any(isnan, interior(w)), unknown)
            @test agree(; right, speeds = unknown)
            @test share_of_levels > 0 || same(right, parent(start))
            @test share_of_levels == 0 || share < 1 || !same(right, parent(start))
            @test share_of_levels == 0 || share < 1 || !agree(fastest_falls(grid, speeds; scale = 0); right)      # a wrong word is noticed
        end

        # NaN in a humidity, in a speed, and in the wind, near the middle and at both ends
        for (w, q) in ((rain, humidities[2]), (ice, humidities[4])), k in (1, cld(Nz, 2), cld(Nz, 2) + 1, Nz)
            old = q[40, 1, k], w[7, 2, k], wᵗ[50, 2, k]
            q[40, 1, k], w[7, 2, k], wᵗ[50, 2, k] = NaN, NaN, NaN
            @test any(isnan, everywhere())
            @test agree()
            q[40, 1, k], w[7, 2, k], wᵗ[50, 2, k] = old
        end
    end

    # Only where the words are there, and only for transport that the loaded form knows
    grid = RectilinearGrid(CPU(), FT; size = (64, 8, 12), extent = (1, 1, 1))
    speeds = ntuple(_ -> Field{Center, Center, Face}(grid), 5)
    condensate(speed, advection) = AM.SedimentingCondensate(speed, nothing, nothing, 1, advection)
    bounded = WENO(FT; order = 5, bounds = (zero(FT), one(FT)))
    known, other, speed_of_a_number = condensate(speeds[2], bounded), condensate(speeds[2], WENO(FT; order = 5)), condensate(speeds[4], bounded)
    visits(falls, condensates...) = AM.visits_falling_levels(grid, falls, condensates, speeds, FT)
    @test !visits(new_falls(grid), known)      # switched off
    withenv("AEOLUS_INFRA_ENABLE" => "F232") do
        @test visits(new_falls(grid), known, known) == AM.goes_up_by_words()
        @test !visits(new_falls(grid), known, other)
        @test !visits(new_falls(grid), known, speed_of_a_number)
        @test !visits(AM.FastestFalls{3, 2}(LineWords{2}(CPU(), grid)), known)      # without room for the words of six levels
        @test !visits(nothing, known)
        @test !visits(AM.allocate_warp_mask(CPU(), grid), known)
    end
end
