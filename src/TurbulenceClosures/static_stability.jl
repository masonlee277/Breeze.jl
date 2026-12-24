#####
##### Static stability: how `TKEBasedTurbulenceClosure` diagnoses N² at the cell interfaces.
#####
##### `DryStaticStability` is the gradient ∂z_b of the buoyancy of the dynamics — condensate
##### loading included, latent heating excluded. `MoistStaticStability` switches, where the air
##### is saturated, to the buoyancy frequency of a saturated displacement (Durran & Klemp 1982),
##### in which the parcel condenses as it rises and its latent heating offsets part of the
##### environmental stratification. Both are evaluated once per stage into `closure_fields.N²`.
#####

"""
$(TYPEDEF)

The static stability of [`TKEBasedTurbulenceClosure`](@ref) as the vertical gradient of the
buoyancy of the dynamics, ``N² = ∂_z b = g ∂_z \\ln θᵨ`` with ``θᵨ`` the density potential
temperature: the stratification a parcel feels when displaced without phase change. Condensate
loading is included; the latent heating of a saturated displacement is not. The default is
[`MoistStaticStability`](@ref), which reduces to this where the air is subsaturated.
"""
struct DryStaticStability end

Base.summary(::DryStaticStability) = "DryStaticStability"
Base.show(io::IO, ss::DryStaticStability) = print(io, summary(ss))

@inline static_stabilityᶜᶜᶠ(i, j, k, grid, ::DryStaticStability, buoyancy, tracers) =
    ∂z_b(i, j, k, grid, buoyancy, tracers)

@inline function static_stabilityᶜᶜᶠ(i, j, k, grid, ss::DryStaticStability, buoyancy::AtmosphereModelBuoyancy, tracers)
    s⁻ = cell_stability_state(i, j, k-1, grid, ss, buoyancy, tracers.T, tracers.qᵛᵉ)
    s⁺ = cell_stability_state(i, j, k,   grid, ss, buoyancy, tracers.T, tracers.qᵛᵉ)
    return face_static_stability(s⁻, s⁺, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), ss, buoyancy)
end

"""
$(TYPEDEF)

Static stability using the dry buoyancy gradient in subsaturated air and the saturated
buoyancy frequency of [Durran and Klemp (1982)](@cite DurranKlemp1982) otherwise.
The saturation test excludes precipitating water, while its density loading remains in the
buoyancy frequency. Latent heat follows the microphysics' phase equilibrium. This is the
default for [`TKEBasedTurbulenceClosure`](@ref).
"""
struct MoistStaticStability end

Base.summary(::MoistStaticStability) = "MoistStaticStability"
Base.show(io::IO, ss::MoistStaticStability) = print(io, summary(ss))

@inline function static_stabilityᶜᶜᶠ(i, j, k, grid, ss::MoistStaticStability, buoyancy::AtmosphereModelBuoyancy, tracers)
    s⁻ = cell_stability_state(i, j, k-1, grid, ss, buoyancy, tracers.T, tracers.qᵛᵉ)
    s⁺ = cell_stability_state(i, j, k,   grid, ss, buoyancy, tracers.T, tracers.qᵛᵉ)
    return face_static_stability(s⁻, s⁺, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), ss, buoyancy)
end

@inline function static_stabilityᶜᶜᶠ(i, j, k, grid, ::MoistStaticStability, buoyancy, tracers)
    N²ᵈ = ∂z_b(i, j, k, grid, buoyancy, tracers)
    N²ˢ = saturated_static_stabilityᶜᶜᶠ(i, j, k, grid, buoyancy, tracers.T, tracers.qᵛᵉ)
    saturated = saturatedᶜᶜᶠ(i, j, k, grid, buoyancy, tracers.T, tracers.qᵛᵉ)
    return ifelse(saturated, N²ˢ, N²ᵈ)
end

#####
##### Pointwise thermodynamics for the saturated branch
#####

# The latent heat over `surface` at temperature `T`, ℒ(T) = ℒ₀ + Δcᵖ T, linear in T with the
# vapor-condensate heat capacity difference; over a mixed-phase surface both coefficients
# interpolate between liquid and ice.
@inline latent_heat(T, constants, surface) =
    absolute_zero_latent_heat(constants, surface) + specific_heat_difference(constants, surface) * T

# Temperature, pressure, total density and moisture mass fractions at cell `(i, j, k)`
@inline function moist_stateᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    dynamics = buoyancy.dynamics
    p_field = dynamics_pressure(dynamics)
    ρ_field = total_density(dynamics)

    @inbounds begin
        Tᵢ = T[i, j, k]
        p = p_field[i, j, k]
        ρ = ρ_field[i, j, k]
        qᵛᵉᵢ = qᵛᵉ[i, j, k]
    end

    q = grid_moisture_fractions(i, j, k, grid, buoyancy.microphysics, ρ, qᵛᵉᵢ, buoyancy.microphysical_fields)
    return Tᵢ, p, ρ, q
end

# The anelastic reference density normalizes prognostics but does not give their
# vapor partial pressure. Saturation requires the thermodynamic state density ρᵗʰ.
@inline function local_saturation_specific_humidity(i, j, k, buoyancy, Tᵢ, q)
    constants = buoyancy.thermodynamic_constants
    ρᵗʰ = thermodynamic_state_density(i, j, k, buoyancy.dynamics, Tᵢ, q, constants)
    equilibrium = microphysics_phase_equilibrium(buoyancy.microphysics)
    return saturation_specific_humidity(Tᵢ, ρᵗʰ, constants, equilibrium)
end

@inline function saturation_specific_humidityᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    Tᵢ, p, ρ, q = moist_stateᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    return local_saturation_specific_humidity(i, j, k, buoyancy, Tᵢ, q)
end

@inline function nonprecipitating_waterᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    Tᵢ, p, ρ, q = moist_stateᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    qʳ = precipitating_mass_fraction(i, j, k, buoyancy.microphysics, buoyancy.microphysical_fields)
    return q.vapor + q.liquid + q.ice - qʳ
end

# Single-load cell thermodynamics for `DryStaticStability` and `MoistStaticStability`:
# loads each cell once and computes dry `ln θᵈ` only when the saturated branch is taken.
@inline function cell_stability_state(i, j, k, grid, ::DryStaticStability, buoyancy, T, qᵛᵉ)
    Tᵢ, p, _, q = moist_stateᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    pˢᵗ = standard_pressure(buoyancy.dynamics)
    return log(density_potential_temperature(Tᵢ, p, q, pˢᵗ, buoyancy.thermodynamic_constants))
end

@inline cell_stability_state(i, j, k, grid, ::MoistStaticStability, buoyancy, T, qᵛᵉ) =
    moist_stability_state(i, j, k, grid, buoyancy, T, qᵛᵉ)

# `MoistStaticStability` with the same results, for a kernel whose faces ask an approximate saturation first. A launch chooses it (`with_first_look`)
struct MoistStaticStabilityWithFirstLook end

@inline cell_stability_state(i, j, k, grid, ::MoistStaticStabilityWithFirstLook, buoyancy, T, qᵛᵉ) =
    allow_sparse_branches(eltype(grid)) ? first_look_at_stability(i, j, k, grid, buoyancy, T, qᵛᵉ) :
                                          moist_stability_state(i, j, k, grid, buoyancy, T, qᵛᵉ)

@inline face_static_stability(s⁻, s⁺, Δz⁻¹ᶠ, ::MoistStaticStabilityWithFirstLook, buoyancy) =
    face_static_stability(s⁻, s⁺, Δz⁻¹ᶠ, MoistStaticStability(), buoyancy)

# What a face needs from a cell if the air there is surely unsaturated, and where to find the rest if it isn't. `excess` is how
# much nonprecipitating water there is at most, less 99 % of the approximate saturation.
struct FirstLook{FT, G, B, F, Q}
    lnθᵨ :: FT
    excess :: FT
    i :: Int
    j :: Int
    k :: Int
    grid :: G
    buoyancy :: B
    T :: F
    qᵛᵉ :: Q
end

@inline function first_look_at_stability(i, j, k, grid, buoyancy, T, qᵛᵉ)
    constants = buoyancy.thermodynamic_constants
    Tᵢ, p, ρ, q = moist_stateᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    lnθᵨ = log(density_potential_temperature(Tᵢ, p, q, standard_pressure(buoyancy.dynamics), constants))
    # (what falls is subtracted again, so its rounding counts against a small saturation, too: a ten-thousandth of its parts is far more)
    qᵖ, parts = approximate_precipitating_mass_fraction(i, j, k, grid, buoyancy.microphysics, buoyancy.microphysical_fields, ρ)
    qʷ = q.vapor + q.liquid + q.ice - qᵖ + convert(typeof(Tᵢ), 1e-4) * parts
    ρᵗʰ = thermodynamic_state_density(i, j, k, buoyancy.dynamics, Tᵢ, q, constants)
    equilibrium = microphysics_phase_equilibrium(buoyancy.microphysics)
    excess = qʷ - convert(typeof(Tᵢ), 1 - 10APPROXIMATE_SATURATION_ERROR) * approximate_saturation_specific_humidity(Tᵢ, ρᵗʰ, constants, equilibrium)
    return FirstLook(lnθᵨ, excess, i, j, k, grid, buoyancy, T, qᵛᵉ)
end

@inline exact_stability_state(s::FirstLook) =
    merge(moist_stability_state(s.i, s.j, s.k, s.grid, s.buoyancy, s.T, s.qᵛᵉ), (; s.lnθᵨ))

@inline function face_static_stability(s⁻::FirstLook, s⁺::FirstLook, Δz⁻¹ᶠ, ss::MoistStaticStability, buoyancy)
    # The margin of 1 % is ten times the error of the approximate saturation. NaN isn't below zero, so the exact way decides
    if s⁻.excess + s⁺.excess < 0
        return buoyancy.thermodynamic_constants.gravitational_acceleration * ((s⁺.lnθᵨ - s⁻.lnθᵨ) * Δz⁻¹ᶠ)
    end
    return face_static_stability(exact_stability_state(s⁻), exact_stability_state(s⁺), Δz⁻¹ᶠ, ss, buoyancy)
end

@inline function moist_stability_state(i, j, k, grid, buoyancy, T, qᵛᵉ)
    Tᵢ, p, _, q = moist_stateᶜᶜᶜ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    pˢᵗ = standard_pressure(buoyancy.dynamics)
    lnθᵨ = log(density_potential_temperature(Tᵢ, p, q, pˢᵗ, buoyancy.thermodynamic_constants))
    qᵗ = q.vapor + q.liquid + q.ice
    qʳ = precipitating_mass_fraction(i, j, k, buoyancy.microphysics, buoyancy.microphysical_fields)
    qʷ = qᵗ - qʳ
    qˢ = local_saturation_specific_humidity(i, j, k, buoyancy, Tᵢ, q)
    return (; T = Tᵢ, p, lnθᵨ, qᵗ, qʷ, qˢ)
end

@inline function face_static_stability(s⁻, s⁺, Δz⁻¹ᶠ, ::DryStaticStability, buoyancy)
    g = buoyancy.thermodynamic_constants.gravitational_acceleration
    return g * ((s⁺ - s⁻) * Δz⁻¹ᶠ)
end

@inline function saturated_static_stability_from_states(s⁻, s⁺, Δz⁻¹ᶠ, buoyancy)
    constants = buoyancy.thermodynamic_constants
    g = constants.gravitational_acceleration
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    pˢᵗ = standard_pressure(buoyancy.dynamics)
    ϵ = Rᵈ / Rᵛ

    Tᶠ = (s⁻.T + s⁺.T) / 2
    rˢ⁻ = s⁻.qˢ / (1 - s⁻.qᵗ)
    rˢ⁺ = s⁺.qˢ / (1 - s⁺.qᵗ)
    rᵗ⁻ = s⁻.qᵗ / (1 - s⁻.qᵗ)
    rᵗ⁺ = s⁺.qᵗ / (1 - s⁺.qᵗ)

    rˢ = (rˢ⁻ + rˢ⁺) / 2
    equilibrium = microphysics_phase_equilibrium(buoyancy.microphysics)
    ℒ = latent_heat(Tᶠ, constants, equilibrated_surface(equilibrium, Tᶠ))

    lnθᵈ⁻ = log(s⁻.T) + Rᵈ / cᵖᵈ * log(pˢᵗ / s⁻.p)
    lnθᵈ⁺ = log(s⁺.T) + Rᵈ / cᵖᵈ * log(pˢᵗ / s⁺.p)
    ∂z_lnθ = (lnθᵈ⁺ - lnθᵈ⁻) * Δz⁻¹ᶠ
    ∂z_rˢ = (rˢ⁺ - rˢ⁻) * Δz⁻¹ᶠ
    ∂z_rᵗ = (rᵗ⁺ - rᵗ⁻) * Δz⁻¹ᶠ

    # The ratio of the saturated to the dry adiabatic lapse rate, Γₛ / Γ_d
    A = (1 + ℒ * rˢ / (Rᵈ * Tᶠ)) / (1 + ϵ * ℒ^2 * rˢ / (cᵖᵈ * Rᵈ * Tᶠ^2))

    return g * (A * (∂z_lnθ + ℒ / (cᵖᵈ * Tᶠ) * ∂z_rˢ) - ∂z_rᵗ)
end

@inline function face_static_stability(s⁻, s⁺, Δz⁻¹ᶠ, ::MoistStaticStability, buoyancy)
    g = buoyancy.thermodynamic_constants.gravitational_acceleration
    N²ᵈ = g * ((s⁺.lnθᵨ - s⁻.lnθᵨ) * Δz⁻¹ᶠ)
    saturated = (s⁻.qʷ + s⁺.qʷ) / 2 ≥ (s⁻.qˢ + s⁺.qˢ) / 2
    if !(saturated isa Bool)
        N²ˢ = saturated_static_stability_from_states(s⁻, s⁺, Δz⁻¹ᶠ, buoyancy)
        return ifelse(saturated, N²ˢ, N²ᵈ)
    end
    return saturated ? saturated_static_stability_from_states(s⁻, s⁺, Δz⁻¹ᶠ, buoyancy) : N²ᵈ
end

#####
##### The saturated branch at the face
#####

@inline function saturatedᶜᶜᶠ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    T⁻, _, _, q⁻ = moist_stateᶜᶜᶜ(i, j, k-1, grid, buoyancy, T, qᵛᵉ)
    T⁺, _, _, q⁺ = moist_stateᶜᶜᶜ(i, j, k,   grid, buoyancy, T, qᵛᵉ)
    qʳ⁻ = precipitating_mass_fraction(i, j, k-1, buoyancy.microphysics, buoyancy.microphysical_fields)
    qʳ⁺ = precipitating_mass_fraction(i, j, k,   buoyancy.microphysics, buoyancy.microphysical_fields)
    qʷ⁻ = q⁻.vapor + q⁻.liquid + q⁻.ice - qʳ⁻
    qʷ⁺ = q⁺.vapor + q⁺.liquid + q⁺.ice - qʳ⁺
    qˢ⁻ = local_saturation_specific_humidity(i, j, k-1, buoyancy, T⁻, q⁻)
    qˢ⁺ = local_saturation_specific_humidity(i, j, k,   buoyancy, T⁺, q⁺)
    return (qʷ⁻ + qʷ⁺) / 2 ≥ (qˢ⁻ + qˢ⁺) / 2
end

@inline function saturated_static_stabilityᶜᶜᶠ(i, j, k, grid, buoyancy, T, qᵛᵉ)
    s⁻ = moist_stability_state(i, j, k-1, grid, buoyancy, T, qᵛᵉ)
    s⁺ = moist_stability_state(i, j, k,   grid, buoyancy, T, qᵛᵉ)
    return saturated_static_stability_from_states(s⁻, s⁺, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), buoyancy)
end
