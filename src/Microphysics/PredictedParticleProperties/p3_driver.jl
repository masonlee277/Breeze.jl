using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Advection: is_set, line_index, lines_reached_by_any!, tracer_lines
using Oceananigans.Fields: Center, ZeroField
using Oceananigans.Grids: inactive_cell
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: launch!, @accuracy, with_l2_persistence

using Breeze.AtmosphereModels: AtmosphereModels as AM
using Breeze.AtmosphereModels: AbstractMicrophysicalState, patankar_fraction, patankar_sink_fraction,
                                sequential_sink_fractions

using Breeze: Microphysics

using KernelAbstractions: @kernel, @index, @localmem, @synchronize
using KernelAbstractions.NDIteration: StaticSize

const P3 = PredictedParticlePropertiesMicrophysics

# P3 evolves through RK-stage tendencies; it has no full-Δt operator-split update.
AM.microphysics_model_update!(::P3, model) = nothing

#####
##### Surface air temperature
#####
##### Hallett-Mossop rime splintering is switched off over a warm surface
##### (`maximum_splintering_surface_temperature`); that shutoff is the only part of the
##### scheme that needs a column-bottom value rather than a local one, so the bottom-most
##### active temperature of each column is gathered once per stage into `μ.surface_temperature`.
#####

@kernel function _p3_surface_temperature_kernel!(surface_temperature, temperature_field)
    i, j = @index(Global, NTuple)
    @inbounds surface_temperature[i, j, 1] = temperature_field[i, j, 1]
end

# With an immersed bottom, k = 1 can sit inside the topography, so the lowest active cell
# has to be found by scanning up the column. Branch-free, so it still compiles for the GPU.
@kernel function _p3_immersed_surface_temperature_kernel!(surface_temperature, temperature_field, grid)
    i, j = @index(Global, NTuple)

    FT = eltype(grid)
    bottom_temperature = zero(FT)
    found_active_cell = false

    for k in 1:grid.Nz
        active_cell = !inactive_cell(i, j, k, grid)
        use_this_cell = active_cell & !found_active_cell
        @inbounds local_temperature = temperature_field[i, j, k]
        bottom_temperature = ifelse(use_this_cell, local_temperature, bottom_temperature)
        found_active_cell = found_active_cell | active_cell
    end

    @inbounds surface_temperature[i, j, 1] = bottom_temperature
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill `surface_temperature` with the air temperature of the bottom-most active cell in
each column. Without an immersed boundary every column is active down to `k = 1`, so
this is a plain copy; `ImmersedBoundaryGrid` dispatches to a column scan.
"""
function compute_p3_surface_temperature!(surface_temperature, temperature_field, grid)
    launch!(grid.architecture, grid, :xy, _p3_surface_temperature_kernel!,
            surface_temperature, temperature_field)
    return nothing
end

# TODO: Add a vertically distributed column reduction in Oceananigans. Its distributed
# top/bottom halo fills are currently no-ops, so this column scan is correct for serial
# and horizontally partitioned grids, but cannot broadcast across a z partition.
function compute_p3_surface_temperature!(surface_temperature, temperature_field,
                                         grid::ImmersedBoundaryGrid)
    launch!(grid.architecture, grid, :xy, _p3_immersed_surface_temperature_kernel!,
            surface_temperature, temperature_field, grid)
    return nothing
end

#####
##### Process-rate tendencies
#####
##### "The P3 tendencies" are the tendencies of P3's own microphysical prognostics
##### (ρqᵛ, ρqᶜˡ, ρqʳ, ρnʳ, ρqⁱ, ρnⁱ, ρqᶠ, ρbᶠ, ρqʷⁱ, and the optional ρnᶜˡ/ρnᵃ/ρδqᵛ⁺ˡ).
##### They are computed *jointly*: the coupled donor-budget limiters see every species at
##### once, so one kernel evaluates all of them per cell and adds each straight into `Gⁿ`.
##### The evaluation is fully inlined. Table 1 is bracketed twice per cell: once at the
##### diagnostic ice population (`p3_ice_moments`) and once at the bounded population
##### (`P3IceLookups`, inside `compute_p3_process_rates`). Each ice integral is read at
##### whichever bracket matches the population it belongs to.
#####

# Everything `compute_p3_process_rates` needs at cell (i, j, k), assembled exactly as the
# tendency kernel assembles it, so that the process-rate diagnostics
# (`MicrophysicalProcessRate`) evaluate the very rates that drive the model.
@inline function p3_grid_process_inputs(i, j, k, grid, p3, μ, formulation, dynamics,
                                        constants, ρ_field, velocities, ask_first = Val(false))
    @inbounds begin
        ρ = ρ_field[i, j, k]
        qᵛᵉ = μ.qᵛ[i, j, k]
        surface_temperature = p3 isa WarmOnlyP3 ? zero(ρ) : μ.surface_temperature[i, j, 1]

        ℳ = AM.grid_microphysical_state(i, j, k, grid, p3, μ, ρ, nothing, velocities)
        q = AM.moisture_fractions(p3, ℳ, qᵛᵉ)
        𝒰₀ = AM.diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, q)
        𝒰 = AM.maybe_adjust_thermodynamic_state(𝒰₀, p3, qᵛᵉ, constants)

        # Approximate the resolved diffusional-growth driver with hydrostatic adiabatic
        # expansion from the local vertical velocity. External vapor forcing is
        # intentionally neglected.
        temperature_tendency = p3_adiabatic_temperature_tendency(ℳ, 𝒰, constants)
        pressure_tendency = p3_adiabatic_pressure_tendency(ρ, ℳ, constants)
    end

    properties = p3_process_properties(p3, ρ, ℳ, ask_first)

    return (; ρ, ℳ, 𝒰, properties, surface_temperature, temperature_tendency, pressure_tendency)
end

@inline function add_p3_cell_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                         ρ_field, temperature_field, velocities, condensation_fields, ask_first = Val(false))
    inputs = p3_grid_process_inputs(i, j, k, grid, p3, μ, formulation, dynamics,
                                    constants, ρ_field, velocities, ask_first)

    # Statistics of the `condensation` option; `nothing` for `GridMeanCondensation`
    statistics = subgrid_supersaturation_statistics(i, j, k, grid, p3.condensation, condensation_fields)

    T = @inbounds temperature_field[i, j, k]
    rates = compute_p3_process_rates(p3, inputs.ρ, inputs.ℳ, inputs.𝒰, constants, inputs.properties,
                                     inputs.surface_temperature, inputs.temperature_tendency,
                                     inputs.pressure_tendency, statistics,
                                     GridLiquidRelaxationStage(i, j, k, G, stage), T, ask_first)

    # Scale every transfer to what the coming stage leaves of the species it draws on.
    φ = p3_sink_fractions(i, j, k, G, stage, p3, inputs.ρ, inputs.ℳ, inputs.properties, rates)
    unlimited_condensation = rates.condensation
    rates = patankar_limited_rates(rates, φ)

    excess = stage_vapor_excess_tendency(p3.process_rates, inputs, stage, constants, rates, unlimited_condensation)
    result = p3_tendencies(p3, inputs.ρ, inputs.ℳ, inputs.properties, rates, excess)

    # Read `G` before the process tendencies land on it: each number is relaxed into the size
    # bounds of the mass that the stage start and every tendency leave.
    relaxations = p3_number_relaxations(i, j, k, G, stage, p3, inputs.ρ, inputs.ℳ,
                                        inputs.properties, rates, result)

    rime = p3 isa WarmOnlyP3 ? P3RimeLimits(zero(inputs.ρ), zero(inputs.ρ)) : p3_rime_limits(i, j, k, G, stage, result)

    add_p3_tendencies!(G, i, j, k, grid, p3, result, relaxations, rime)
    return nothing
end

@accuracy approximate @kernel function _p3_add_tendencies_kernel!(G, stage, μ, formulation, dynamics, grid, constants, p3, ρ_field,
                                            temperature_field, velocities, condensation_fields)
    i, j, k = @index(Global, NTuple)
    add_p3_cell_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                            ρ_field, temperature_field, velocities, condensation_fields)
end

@inline function p3_ice_temperature_gate(parameters)
    return max(parameters.freezing_temperature,
               parameters.ice_nucleation_temperature_threshold,
               parameters.maximum_immersion_freezing_temperature,
               parameters.homogeneous_freezing_temperature)
end

@inline p3_activation_supersaturation_threshold(::Nothing, parameters) = parameters.activation_supersaturation_threshold
@inline p3_activation_supersaturation_threshold(aerosol::AerosolActivation, parameters) = aerosol.activation_supersaturation_threshold

# Is a dry cell whose stage began with more vapor than it has now asked whether that vapor could condense? Otherwise it takes the full
# rates, which find out. Signs of zeros in the tendencies change, so it needs fields without -0.0 (F136). Off unless `F149` is in the
# environment variable `AEOLUS_INFRA_ENABLE` when Julia starts. Not for predicted aerosol, whose droplet number changes in its last
# digit, nor for condensation on subgrid saturation
asks_about_start_vapor() = false
@inline asks_about_start_vapor(p3) = asks_about_start_vapor() && isnothing(p3.aerosol) && p3.condensation isa GridMeanCondensation

# A stage gives the vapor that it began with back to the state that the rates see, with its latent heat: the sum is that of
# `implicit_liquid_vapor_rates`. If it isn't above saturation over liquid, nothing condenses, evaporates or is activated in a cell without
# condensate. Numbers of rain or ice without their mass are relaxed by the full rates. (The two sums may be rounded differently, which
# an activation threshold of less than a few last digits would notice.)
@inline function start_vapor_stays_dry(i, j, k, p3, μ, constants, ρ, T, qᵛ, qᵛ⁺ˡ, Δρqᵛ)
    FT = typeof(ρ)
    no_numbers = @inbounds (μ.ρnʳ[i, j, k] == 0) & (μ.ρnⁱ[i, j, k] == 0)
    ℒˡ = vaporization_latent_heat(constants, T)
    ξˡ = liquid_psychrometric_correction(constants, ℒˡ, qᵛ⁺ˡ, FT(vapor_gas_constant(constants)), T)
    vapor_excess = qᵛ - qᵛ⁺ˡ + ξˡ * (Δρqᵛ / ρ)
    threshold = p3_activation_supersaturation_threshold(p3.aerosol, p3.process_rates)
    return no_numbers & (vapor_excess <= 0) & (threshold >= 8eps(FT))
end

# True when a condensate-free cell is subsaturated over liquid with no liquid stage remainder
# or activation trigger; also returns `(ρᵗʰ, qᵛ⁺ˡ)` so cold cells can check ice nucleation.
@inline function p3_clear_liquid_state(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
    FT = typeof(ρ)
    parameters = p3.process_rates
    stage_known = AM.stage_interval_is_known(stage)
    if !(p3.condensation isa GridMeanCondensation) || (!stage_known && !isnothing(p3.aerosol))
        return false, zero(FT), zero(FT)
    end
    @inbounds begin
        ρqᶜˡ = μ.ρqᶜˡ[i, j, k]
        ρqʳ = μ.ρqʳ[i, j, k]
    end
    if (ρqᶜˡ != 0) | (ρqʳ != 0)
        return false, zero(FT), zero(FT)
    end
    Δρqᵛ = zero(FT)
    if stage_known
        ρq̃ᶜˡ = AM.stage_remainder(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ))
        ρq̃ʳ = AM.stage_remainder(i, j, k, G.ρqʳ, stage, Val(:ρqʳ))
        Δρqᵛ = AM.stage_start_value(i, j, k, stage, Val(:ρqᵛ)) - @inbounds(stage.current.ρqᵛ[i, j, k])
        if (ρq̃ᶜˡ != 0) | (ρq̃ʳ > 0) | ((Δρqᵛ > 0) & !asks_about_start_vapor(p3))
            return false, zero(FT), zero(FT)
        end
    end
    q = MoistureMassFractions(qᵛ, zero(FT), zero(FT))
    𝒰 = AM.diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, q)
    ρᵗʰ = density(𝒰, constants, T)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
    clear = (qᵛ <= qᵛ⁺ˡ) & (p3_activation_supersaturation_threshold(p3.aerosol, parameters) >= 0)
    if asks_about_start_vapor(p3) && clear && Δρqᵛ > 0
        clear = start_vapor_stays_dry(i, j, k, p3, μ, constants, ρ, T, qᵛ, qᵛ⁺ˡ, Δρqᵛ)
    end
    return clear, ρᵗʰ, qᵛ⁺ˡ
end

# True when any ice-phase process rate, ice-table lookup, or rime limit can be nonzero.
@inline function p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
    FT = typeof(ρ)
    parameters = p3.process_rates
    @inbounds begin
        ρqⁱ = μ.ρqⁱ[i, j, k]
        ρqʷⁱ = μ.ρqʷⁱ[i, j, k]
    end
    if (ρqⁱ != 0) | (ρqʷⁱ != 0)
        return true
    end

    if AM.stage_interval_is_known(stage)
        ρq̃ⁱ = max(0, AM.stage_remainder(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ))) +
               ifelse(tracks_liquid_on_ice(parameters),
                      max(0, AM.stage_remainder(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ))),
                      zero(FT))
        if ρq̃ⁱ > 0
            return true
        end
    end

    if T > p3_ice_temperature_gate(parameters)
        return false
    end

    clear, ρᵗʰ, qᵛ⁺ˡ = p3_clear_liquid_state(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
    clear || return true

    if T < parameters.ice_nucleation_temperature_threshold
        qᵛ⁺ⁱ = p3_ice_saturation_specific_humidity(T, ρᵗʰ, constants, parameters.freezing_temperature, qᵛ⁺ˡ)
        Sⁱ = (qᵛ - qᵛ⁺ⁱ) / max(qᵛ⁺ⁱ, parameters.floors.saturation_mass_fraction)
        if Sⁱ >= parameters.ice_nucleation_supersaturation_threshold
            return true
        end
    end

    return false
end

@inline function relax_remainder!(i, j, k, tendency, stage, τ, remainder)
    remainder != 0 && (@inbounds tendency[i, j, k] -= remainder / (τ + stage.Δt))
    return nothing
end

@inline function relax_zero_mass_number!(i, j, k, tendency, stage, name, τ, current_density, clamp_nonnegative)
    if AM.stage_interval_is_known(stage)
        relax_remainder!(i, j, k, tendency, stage, τ, AM.stage_remainder(i, j, k, tendency, stage, name))
    else
        value = clamp_nonnegative ? max(0, current_density) : current_density
        value != 0 && (@inbounds tendency[i, j, k] -= value / τ)
    end
    return nothing
end

@inline function add_p3_warm_or_clear_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                                  ρ_field, temperature_field, velocities, condensation_fields, ρ, T, qᵛ)
    parameters = p3.process_rates
    is_clear = T <= p3_ice_temperature_gate(parameters) ||
               first(p3_clear_liquid_state(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G))
    if is_clear
        τ = parameters.sink_limiting_timescale
        stage_known = AM.stage_interval_is_known(stage)
        ρnʳ = stage_known ? zero(ρ) : @inbounds(μ.ρnʳ[i, j, k])
        ρnⁱ = stage_known ? zero(ρ) : @inbounds(μ.ρnⁱ[i, j, k])
        relax_zero_mass_number!(i, j, k, G.ρnʳ, stage, Val(:ρnʳ), τ, ρnʳ, false)
        relax_zero_mass_number!(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ), τ, ρnⁱ, true)
        if p3.aerosol isa AerosolActivation && stage_known
            relax_zero_mass_number!(i, j, k, G.ρnᶜˡ, stage, Val(:ρnᶜˡ), τ, zero(ρ), false)
        end
    else
        add_p3_cell_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                ρ_field, temperature_field, velocities, condensation_fields)
    end
    return nothing
end

#####
##### Ask everything about a cell without ice at once
#####

# An array of which a kernel has loaded the one value that it needs, for functions that expect the array
struct LoadedValue{FT}
    value :: FT
end

@inline Base.getindex(loaded::LoadedValue, i, j, k) = loaded.value

@inline name_of(::Val{name}) where name = name
@inline as_fields(names, values) = NamedTuple{map(name_of, names)}(map(LoadedValue, values))
@inline loaded(i, j, k, fields, names) = map(name -> @inbounds(getproperty(fields, name_of(name))[i, j, k]), names)
@inline loaded_at_start(i, j, k, stage, names) = map(name -> AM.stage_start_value(i, j, k, stage, name), names)
@inline zeros_of(names, FT) = map(name -> zero(FT), names)

@inline merge_start(initial, begun) = merge(initial, begun)
@inline merge_start(::Nothing, begun) = nothing

const LIQUID = (Val(:ρqᶜˡ), Val(:ρqʳ))
const WATER = (Val(:ρqⁱ), Val(:ρqʷⁱ), LIQUID..., Val(:ρnʳ), Val(:ρnⁱ))
const VAPOR = (Val(:ρqᵛ),)

# `lines` are the words of `lines_reached_by_any!` for all of `WATER`: without a cell's bit nothing of it is there now, and nothing comes.
# The stage may start from a time when there was some
@inline may_have_water(::Nothing, i, j, k) = true
@inline may_have_water(lines, i, j, k) = is_set(lines, k, line_index(i), j)

@inline dry_at_start(i, j, k, ::Nothing, from_initial, FT) = zeros_of(WATER, FT)
@inline dry_at_start(i, j, k, initial, from_initial, FT) = from_initial ? loaded(i, j, k, initial, WATER) : zeros_of(WATER, FT)

# Each question about a cell waits for the arrays that it loads, and the next one begins after the answer. A cell without ice gets to nearly
# all of them, so it loads their arrays together, and the same functions read the values. Returns whether the cell needs the rates of ice, or
# else whether it only has numbers without mass to relax, and what the stage leaves of these numbers. For `lines` see `may_have_water`.
#
# Only where the interval of the stage is known, and for the scheme whose warm cells ask nothing else (`asks_at_once`).
@inline function ask_at_once(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ_field, temperature_field, stage, G, lines = nothing)
    FT = eltype(grid)
    # The line is asked together with the ice: asked before it, it would be one more wait for each line with water
    is_wet = may_have_water(lines, i, j, k)
    @inbounds has_ice = is_wet & ((μ.ρqⁱ[i, j, k] != 0) | (μ.ρqʷⁱ[i, j, k] != 0))
    has_ice && return true, false, zero(FT), zero(FT)

    # A cell with ice needs none of these. Loaded before the question, each warp with nothing but ice would load two arrays for nothing
    @inbounds ρ, T, qᵛ = ρ_field[i, j, k], temperature_field[i, j, k], μ.qᵛ[i, j, k]
    if is_wet
        liquid, tendencies = loaded(i, j, k, μ, LIQUID), loaded(i, j, k, G, WATER)
        water_at_start = loaded_at_start(i, j, k, stage, WATER)
    else
        liquid, tendencies = zeros_of(LIQUID, FT), zeros_of(WATER, FT)
        water_at_start = dry_at_start(i, j, k, stage.initial, stage.from_initial, FT)
    end
    vapor_at_start, vapor = loaded_at_start(i, j, k, stage, VAPOR), loaded(i, j, k, stage.current, VAPOR)

    μ = merge(μ, as_fields(LIQUID, liquid), (; ρqⁱ = ZeroField(FT), ρqʷⁱ = ZeroField(FT)))
    G = merge(G, as_fields(WATER, tendencies))
    # Nobody behind this asks for the present water of the stage, so `current` gets what the stage starts from, too
    begun = as_fields((WATER..., VAPOR...), (water_at_start..., vapor_at_start...))
    stage = AM.StageStart(merge_start(stage.initial, begun), merge(stage.current, begun, as_fields(VAPOR, vapor)),
                          stage.from_initial, stage.Δt, stage.separate_tendencies)

    rain_number = AM.stage_remainder(i, j, k, G.ρnʳ, stage, Val(:ρnʳ))
    ice_number = AM.stage_remainder(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ))
    needs_ice = p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
    is_clear = T <= p3_ice_temperature_gate(p3.process_rates) ||
               first(p3_clear_liquid_state(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G))
    return needs_ice, is_clear, rain_number, ice_number
end

# Off unless `F199` is in the environment variable `AEOLUS_INFRA_ENABLE`
asks_at_once(p3, stage) = switched_on("F199") && isnothing(p3.aerosol) && p3.condensation isa GridMeanCondensation &&
                          AM.stage_interval_is_known(stage)

# The words of the lines that `ask_at_once` asks, or `nothing`. They come from the mass fractions, and the kernels read densities. A density
# above the leftovers has a fraction that isn't zero, so the smaller ones have to be cleared. Off unless `F164` is in `AEOLUS_INFRA_ENABLE`
function lines_with_water(p3, model)
    switched_on("F164") && AM.should_flush_p3_subfloor(p3) && clears_leftovers() || return nothing
    names = map(name_of, WATER)
    lines = map(name -> tracer_lines(model.advection[name]), names)
    fractions = map(name -> model.microphysical_fields[AM.specific_field_name(name)], names)
    return lines_reached_by_any!(lines, fractions, model.grid)
end

@inline pack_warp_coord(x_warp, j, k) = (x_warp % UInt32) | (((j - 1) % UInt32) << 10) | (((k - 1) % UInt32) << 21)

@inline coord_and_mask(row, mask, x_warp, first_j, k) = (pack_warp_coord(x_warp, first_j + row - 1, k), mask)

@inline function unpack_warp_coord(coord::UInt32)
    x_warp = Int(coord & UInt32(0x3ff))
    j = Int((coord >>> 10) & UInt32(0x7ff)) + 1
    k = Int(coord >>> 21) + 1
    return x_warp, j, k
end

@accuracy approximate @kernel function _p3_warm_tendencies_kernel!(G, stage, μ, formulation, dynamics, grid, constants, p3, ρ_field,
                                             temperature_field, velocities, condensation_fields)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ = ρ_field[i, j, k]
        T = temperature_field[i, j, k]
        qᵛ = μ.qᵛ[i, j, k]
    end
    if !p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
        add_p3_warm_or_clear_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                         ρ_field, temperature_field, velocities, condensation_fields, ρ, T, qᵛ)
    end
end

# The warps of a workgroup, one for each of its `rows` along y, list themselves `together` (`list_active_warps!`), or each for itself.
# With `at_once`, a cell asks all its questions before that (`ask_at_once`, also for `lines`)
@accuracy approximate @kernel function _p3_warm_tendencies_compact_kernel!(ice_active_warps, ice_active_count, ::Val{rows}, ::Val{together}, ::Val{at_once}, lines,
                                                     G, stage, μ, formulation, dynamics, grid, constants, p3,
                                                     ρ_field, temperature_field, velocities, condensation_fields) where {rows, together, at_once}
    i, j, k = @index(Global, NTuple)
    lane, row = @index(Local, NTuple)
    masks = @localmem UInt32 (rows,)
    in_bounds = i <= grid.Nx

    FT = eltype(grid)
    ρ = zero(FT)
    T = zero(FT)
    qᵛ = zero(FT)
    needs_ice = false
    is_clear = false
    rain_number = zero(FT)
    ice_number = zero(FT)
    if in_bounds
        if at_once
            needs_ice, is_clear, rain_number, ice_number =
                ask_at_once(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ_field, temperature_field, stage, G, lines)
        else
            @inbounds begin
                ρ = ρ_field[i, j, k]
                T = temperature_field[i, j, k]
                qᵛ = μ.qᵛ[i, j, k]
            end
            needs_ice = p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
        end
    end

    # Padded ndrange along x guarantees all 32 lanes reach this ballot uniformly.
    mask = warp_ballot(needs_ice)
    lane == 1 && (@inbounds masks[row] = mask)
    if together
        @synchronize()
    end

    if lane == 1 && (row == 1 || !together)
        rows_to_list = together ? (1:min(rows, grid.Ny - j + 1)) : (row:row)
        list_active_warps!(coord_and_mask, ice_active_warps, ice_active_count, masks, rows_to_list, (i - 1) >>> 5, j - row + 1, k)
    end

    if in_bounds && !needs_ice
        if !at_once
            add_p3_warm_or_clear_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                             ρ_field, temperature_field, velocities, condensation_fields, ρ, T, qᵛ)
        elseif is_clear
            τ = p3.process_rates.sink_limiting_timescale
            relax_remainder!(i, j, k, G.ρnʳ, stage, τ, rain_number)
            relax_remainder!(i, j, k, G.ρnⁱ, stage, τ, ice_number)
        else
            add_p3_cell_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                    ρ_field, temperature_field, velocities, condensation_fields)
        end
    end
end

@accuracy approximate @kernel function _p3_ice_tendencies_kernel!(G, stage, μ, formulation, dynamics, grid, constants, p3, ρ_field,
                                            temperature_field, velocities, condensation_fields)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ = ρ_field[i, j, k]
        T = temperature_field[i, j, k]
        qᵛ = μ.qᵛ[i, j, k]
    end
    if p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
        add_p3_cell_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                ρ_field, temperature_field, velocities, condensation_fields)
    end
end

@accuracy approximate @kernel function _p3_warm_tendencies_sparse_warp_kernel!(ice_warp_mask,
                                                         G, stage, μ, formulation, dynamics, grid, constants, p3,
                                                         ρ_field, temperature_field, velocities, condensation_fields)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ = ρ_field[i, j, k]
        T = temperature_field[i, j, k]
        qᵛ = μ.qᵛ[i, j, k]
    end
    needs_ice = p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
    AM.mark_warp_active!(ice_warp_mask, i, j, k, grid.Nx, grid.Ny, needs_ice)
    if !needs_ice
        add_p3_warm_or_clear_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                         ρ_field, temperature_field, velocities, condensation_fields, ρ, T, qᵛ)
    end
end

@accuracy approximate @kernel function _p3_ice_tendencies_sparse_warp_kernel!(ice_warp_mask,
                                                        G, stage, μ, formulation, dynamics, grid, constants, p3,
                                                        ρ_field, temperature_field, velocities, condensation_fields)
    i, j, k = @index(Global, NTuple)
    AM.warp_active(ice_warp_mask, i, j, k, grid.Nx, grid.Ny) || return nothing
    @inbounds begin
        ρ = ρ_field[i, j, k]
        T = temperature_field[i, j, k]
        qᵛ = μ.qᵛ[i, j, k]
    end
    if p3_cell_needs_ice(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ, T, qᵛ, stage, G)
        add_p3_cell_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                ρ_field, temperature_field, velocities, condensation_fields)
    end
end

@accuracy approximate @kernel function _p3_ice_tendencies_compacted_kernel!(ice_active_warps, ice_active_count,
                                                      G, stage, μ, formulation, dynamics, grid, constants, p3,
                                                      ρ_field, temperature_field, velocities, condensation_fields, ask_first)
    thread_index = @index(Global, Linear) - 1
    lane_offset = thread_index & 31
    warp_index = thread_index >>> 5
    active_warps = @inbounds Int(ice_active_count[1])

    if warp_index < active_warps
        coord, mask = @inbounds ice_active_warps[warp_index + 1]
        if ((mask >>> lane_offset) & UInt32(1)) != UInt32(0)
            x_warp, j, k = unpack_warp_coord(coord)
            i = (x_warp << 5) + lane_offset + 1
            add_p3_cell_tendencies!(i, j, k, G, stage, μ, formulation, dynamics, grid, constants, p3,
                                    ρ_field, temperature_field, velocities, condensation_fields, ask_first)
        end
    end
end

@inline stage_vapor_excess_tendency(::ProcessRate{FT, DiagnosticVaporExcess}, inputs, stage, constants,
                                    rates, unlimited_condensation) where FT = zero(inputs.ρ)

# The prognostic vapor excess follows the phase changes that the stage applies: the limited
# `rates`, over the stage interval. As in `final_prognostic_vapor_excess_tendency`, they are
# projected from the aligned state, and the alignment itself is left out: it moves the host
# toward the prognostic vapor excess over `sink_limiting_timescale` and is not a tendency of
# that excess. Projected from the host's unaligned state instead, the prognostic excess would be
# drawn to the host's diagnosed one wherever the stage applies less than the whole alignment.
# The change is the difference between the vapor excess diagnosed after and before the phase
# changes at that one state. The aligned state does not always reach the prognostic vapor
# excess (the alignment evaporates no more cloud than there is, and is first order), and
# measured from the prognostic value the difference would move it to the host's in one stage
# with no phase change at all.
# `rates.condensation` carries the alignment, limited by the same fraction as the condensation
# it is part of; `unlimited_condensation` is that rate before the limit. Liquid includes cloud,
# rain and the coating on ice.
@inline function stage_vapor_excess_tendency(parameters::ProcessRate{FT, PrognosticVaporExcess},
                                             inputs, stage, constants, rates, unlimited_condensation) where FT
    (; ρ, 𝒰) = inputs
    q = 𝒰.moisture_mass_fractions
    known = AM.stage_interval_is_known(stage)
    τ = max(parameters.sink_limiting_timescale, eps(typeof(ρ)))
    Δt = ifelse(known, stage.Δt, τ)

    alignment_rate = rates.prognostic_vapor_excess_adjustment
    cloud_water_adjustment = τ * alignment_rate
    applied_alignment_rate = alignment_rate * safe_divide(rates.condensation, unlimited_condensation, one(ρ))

    Δqᵛ = Δt * (tendency_ρqᵛ(rates, one(ρ)) + applied_alignment_rate)
    Δqⁱ = Δt * tendency_ρqⁱ(rates, one(ρ))
    qᵛ = q.vapor - cloud_water_adjustment
    qˡ = q.liquid + cloud_water_adjustment
    final = vapor_excess_after_moisture_update(𝒰, qᵛ + Δqᵛ, qˡ - Δqᵛ - Δqⁱ, q.ice + Δqⁱ, constants)

    𝒰ᵃ = with_moisture(𝒰, MoistureMassFractions(qᵛ, qˡ, q.ice))
    T = temperature(𝒰ᵃ, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(T, density(𝒰ᵃ, constants), constants, PlanarLiquidSurface())
    initial = qᵛ - qᵛ⁺ˡ
    forcing = external_vapor_excess_forcing(qᵛ⁺ˡ, vaporization_latent_heat(constants, T), T,
                                            air_pressure(𝒰ᵃ, constants), inputs.temperature_tendency,
                                            inputs.pressure_tendency, constants)
    return ρ * ifelse(known, (final - initial) / Δt + forcing, rates.prognostic_vapor_excess_tendency)
end

#####
##### The stage of the implicit liquid relaxation
#####

# The stage that the implicit liquid relaxation advances over, at cell `(i, j, k)`. It holds only
# what the kernel already has, and the tendencies `G` are read where the relaxation needs them
# (`liquid_relaxation_stage`), so nothing more is carried through the process rates. `G` is read
# before the P3 tendencies are added.
struct GridLiquidRelaxationStage{I, G, S}
    i :: I
    j :: I
    k :: I
    tendencies :: G
    stage :: S
end

# What the stage start and every other tendency leave of the cloud, the rain and the liquid
# coating of ice, per unit mass, the vapor that the stage starts with above the current
# fields, which the rates are evaluated at, and the vapor tendency accumulated so far.
@inline function liquid_relaxation_stage(grid_stage::GridLiquidRelaxationStage, aerosol, ρ)
    i, j, k = grid_stage.i, grid_stage.j, grid_stage.k
    G = grid_stage.tendencies
    stage = grid_stage.stage
    active = AM.stage_interval_is_known(stage)
    Δt = ifelse(active, stage.Δt, zero(stage.Δt))
    qᶜˡ = AM.stage_remainder(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ)) / ρ
    nᶜˡ = p3_cloud_number_remainder(i, j, k, G, stage, aerosol) / ρ
    qʳ = AM.stage_remainder(i, j, k, G.ρqʳ, stage, Val(:ρqʳ)) / ρ
    qʷⁱ = AM.stage_remainder(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ)) / ρ
    @inbounds ρqᵛ = stage.current.ρqᵛ[i, j, k]
    Δqᵛ = (AM.stage_start_value(i, j, k, stage, Val(:ρqᵛ)) - ρqᵛ) / ρ
    Gᵛ = AM.accumulated_tendency(i, j, k, G.ρqᵛ, stage, Val(:ρqᵛ)) / ρ
    unbounded = convert(typeof(Δt), Inf)
    return LiquidRelaxationStage(Δt, ifelse(active, qᶜˡ, zero(qᶜˡ)), ifelse(active, nᶜˡ, zero(nᶜˡ)), active,
                                 ifelse(active, Δqᵛ, zero(Δqᵛ)),
                                 ifelse(active, qʳ, unbounded), ifelse(active, qʷⁱ, unbounded),
                                 ifelse(active, Gᵛ, zero(Gᵛ)))
end

@inline liquid_interval(s::GridLiquidRelaxationStage, fallback) =
    ifelse(AM.stage_interval_is_known(s.stage), s.stage.Δt, fallback)

@inline liquid_relaxation_is_active(grid_stage::GridLiquidRelaxationStage) =
    AM.stage_interval_is_known(grid_stage.stage)

@inline p3_cloud_number_remainder(i, j, k, G, stage, ::Nothing) = zero(stage.Δt)
@inline p3_cloud_number_remainder(i, j, k, G, stage, ::AerosolActivation) =
    AM.stage_remainder(i, j, k, G.ρnᶜˡ, stage, Val(:ρnᶜˡ))

#####
##### Patankar-limited sinks
#####
#
# The process rates budget each sink against the state they are evaluated at, over
# `sink_limiting_timescale`. The time stepper applies them to the state the coming stage
# starts from, over the stage interval `Δt`, alongside transport. On the grid every explicit
# sink is therefore advanced in Patankar form: each transfer is scaled by the
# `AtmosphereModels.patankar_sink_fraction` of the species it draws on.
#
# The transfers that are relaxed implicitly over the stage (`implicit_liquid_relaxation.jl`:
# the vapor exchange of cloud liquid and rain, and droplet activation) are already advanced
# over `Δt`, and the Patankar fraction would limit them a second time. They are drawn first
# from their donor, in full, and the explicit sinks of that donor are advanced in Patankar
# form against what they leave (`AtmosphereModels.sequential_sink_fractions`):
#
#   * cloud evaporation from cloud liquid, a relaxation of the cloud itself, which asks for no
#     more than the stage leaves of it;
#   * condensation on cloud and rain and the seed mass of activation from vapor, which they
#     relax toward saturation and so leave positive;
#   * rain evaporation from rain. It relaxes the vapor deficit, not the rain, so it can ask for
#     more rain than there is, and is then limited to the rain the stage leaves;
#   * activation from the aerosol reservoir, whose only sink it is.
#
# Each first draw is limited to what the stage leaves of its donor, which is what keeps the
# donor non-negative where the stage starts from a state other than the one the rates saw.
#
# A number sink that removes no mass (rain self-collection, ice aggregation) is budgeted
# against less than the number the stage leaves. The mass that the stage leaves of rain or ice
# needs a minimum number `n_min` to be carried by the largest particles the scheme admits
# (`minimum_rain_slope` for rain, the tabulated lower λ bound for ice), and such a sink is
# advanced in Patankar form against what the number holds above it, `max(0, ñ - n_min)`, with
# `ñ` what the sinks that remove number with mass leave. It therefore approaches `n_min` and
# never passes it, for any `Δt`. Where `ñ` is already below `n_min` the sink is switched off.
# The sinks that remove number with mass keep the fraction of the mass they remove and are not
# floored. Limited against the whole number, a number-only sink can leave mass with almost no
# number, which the size bounds then give the largest, fastest-falling particles.
#
# Before the first time step the rates are the explicit ones and every fraction is one.

struct P3SinkFractions{FT}
    vapor :: FT              # explicit vapor sinks: deposition, nucleation, coating condensation
    cloud :: FT              # explicit cloud sinks
    rain :: FT               # explicit rain sinks
    cloud_number :: FT       # cloud droplet number sinks (one where the number is prescribed)
    splintering :: FT        # splinter production, weighted by the limited riming it follows
    homogeneous_number_excess :: FT  # a rate [1/kg/s], not a fraction: frozen number above the ice number cap
    rain_number :: FT
    ice :: FT
    ice_number :: FT
    coating :: FT
    aerosol :: FT            # activation, drawn from the aerosol reservoir
    condensation :: FT       # implicit vapor sinks, drawn first: condensation on cloud and rain, activation
    cloud_evaporation :: FT  # drawn first from cloud liquid
    rain_evaporation :: FT   # drawn first from rain
    rain_number_evaporation :: FT  # drawn first from rain number, with the rain mass
    rain_self_collection :: FT  # number-only rain sink, floored at the size bound of the rain left
    aggregation :: FT           # number-only ice sink, floored at the size bound of the ice left
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The fraction on a number-only loss rate `number_only_loss` of a number density of which the
stage and the sinks that remove number with mass leave `ñ`, where the mass left needs at
least `n_min`. The loss is weighted by the Patankar fraction against `max(0, ñ - n_min)`, so
the number approaches `n_min` and does not pass it for any `Δt`, and is zero where `ñ` is
below `n_min`. It is no larger than `φ`, the Patankar fraction of all the explicit number
sinks together, to which it reduces where `n_min` is zero. One where the stage interval is
not `known`.
"""
@inline function floored_sink_fraction(φ, ñ, n_min, Δt, number_only_loss, known)
    φᶠ = min(φ, patankar_fraction(ñ - n_min, Δt, number_only_loss))
    return ifelse(known, φᶠ, one(φ))
end

@inline function p3_sink_fractions(i, j, k, G, stage, p3::P3, ρ, ℳ, properties, rates::P3ProcessRates)
    liquid_on_ice = liquid_fraction_routing_active(p3.process_rates)
    condensation = max(0, rates.condensation)
    cloud_evaporation = max(0, -rates.condensation)
    deposition = max(0, rates.deposition)
    sublimation = max(0, -rates.deposition)

    # Vapor: the implicit condensation and activation first, then the explicit sinks
    liquid_condensation = condensation + rates.ccn_activation_mass + rates.rain_condensation
    vapor_loss = deposition + rates.nucleation_mass + rates.coating_condensation

    cloud_loss = rates.autoconversion + rates.accretion + rates.cloud_riming +
                 rates.cloud_freezing_mass + rates.cloud_homogeneous_mass +
                 rates.cloud_warm_collection + rates.wet_growth_cloud + rates.wet_growth_shedding

    rain_loss = rates.rain_riming + rates.rain_freezing_mass +
                rates.rain_homogeneous_mass + rates.rain_warm_collection + rates.wet_growth_rain

    # Evaporation removes drops in proportion to mass (`rain_evaporation_number = nʳ/qʳ ×
    # rain_evaporation`), so it is drawn first from rain number as from rain mass, and both lose
    # the same fraction of what they hold.
    # The other rain number sinks accompany a mass transfer, except self-collection.
    rain_number_loss_with_mass = rates.rain_riming_number + rates.rain_freezing_number +
                                 rates.rain_homogeneous_number + rates.rain_warm_collection_number
    rain_number_loss = rates.rain_self_collection + rain_number_loss_with_mass

    ice_loss = sublimation + rates.partial_melting + rates.complete_melting

    # `ni_limit` is a relaxation, advanced implicitly with the number corrections.
    ice_number_loss_with_mass = rates.melting_number + rates.sublimation_number
    ice_number_loss = ice_number_loss_with_mass + rates.aggregation

    coating_shedding = ifelse(liquid_on_ice, rates.wet_growth_shedding, zero(ρ))
    coating_loss = rates.shedding + rates.refreezing + rates.coating_evaporation + coating_shedding

    κᵛ, φᵛ = sequential_sink_fractions(i, j, k, G.ρqᵛ, stage, Val(:ρqᵛ), ρ * liquid_condensation, ρ * vapor_loss)
    κᶜˡ, φᶜˡ = sequential_sink_fractions(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ), ρ * cloud_evaporation, ρ * cloud_loss)
    κʳ, φʳ = sequential_sink_fractions(i, j, k, G.ρqʳ, stage, Val(:ρqʳ), ρ * rates.rain_evaporation, ρ * rain_loss)
    κⁿʳ, φⁿʳ = sequential_sink_fractions(i, j, k, G.ρnʳ, stage, Val(:ρnʳ),
                                         ρ * rates.rain_evaporation_number, ρ * rain_number_loss)

    φⁿᶜˡ = cloud_number_sink_fraction(i, j, k, G, stage, p3.aerosol, p3, ρ, ℳ, properties, rates)

    # The number-only sinks, floored at the fewest particles that can carry the mass the stage
    # and the mass sinks leave. A loss `L` that is weighted by `φ` leaves `c̃ - φ Δt L` of the
    # `c̃` it is drawn from. The sinks that are scaled by the smaller of two fractions are
    # counted as `patankar_limited_rates` scales them.
    Δt = stage.Δt
    known = AM.stage_interval_is_known(stage)

    ρqʳ_left = max(0, max(0, AM.stage_remainder(i, j, k, G.ρqʳ, stage, Val(:ρqʳ))) -
                      Δt * ρ * (κʳ * rates.rain_evaporation + φʳ * rain_loss))
    ρnʳ_min = rain_number_from_slope(ρqʳ_left, p3.process_rates.minimum_rain_slope, p3.process_rates)
    ρnʳ_left = max(0, AM.stage_remainder(i, j, k, G.ρnʳ, stage, Val(:ρnʳ))) -
               Δt * ρ * (min(κʳ, κⁿʳ) * rates.rain_evaporation_number +
                         min(φʳ, φⁿʳ) * rain_number_loss_with_mass)
    φˢᶜ = floored_sink_fraction(φⁿʳ, ρnʳ_left, ρnʳ_min, Δt, ρ * rates.rain_self_collection, known)
    φᵃ = aerosol_sink_fraction(i, j, k, G, stage, p3.aerosol, ρ * rates.ccn_activation_number)

    if p3 isa WarmOnlyP3
        return P3SinkFractions(φᵛ, φᶜˡ, φʳ, φⁿᶜˡ, one(ρ), zero(ρ), φⁿʳ, one(ρ), one(ρ), one(ρ),
                               φᵃ, κᵛ, κᶜˡ, κʳ, κⁿʳ, φˢᶜ, one(ρ))
    end

    φⁱ = patankar_sink_fraction(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ), ρ * ice_loss)
    φⁿⁱ = patankar_sink_fraction(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ), ρ * ice_number_loss)
    φʷⁱ = patankar_sink_fraction(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ), ρ * coating_loss)

    # The ice mass that sets the size bound includes the liquid coating where it is tracked.
    ρqʷⁱ_left = max(0, AM.stage_remainder(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ))) -
                Δt * ρ * (φʷⁱ * (coating_loss - coating_shedding) + min(φᶜˡ, φʷⁱ) * coating_shedding)
    ρqⁱ_left = max(0, max(0, AM.stage_remainder(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ))) - Δt * ρ * φⁱ * ice_loss) +
               ifelse(liquid_on_ice, max(0, ρqʷⁱ_left), zero(ρ))
    ρnⁱ_min = properties.nⁱ_minimum_per_mass * ρqⁱ_left
    dry_number_loss = rates.melting_number + (rates.sublimation_number - rates.coating_evaporation_number)
    limited_number_loss = min(φⁱ, φⁿⁱ) * dry_number_loss + min(φʷⁱ, φⁿⁱ) * rates.coating_evaporation_number
    ρnⁱ_left = max(0, AM.stage_remainder(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ))) -
               Δt * ρ * limited_number_loss
    φᵃᵍᵍ = floored_sink_fraction(φⁿⁱ, ρnⁱ_left, ρnⁱ_min, Δt, ρ * rates.aggregation, known)

    # Splinter production is linear in each riming rate, with a configurable cloud weight.
    cloud_rime = rates.cloud_riming * p3.process_rates.splintering_cloud_riming_scale
    φˢᵖˡ = safe_divide(φᶜˡ * cloud_rime + φʳ * rates.rain_riming, cloud_rime + rates.rain_riming, one(ρ))

    # Homogeneous freezing only hands ice as many frozen drops as fit after
    # the other limited gains and losses. Every frozen drop leaves its liquid donor.
    cn = min(φᶜˡ, φⁿᶜˡ)
    rn = min(φʳ, φⁿʳ)
    ordinary_gain = φᵛ * rates.nucleation_number + cn * rates.cloud_freezing_number +
                    rn * rates.rain_freezing_number + φˢᵖˡ * rates.splintering_number
    ordinary_number = ρnⁱ_left + Δt * ρ * (ordinary_gain - φᵃᵍᵍ * rates.aggregation)
    capacity = max(0, p3.process_rates.maximum_ice_number_density - ordinary_number)
    frozen_number = cn * rates.cloud_homogeneous_number + rn * rates.rain_homogeneous_number
    excess = ifelse(known, max(0, frozen_number - capacity / (ρ * Δt)), rates.homogeneous_number_excess)

    return P3SinkFractions(
        φᵛ, φᶜˡ, φʳ, φⁿᶜˡ, φˢᵖˡ, excess, φⁿʳ, φⁱ, φⁿⁱ, φʷⁱ,
        φᵃ, κᵛ, κᶜˡ, κʳ, κⁿʳ, φˢᶜ, φᵃᵍᵍ)
end

@inline cloud_number_sink_fraction(i, j, k, G, stage, ::Nothing, p3, ρ, ℳ, properties, rates) = one(ρ)
@inline function cloud_number_sink_fraction(i, j, k, G, stage, ::AerosolActivation, p3, ρ, ℳ, properties, rates)
    loss = cloud_number_loss(rates, ρ, properties.Nᶜˡ, ℳ.qᶜˡ, p3)
    return patankar_sink_fraction(i, j, k, G.ρnᶜˡ, stage, Val(:ρnᶜˡ), ρ * loss)
end

# Activation draws on the aerosol reservoir only where that reservoir is prognostic. It is the
# reservoir's only sink, so it is limited to what the stage leaves of the reservoir and no further.
@inline aerosol_sink_fraction(i, j, k, G, stage, aerosol, L) = one(L)
@inline aerosol_sink_fraction(i, j, k, G, stage, ::AerosolActivation{<:Any, true}, L) =
    first(sequential_sink_fractions(i, j, k, G.ρnᵃ, stage, Val(:ρnᵃ), L, zero(L)))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The process `rates` with each transfer scaled by the `P3SinkFractions` `φ` of the
species it draws on: the Patankar fraction for an explicit transfer, and the fraction of an
implicitly relaxed transfer that the stage leaves of its donor, which is one wherever the
transfer fits. A number rate that accompanies a mass transfer takes the smaller of
the mass and number fractions, so it never removes more particles than its mass does mass.
A number rate that removes no mass (rain self-collection, ice aggregation) takes the
fraction floored at the size bound of the mass that is left.
Sources that draw on no prognostic, and the number relaxations, are unchanged.
"""
@inline function patankar_limited_rates(rates::P3ProcessRates, φ::P3SinkFractions)
    v, c, r, i, w = φ.vapor, φ.cloud, φ.rain, φ.ice, φ.coating
    cn = min(c, φ.cloud_number)
    rn = min(r, φ.rain_number)
    in = min(i, φ.ice_number)
    cw = min(c, w)
    condensation = φ.condensation
    activation = min(condensation, φ.aerosol)
    evaporation = φ.rain_evaporation

    coating_number = rates.coating_evaporation_number * min(w, φ.ice_number)
    return P3ProcessRates(
        rates.condensation * ifelse(rates.condensation > 0, condensation, φ.cloud_evaporation),
        rates.autoconversion * cn,
        rates.accretion * cn,
        rates.cloud_self_collection * φ.cloud_number,
        rates.rain_evaporation * evaporation,
        rates.rain_evaporation_number * min(evaporation, φ.rain_number_evaporation),
        rates.rain_self_collection * φ.rain_self_collection,
        rates.rain_breakup,
        rates.deposition * ifelse(rates.deposition > 0, v, i),
        rates.partial_melting * i,
        rates.complete_melting * i,
        rates.melting_number * in,
        rates.clipping_dry_mass * i,
        rates.clipping_rime_mass * i,
        rates.clipping_rime_volume * i,
        rates.post_process_clipping,
        (rates.sublimation_number - rates.coating_evaporation_number) * in + coating_number,
        coating_number,
        rates.aggregation * φ.aggregation,
        rates.ni_limit,
        rates.cloud_riming * c,
        rates.cloud_riming_number * cn,
        rates.rain_riming * r,
        rates.rain_riming_number * rn,
        rates.rime_density_new,
        rates.shedding * w,
        rates.shedding_number * w,
        rates.refreezing * w,
        rates.nucleation_mass * v,
        rates.nucleation_number * v,
        rates.cloud_freezing_mass * cn,
        rates.cloud_freezing_number * cn,
        rates.rain_freezing_mass * r,
        rates.rain_freezing_number * rn,
        rates.splintering_mass * φ.splintering,
        rates.splintering_number * φ.splintering,
        rates.cloud_homogeneous_mass * cn,
        rates.cloud_homogeneous_number * cn,
        rates.rain_homogeneous_mass * r,
        rates.rain_homogeneous_number * rn,
        φ.homogeneous_number_excess,
        rates.cloud_warm_collection * c,
        rates.cloud_warm_collection_number * cn,
        rates.rain_warm_collection * r,
        rates.rain_warm_collection_number * rn,
        rates.wet_growth_cloud * c,
        rates.wet_growth_rain * r,
        rates.wet_growth_shedding * cw,
        rates.wet_growth_shedding_number * cw,
        rates.ccn_activation_mass * activation,
        rates.ccn_activation_number * activation,
        rates.rain_condensation * condensation,
        rates.coating_condensation * v,
        rates.coating_evaporation * w,
        rates.wet_growth_densification_mass,
        rates.wet_growth_densification_volume,
        rates.cloud_number_correction,
        rates.rain_number_correction,
        rates.ice_number_correction,
        rates.prognostic_vapor_excess_adjustment,
        rates.prognostic_vapor_excess_tendency)
end

#####
##### Rime limits
#####
#
# Rime mass and volume are properties of the ice, not separate reservoirs: they lose in
# proportion to the ice that melts or sublimates, at the rime fraction and density of the
# state the rates were evaluated at. The stage-start state can hold less rime than that,
# so their loss is bounded by what the coming stage leaves of each. No mass is exchanged
# with another species by this bound.

struct P3RimeLimits{FT}
    mass :: FT    # tendency added to the rime mass tendency so it removes no more than there is
    volume :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The tendency to add to the process tendency `Gᵖ` so that it removes no more than
`c̃ = c⁰ + Δt Gᵒ`, what the state the coming stage starts from and every other tendency
`Gᵒ` leave. Zero before the first time step, when the stage interval is not known.
"""
@inline function nonnegative_tendency_limit(i, j, k, G, stage, name, Gᵖ)
    Δt = stage.Δt
    c⁰ = AM.stage_start_value(i, j, k, stage, name)
    Gᵒ = AM.accumulated_tendency(i, j, k, G, stage, name)
    c̃ = max(0, c⁰ + Δt * Gᵒ)
    limited = max(Gᵖ, -c̃ / Δt)
    known_interval = isfinite(Δt) & (Δt > 0)
    return ifelse(known_interval, limited - Gᵖ, zero(Gᵖ))
end

@inline p3_rime_limits(i, j, k, G, stage, result) =
    P3RimeLimits(nonnegative_tendency_limit(i, j, k, G.ρqᶠ, stage, Val(:ρqᶠ), result.tendency_ρqᶠ),
                 nonnegative_tendency_limit(i, j, k, G.ρbᶠ, stage, Val(:ρbᶠ), result.tendency_ρbᶠ))

#####
##### Implicit relaxation of the numbers into their size bounds
#####
#
# P3 keeps each number concentration consistent with its mass: the slope of the size
# distribution of cloud, rain and ice is bounded, which bounds the number carried by a given
# mass from below (the largest particles the scheme admits) and from above (the smallest), and
# the ice number density is capped. The gridless rates carry these as the explicit tendencies
# `(nᵇ - n) / τ` toward the bounded number `nᵇ` of the state they are evaluated at, over
# `τ = sink_limiting_timescale`. Those overshoot when a stage is longer than `τ`, are unstable
# when it is longer than about `2.5 τ`, and act on the wrong state when a stage starts from the
# step-start state instead of the state the rates were evaluated at.
#
# On the grid the number is relaxed instead into the bounds of the mass that the coming stage
# leaves. With `c̃` the number density and `q̃` the mass density that the stage start and every
# tendency but this relaxation leave, and bounds proportional to the mass,
# `q̃ n₁ ≤ c ≤ q̃ n₂`, the number relaxes toward the nearest bound at the rate `1 / τ`, by
# backward Euler:
#
#     c⁺ = c̃ + Δt (clamp(c̃, q̃ n₁, q̃ n₂) - c̃) / (τ + Δt),
#
# applied as the tendency `(clamp(c̃, q̃ n₁, q̃ n₂) - c̃) / (τ + Δt)`, so the time stepper is
# unchanged. This tendency
#
#   * is zero wherever `c̃` is within the bounds, and continuous across them, so that it needs
#     no switch: a relaxation that is switched on where the rate state is out of bounds, toward
#     the bounded number of the rate state, changes the number by all that the other tendencies
#     do over the stage when the rate state crosses a bound by one unit of round-off;
#   * is piecewise linear in `c̃` and `q̃`, with slopes no larger than one and no division by
#     the mass, so it is as well conditioned where a species vanishes as anywhere else;
#   * leaves `c⁺` between `c̃` and the bound for any `Δt`, and brings a negative `c̃` toward the
#     lower bound, which is not negative.
#
# The bounds per unit mass, `n₁` and `n₂`, are those of the state the rates are evaluated at
# where they depend on it (the table bracket of ice, the shape parameter of cloud droplets).
#
# The number is slaved to the mass by these bounds everywhere, as it is in P3 and in the
# two-moment schemes of Morrison and of Seifert and Beheng. Where the stage leaves no mass the
# bounds close on zero, and a number without mass decays to zero at the rate `1 / τ`: over one
# stage it goes from `c̃` to `c̃ τ / (τ + Δt)`, which is not negative for any `Δt`. Nothing
# else bounds a number without mass, and transport can pile it up: number that advection or an
# open boundary carries into air without the species would stay there, and more would arrive.
# (A rain number density of 2 × 10¹⁷ m⁻³ with no rain mass was seen at the corner of a nested
# domain while such number was left to transport; single-precision WENO fluxes overflow there.)
# With a steady source `S` of number into a cell without mass, the stage leaves `S (τ + Δt)`
# before the relaxation and `S τ` after it.
#
# This asks transport to keep the mass that goes with a number. Advection that is not
# sign-preserving leaves cells next to falling rain with a non-positive mass and a positive
# number; that number is drained, the mass carried back into such a cell has only the number of
# the lower bound, the largest particles the scheme admits, and it falls fastest. The P3 numbers
# and masses therefore need bounds-preserving advection, such as `WENO(bounds = (0, Inf))`.

struct P3NumberRelaxations{FT}
    cloud :: FT  # tendency replacing the explicit cloud number relaxation, minus that relaxation
    rain :: FT
    ice :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The tendency that relaxes a number density into the bounds `lower ≤ c ≤ upper` implicitly over
the coming stage, at the rate `1 / τ`, minus the explicit relaxation tendency `explicit` that
the process rates already carry: `(clamp(c̃, lower, upper) - c̃) / (τ + Δt) - explicit`.

`c̃` is the number density that the stage start and every tendency but the relaxation leave,
and the bounds, with `lower ≤ upper`, are those of the mass that they leave. Without mass both
are zero, and the number decays to `c̃ τ / (τ + Δt)` over the stage. Zero (so that the explicit
relaxation stands) before the first time step, when the stage interval is not known.
"""
@inline function bounded_number_relaxation(c̃, lower, upper, explicit, τ, stage)
    implicit = (clamp(c̃, lower, upper) - c̃) / (τ + stage.Δt)
    return ifelse(AM.stage_interval_is_known(stage), implicit - explicit, zero(explicit))
end

# What the stage start and every tendency leave of the field `name`, given the P3 process
# tendency `Gᵖ` of it, which is not in `G` yet.
@inline stage_remainder_with(i, j, k, G, stage, name, Gᵖ) =
    AM.stage_remainder(i, j, k, G, stage, name) + stage.Δt * Gᵖ

@inline function p3_number_relaxations(i, j, k, G, stage, p3::P3, ρ, ℳ, properties, rates, result)
    FT = typeof(ρ)
    parameters = p3.process_rates
    τ = parameters.sink_limiting_timescale

    # Rain: the bounds on the slope of the exponential distribution, `λ₁ ≤ λʳ ≤ λ₂`, bound the
    # number by `q̃ λ³ / π ρʷ`.
    rain_explicit = ρ * rates.rain_number_correction
    ρq̃ʳ = max(0, stage_remainder_with(i, j, k, G.ρqʳ, stage, Val(:ρqʳ), result.tendency_ρqʳ))
    ρñʳ = stage_remainder_with(i, j, k, G.ρnʳ, stage, Val(:ρnʳ), result.tendency_ρnʳ - rain_explicit)
    rain = bounded_number_relaxation(ρñʳ,
                                     rain_number_from_slope(ρq̃ʳ, parameters.minimum_rain_slope, parameters),
                                     rain_number_from_slope(ρq̃ʳ, parameters.maximum_rain_slope, parameters),
                                     rain_explicit, τ, stage)

    # Ice: the λ limiter bounds the number per unit of total ice mass (with the liquid coating
    # where it is tracked), and the number density is capped.
    ice_explicit = ρ * (rates.ice_number_correction - rates.ni_limit)
    ρñⁱ = stage_remainder_with(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ), result.tendency_ρnⁱ - ice_explicit)
    if p3 isa WarmOnlyP3
        ice_lower = ice_upper = zero(ρ)
    else
        ρq̃ⁱ = max(0, stage_remainder_with(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ), result.tendency_ρqⁱ))
        ρq̃ʷⁱ = max(0, stage_remainder_with(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ), result.tendency_ρqʷⁱ))
        ρq̃ⁱ = ρq̃ⁱ + ifelse(liquid_fraction_routing_active(parameters), ρq̃ʷⁱ, zero(ρ))
        ice_upper = min(maximum_ice_number(properties.nⁱ_maximum_per_mass, ρq̃ⁱ),
                        FT(parameters.maximum_ice_number_density))
        ice_lower = min(properties.nⁱ_minimum_per_mass * ρq̃ⁱ, ice_upper)
    end
    ice = bounded_number_relaxation(ρñⁱ, ice_lower, ice_upper, ice_explicit, τ, stage)

    cloud = p3_cloud_number_relaxation(i, j, k, G, stage, p3, p3.aerosol, ρ, ℳ, properties, rates, result, τ)

    return P3NumberRelaxations(cloud, rain, ice)
end

# The most ice particles that the mass density `ρqⁱ` can be carried by. Without the tables
# there is no size bound (`nⁱ_maximum_per_mass` is infinite), and only the cap applies.
@inline maximum_ice_number(nⁱ_maximum_per_mass, ρqⁱ) =
    ifelse(isfinite(nⁱ_maximum_per_mass), nⁱ_maximum_per_mass * ρqⁱ, oftype(ρqⁱ, Inf))

# The prescribed-Nᶜˡ path has no cloud number prognostic.
@inline p3_cloud_number_relaxation(i, j, k, G, stage, p3, ::Nothing, ρ, ℳ, properties, rates, result, τ) = zero(ρ)

# Cloud droplets: the bounds on the mean droplet diameter bound the number by
# `6 q̃ λ³ / π ρʷ (μ + 1)(μ + 2)(μ + 3)` at the bounds of the slope `λ`, with the shape
# parameter `μ` of the state the rates are evaluated at.
@inline function p3_cloud_number_relaxation(i, j, k, G, stage, p3, ::AerosolActivation, ρ, ℳ,
                                            properties, rates, result, τ)
    FT = typeof(ρ)
    parameters = p3.process_rates
    explicit = ρ * rates.cloud_number_correction
    ρq̃ᶜˡ = max(0, stage_remainder_with(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ), result.tendency_ρqᶜˡ))
    ρñᶜˡ = stage_remainder_with(i, j, k, G.ρnᶜˡ, stage, Val(:ρnᶜˡ), result.tendency_ρnᶜˡ - explicit)
    μᶜˡ = liu_daum_shape_parameter(max(ℳ.nᶜˡ, FT(p3.minimum_number_mixing_ratio)) * ρ, p3.cloud.shape)
    minimum_slope, maximum_slope = cloud_slope_bounds(μᶜˡ, parameters)
    lower = cloud_number_from_slope(ρq̃ᶜˡ, minimum_slope, μᶜˡ, parameters.liquid_water_density)
    upper = cloud_number_from_slope(ρq̃ᶜˡ, maximum_slope, μᶜˡ, parameters.liquid_water_density)
    return bounded_number_relaxation(ρñᶜˡ, lower, upper, explicit, τ, stage)
end

#####
##### Fused tendency override (fast path for AtmosphereModel)
#####
#
# P3 evaluates its process rates from the current state with the adiabatic-only
# diffusional-growth driver described above, and adds them to `Gⁿ` in the same kernel.
# P3 sedimentation is assembled separately by the scalar transport operators using the
# fall speeds `update_microphysical_auxiliaries!` established during `update_state!`.
# The state-based `microphysical_tendency` methods above remain the gridless fallback
# used by ParcelModels.

# Just the `Gⁿ` slots P3 writes, not the model's whole tendency tuple. Dispatch is on a
# *type*, so the reduced tuple is a compile-time constant.
@inline p3_tendency_fields(G, p3::P3) =
    merge((; G.ρqᵛ, G.ρqᶜˡ, G.ρqʳ, G.ρnʳ, G.ρqⁱ, G.ρnⁱ, G.ρqᶠ, G.ρbᶠ, G.ρqʷⁱ),
          p3_aerosol_tendency_fields(G, p3.aerosol),
          p3_vapor_excess_tendency_fields(G, p3.process_rates))

@inline p3_aerosol_tendency_fields(G, ::Nothing) = (;)
@inline p3_aerosol_tendency_fields(G, ::AerosolActivation{<:Any, false}) = (; G.ρnᶜˡ)
@inline p3_aerosol_tendency_fields(G, ::AerosolActivation{<:Any, true}) = (; G.ρnᶜˡ, G.ρnᵃ)

@inline p3_vapor_excess_tendency_fields(G, ::ProcessRate{FT, DiagnosticVaporExcess}) where FT = (;)
@inline p3_vapor_excess_tendency_fields(G, ::ProcessRate{FT, PrognosticVaporExcess}) where FT = (; G.ρδqᵛ⁺ˡ)

# Strip scalar Table-1/Table-2 data pointers when the contiguous packed slab is present,
# preserving axis ranges and spacings for `ice.packed` tuple views.
function p3_kernel_microphysics(p3::P3)
    ice = p3.ice
    isnothing(ice.packed_slab) && return p3
    slim_ice = IceParticles(
        ice.minimum_rime_density,
        ice.maximum_rime_density,
        ice.maximum_shape_parameter,
        ice.reference_air_density,
        ice.maximum_mean_diameter,
        ice.minimum_mean_diameter,
        strip_table_pack_data(ice.table_1),
        strip_table_pack_data(ice.table_2),
        ice.packed_slab)
    return PredictedParticlePropertiesMicrophysics(
        p3.minimum_mass_mixing_ratio, p3.minimum_number_mixing_ratio,
        slim_ice, p3.rain, p3.cloud, p3.process_rates,
        p3.precipitation_boundary_condition, p3.negative_moisture_correction,
        p3.aerosol, p3.warm_rain_scheme, p3.condensation)
end

@inline function p3_warm_tendency_fields(G, p3::P3)
    return merge((; G.ρqᵛ, G.ρqᶜˡ, G.ρqʳ, G.ρnʳ, G.ρqⁱ, G.ρnⁱ, G.ρqʷⁱ),
                 p3_aerosol_tendency_fields(G, p3.aerosol))
end

@inline function p3_warm_microphysical_fields(p3::P3, μ)
    return merge((; μ.ρqᶜˡ, μ.ρqʳ, μ.ρnʳ, μ.ρqⁱ, μ.ρnⁱ, μ.ρqʷⁱ, μ.qᵛ),
                 p3_aerosol_tendency_fields(μ, p3.aerosol))
end

@inline function warm_only_p3(p3::P3)
    return PredictedParticlePropertiesMicrophysics(
        p3.minimum_mass_mixing_ratio, p3.minimum_number_mixing_ratio, nothing, p3.rain, p3.cloud,
        p3.process_rates, p3.precipitation_boundary_condition, p3.negative_moisture_correction,
        p3.aerosol, p3.warm_rain_scheme, p3.condensation)
end

const PIN_P3_L2 = Ref(false)
const P3_FLOOR_FLUSH = Ref(false)
const SPARSE_WARP_SEDIMENTATION = Ref(false)
const P3_ICE_DISPATCH_MODE = Ref{Symbol}(:compacted)
const P3_CLC_WORKSTEAL = Ref(false)

pin_p3_l2() = PIN_P3_L2[]
pin_p3_l2!(enabled::Bool) = (PIN_P3_L2[] = enabled)

p3_floor_flush() = P3_FLOOR_FLUSH[]
p3_floor_flush!(enabled::Bool) = (P3_FLOOR_FLUSH[] = enabled)

sparse_warp_sedimentation() = SPARSE_WARP_SEDIMENTATION[]
sparse_warp_sedimentation!(enabled::Bool) = (SPARSE_WARP_SEDIMENTATION[] = enabled)

p3_ice_dispatch_mode() = P3_ICE_DISPATCH_MODE[]

function p3_ice_dispatch_mode!(mode::Symbol)
    mode in (:compacted, :sparse_warp, :dense) ||
        throw(ArgumentError("`BREEZE_P3_ICE_DISPATCH` must be :compacted, :sparse_warp, or :dense, got $(repr(mode))"))
    P3_ICE_DISPATCH_MODE[] = mode
    return mode
end

p3_clc_worksteal() = P3_CLC_WORKSTEAL[]
p3_clc_worksteal!(enabled::Bool) = (P3_CLC_WORKSTEAL[] = enabled)

@inline function with_p3_l2_persistence(f::F, arch, kernel_p3) where F
    if pin_p3_l2()
        return with_l2_persistence(f, arch, p3_ice_table_arrays(kernel_p3.ice))
    else
        return f()
    end
end

function launch_compacted_p3_ice!(arch, ice_dev, threads_per_block, block_count, ice_args, ice_active_count)
    if p3_clc_worksteal() && isdefined(Utils, :launch_clc_worksteal!)
        getfield(Utils, :launch_clc_worksteal!)(arch, ice_dev, _p3_ice_tendencies_compacted_kernel!,
                                                StaticSize((threads_per_block,)),
                                                StaticSize((block_count * threads_per_block,)),
                                                ice_args...)
    else
        ice_loop! = _p3_ice_tendencies_compacted_kernel!(ice_dev, StaticSize((threads_per_block,)),
                                                         StaticSize((block_count * threads_per_block,)))
        # In a recorded step only as many workgroups start as the list needs then. Its entries are warps
        launch_for_entries(() -> ice_loop!(ice_args...), arch, ice_active_count => P3_WARP_SIZE, threads_per_block)
    end
    return nothing
end

function AM.compute_microphysical_tendencies!(p3::P3, model)
    grid = model.grid
    arch = grid.architecture
    μ = model.microphysical_fields
    ρ_field = AM.total_density(model.dynamics)
    temperature_field = model.temperature
    condensation_fields = subgrid_supersaturation_fields(p3.condensation, model)

    compute_p3_surface_temperature!(μ.surface_temperature, temperature_field, grid)

    tendency_fields = p3_tendency_fields(model.timestepper.Gⁿ, p3)
    stage = AM.StageStart(model, fields -> p3_tendency_fields(fields, p3))
    microphysical_fields = p3_process_rate_fields(p3, μ)
    vertical_velocity = (; w = model.velocities.w)

    kernel_p3 = p3_kernel_microphysics(p3)

    if !(child_architecture(arch) isa ReactantState) && p3.process_rates isa ProcessRate{<:Any, DiagnosticVaporExcess}
        warm_tendencies = p3_warm_tendency_fields(model.timestepper.Gⁿ, p3)
        warm_stage = AM.StageStart(model, fields -> p3_warm_tendency_fields(fields, p3))
        warm_fields = p3_warm_microphysical_fields(p3, μ)
        mode = p3_ice_dispatch_mode()

        if mode === :compacted && haskey(μ, :ice_active_warps)
            fill!(μ.ice_active_count, Int32(0))
            warm_dev = Utils.kernel_backend(arch, grid, _p3_warm_tendencies_compact_kernel!)
            at_once = asks_at_once(p3, warm_stage)
            # The compiler gives a kernel fewer registers by itself only where that spills hardly anything. This one gets 72 then, and
            # 28 warps in place of 32, for the sake of values that few warps ever need
            at_once && (warm_dev = Utils.with_kernel_hints(warm_dev; maxregs = 64))
            padded_x_size = P3_WARP_SIZE * cld(grid.Nx, P3_WARP_SIZE)
            rows = min(4, grid.Ny)
            warm_loop! = _p3_warm_tendencies_compact_kernel!(warm_dev, StaticSize((P3_WARP_SIZE, rows)),
                                                             StaticSize((padded_x_size, grid.Ny, grid.Nz)))
            warm_loop!(convert_to_device(arch, (μ.ice_active_warps, μ.ice_active_count,
                                                Val(rows), Val(!switched_off("F77")), Val(at_once),
                                                at_once ? lines_with_water(p3, model) : nothing,
                                                warm_tendencies, warm_stage, warm_fields,
                                                model.formulation, model.dynamics, grid,
                                                model.thermodynamic_constants, warm_only_p3(p3), ρ_field,
                                                temperature_field, vertical_velocity, condensation_fields))...)

            ice_dev = Utils.kernel_backend(arch, grid, _p3_ice_tendencies_compacted_kernel!)
            maximum_warps = length(μ.ice_active_warps)
            threads_per_block = list_workgroup_size(ice_dev)
            block_count = cld(P3_WARP_SIZE * maximum_warps, threads_per_block)
            ice_args = convert_to_device(arch, (μ.ice_active_warps, μ.ice_active_count,
                                                tendency_fields, stage, microphysical_fields,
                                                model.formulation, model.dynamics, grid,
                                                model.thermodynamic_constants, kernel_p3, ρ_field,
                                                temperature_field, vertical_velocity, condensation_fields,
                                                Val(switched_on("F135"))))
            with_p3_l2_persistence(arch, kernel_p3) do
                launch_compacted_p3_ice!(arch, ice_dev, threads_per_block, block_count, ice_args, μ.ice_active_count)
            end
        elseif mode === :sparse_warp && haskey(μ, :ice_warp_mask)
            AM.reset_warp_mask!(μ.ice_warp_mask)
            launch!(arch, grid, :xyz, _p3_warm_tendencies_sparse_warp_kernel!,
                    μ.ice_warp_mask, warm_tendencies, warm_stage, warm_fields,
                    model.formulation, model.dynamics, grid, model.thermodynamic_constants,
                    warm_only_p3(p3), ρ_field, temperature_field, vertical_velocity,
                    condensation_fields; workgroup = Val((P3_WARP_SIZE, 4)))

            with_p3_l2_persistence(arch, kernel_p3) do
                launch!(arch, grid, :xyz, _p3_ice_tendencies_sparse_warp_kernel!,
                        μ.ice_warp_mask, tendency_fields, stage, microphysical_fields,
                        model.formulation, model.dynamics, grid, model.thermodynamic_constants,
                        kernel_p3, ρ_field, temperature_field, vertical_velocity,
                        condensation_fields; workgroup = Val((P3_WARP_SIZE, 4)))
            end
        else
            launch!(arch, grid, :xyz, _p3_warm_tendencies_kernel!,
                    warm_tendencies, warm_stage, warm_fields, model.formulation, model.dynamics, grid,
                    model.thermodynamic_constants, warm_only_p3(p3), ρ_field,
                    temperature_field, vertical_velocity, condensation_fields)

            with_p3_l2_persistence(arch, kernel_p3) do
                launch!(arch, grid, :xyz, _p3_ice_tendencies_kernel!,
                        tendency_fields, stage, microphysical_fields, model.formulation, model.dynamics, grid,
                        model.thermodynamic_constants, kernel_p3, ρ_field,
                        temperature_field, vertical_velocity, condensation_fields)
            end
        end
    else
        with_p3_l2_persistence(arch, kernel_p3) do
            launch!(arch, grid, :xyz, _p3_add_tendencies_kernel!,
                    tendency_fields, stage, microphysical_fields, model.formulation, model.dynamics, grid,
                    model.thermodynamic_constants, kernel_p3, ρ_field,
                    temperature_field, vertical_velocity, condensation_fields)
        end
    end

    return nothing
end

#####
##### Phase relaxation rate (see `AtmosphereModels.phase_relaxation_rate`)
#####

@inline function AM.phase_relaxation_rate(i, j, k, grid, p3::P3, μ, 𝒰, constants)
    ρ = density(𝒰, constants)
    ℳ = p3_relaxation_microphysical_state(i, j, k, p3, μ, ρ)
    return p3_phase_relaxation_rates(p3, ρ, ℳ, 𝒰, constants).ωᶜ
end

# The microphysical state that the phase relaxation rate reads, at density ρ (no velocities).
@inline function p3_relaxation_microphysical_state(i, j, k, p3, μ, ρ)
    FT = typeof(ρ)
    nᶜˡ = grid_cloud_droplet_number(p3, p3.aerosol, μ, i, j, k, ρ)
    @inbounds begin
        qᶜˡ = μ.ρqᶜˡ[i, j, k] / ρ
        qʳ  = μ.ρqʳ[i, j, k] / ρ
        nʳ  = μ.ρnʳ[i, j, k] / ρ
        qⁱ  = μ.ρqⁱ[i, j, k] / ρ
        nⁱ  = μ.ρnⁱ[i, j, k] / ρ
        qᶠ  = μ.ρqᶠ[i, j, k] / ρ
        bᶠ  = μ.ρbᶠ[i, j, k] / ρ
        qʷⁱ = μ.ρqʷⁱ[i, j, k] / ρ
    end
    return P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, zero(FT), zero(FT), zero(FT))
end

#####
##### Number concentration diagnostic
#####
#
# P3 carries prognostic number-density fields for rain and ice, and for cloud liquid when
# aerosol activation is enabled. The default prescribed-Nᶜˡ path has no `ρnᶜˡ` prognostic,
# but cloud droplets are still part of the model: their total number concentration is the
# constant `p3.cloud.number_concentration`. Represent that constant as a lazy operation so
# `number_concentration_field` works uniformly.

struct PrescribedCloudNumberKernelFunction{FT}
    number_concentration :: FT
end

Utils.prettysummary(::PrescribedCloudNumberKernelFunction) =
    "PrescribedCloudNumberKernelFunction"

@inline (kernel::PrescribedCloudNumberKernelFunction)(i, j, k, grid) =
    kernel.number_concentration

Microphysics.number_concentration(model, ::P3, ::Val{:rain}) =
    get(model.microphysical_fields, :ρnʳ, nothing)

Microphysics.number_concentration(model, p3::P3, ::Val{:cloud_liquid}) =
    cloud_number_concentration(model, p3, p3.aerosol)

function cloud_number_concentration(model, p3, ::Nothing)
    kernel = PrescribedCloudNumberKernelFunction(p3.cloud.number_concentration)
    return KernelFunctionOperation{Center, Center, Center}(kernel, model.grid)
end

cloud_number_concentration(model, p3, aerosol) =
    get(model.microphysical_fields, :ρnᶜˡ, nothing)

Microphysics.number_concentration(model, ::P3, ::Val{:ice}) =
    get(model.microphysical_fields, :ρnⁱ, nothing)

Microphysics.number_concentration(model, ::P3, ::Val) = nothing
