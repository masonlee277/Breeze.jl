#####
##### P3 lookup table reader
#####
##### Reads the ASCII tables laid out in `lookup_table_format.jl` and builds the
##### `IceParticles` container the scheme evaluates. The
##### rain 1D integrals are absent from those files and are generated here with
##### Julia quadrature instead.
#####

export read_lookup_tables

using Oceananigans.Architectures: CPU
using Oceananigans.Utils: TabulatedFunction

#####
##### Main entry point
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Read the P3 lookup tables from their ASCII files and construct a complete
`PredictedParticlePropertiesMicrophysics` with tabulated ice integrals.

Nothing is fetched here: `directory` must already hold the table file, and it is an error
if it does not. The tables themselves are not part of the source tree — they are a lazy
`Pkg` artifact (`P3_lookup_tables` in Breeze's `Artifacts.toml`, a tarball pinned by
SHA-256), which `PredictedParticlePropertiesMicrophysics` resolves to a path with
`artifact"P3_lookup_tables"` and passes here. `Pkg` downloads and caches it on first use.

Rain 1D tables (velocity, evaporation) are generated from Julia quadrature
since they are not included in the ASCII table files.

# Arguments

- `directory`: Path to directory containing the ASCII table file
  (`p3_lookupTable_1.dat-v6.9-2momI`).

# Keyword Arguments

- `FT`: Float type (default `Float64`)
- `arch`: Architecture for GPU transfer (default `CPU()`)
- `thermodynamic_constants`: Source of shared phase and dry-air properties.
- `cloud`: [`CloudDroplets`](@ref), or `nothing` for the default.
- `rain`: [`RainDrops`](@ref) skeleton supplying the fall-speed and ventilation
  parameters, or `nothing` for the default. Its parameter containers are preserved
  through the startup quadrature: the fall-speed law is what the three rain tables are
  built from, and the ventilation coefficients survive into the materialized
  `RainDrops` for the runtime rates that assemble them.
"""
function read_lookup_tables(directory::AbstractString;
                            FT::DataType = Oceananigans.defaults.FloatType,
                            arch = CPU(),
                            thermodynamic_constants = ThermodynamicConstants(FT),
                            minimum_mass_mixing_ratio = 1e-14,
                            minimum_number_mixing_ratio = 1e-16,
                            precipitation_boundary_condition = nothing,
                            negative_moisture_correction = nothing,
                            aerosol = nothing,
                            cloud = nothing,
                            rain = nothing,
                            process_rates = nothing,
                            warm_rain_scheme = KhairoutdinovKogan2000(),
                            condensation = GridMeanCondensation())

    table1_file = joinpath(directory, "p3_lookupTable_1.dat-v6.9-2momI")
    isfile(table1_file) || error("2momI table not found: $table1_file")

    # Parse Table 1 (ice integrals) and Table 2 (embedded rain-ice collection) into packed arrays
    table1_data, table2_data = parse_lookup_table_file(table1_file, FT)
    table_1 = make_table_pack(table1_data, ice_integrals_axes(FT), arch)
    table_2 = make_table_pack(table2_data, rain_ice_collection_axes(FT), arch)
    packed_slab = on_architecture(arch, build_packed_ice_slab(table1_data, table2_data))

    ice_base = IceParticles(FT; thermodynamic_constants)
    ice = IceParticles(ice_base.minimum_rime_density,
                       ice_base.maximum_rime_density,
                       ice_base.maximum_shape_parameter,
                       ice_base.reference_air_density,
                       ice_base.maximum_mean_diameter,
                       ice_base.minimum_mean_diameter,
                       table_1,
                       table_2,
                       packed_slab)

    # Resolved before the rain tabulation below, which needs its floors.
    cloud = isnothing(cloud) ? CloudDroplets(FT) : cloud
    input_process_rates = if isnothing(process_rates)
        ProcessRate(FT; thermodynamic_constants)
    else
        process_rates
    end

    # Generate rain 1D tables from Julia quadrature. The supplied skeleton (or the
    # default) carries the empirical fall-speed and ventilation parameters that the
    # tabulation integrates and that the materialized container must keep.
    rain_base = isnothing(rain) ? RainDrops(FT) : rain
    materialized_rain = tabulate_rain_from_quadrature(rain_base, arch, FT;
                                                      floors = input_process_rates.floors)

    return PredictedParticlePropertiesMicrophysics(
        FT(minimum_mass_mixing_ratio),
        FT(minimum_number_mixing_ratio),
        ice,
        materialized_rain,
        cloud,
        input_process_rates,
        precipitation_boundary_condition,
        negative_moisture_correction,
        aerosol,
        warm_rain_scheme,
        condensation
    )
end

#####
##### Packed co-indexed ice lookup slab
#####

function build_packed_ice_slab(table1_data::Array{FT, 5}, table2_data::Array{FT, 6}) where FT
    t1 = reshape(table1_data, size(table1_data, 1), :)
    t2 = reshape(table2_data, size(table2_data, 1), :)
    n4 = size(t1, 2)
    n5 = size(t2, 2)
    slab = Vector{FT}(undef, PACKED_SLAB_LENGTH)

    c = TABLE_1_COLUMN
    c2 = TABLE_2_COLUMN
    for p in 1:n4
        k = p - 1

        # diagnostic: (small_q, large_q, mean_density, 0)
        b = PACKED_OFFSET_DIAGNOSTIC + 4 * k
        @inbounds slab[b + 1] = t1[c.small_q, p]
        @inbounds slab[b + 2] = t1[c.large_q, p]
        @inbounds slab[b + 3] = t1[c.mean_density, p]
        @inbounds slab[b + 4] = zero(FT)

        # melting: (small_c, small_re, large_c, large_re)
        b = PACKED_OFFSET_MELTING + 4 * k
        @inbounds slab[b + 1] = t1[c.small_ice_ventilation_constant, p]
        @inbounds slab[b + 2] = t1[c.small_ice_ventilation_reynolds, p]
        @inbounds slab[b + 3] = t1[c.large_ice_ventilation_constant, p]
        @inbounds slab[b + 4] = t1[c.large_ice_ventilation_reynolds, p]

        # process: (aggregation, cloud_collection, mass_weighted, shedding)
        b = PACKED_OFFSET_PROCESS + 4 * k
        @inbounds slab[b + 1] = t1[c.aggregation, p]
        @inbounds slab[b + 2] = t1[c.cloud_collection, p]
        @inbounds slab[b + 3] = t1[c.mass_weighted, p]
        @inbounds slab[b + 4] = t1[c.shedding, p]

        # ventilation: (ventilation, enhanced_ventilation)
        b = PACKED_OFFSET_VENTILATION + 2 * k
        @inbounds slab[b + 1] = t1[c.ventilation, p]
        @inbounds slab[b + 2] = t1[c.enhanced_ventilation, p]

        # fall_speed: (mass_weighted, number_weighted)
        b = PACKED_OFFSET_FALL_SPEED + 2 * k
        @inbounds slab[b + 1] = t1[c.mass_weighted, p]
        @inbounds slab[b + 2] = t1[c.number_weighted, p]
    end

    for p in 1:n5
        # rain_ice: (rain_mass, rain_number)
        b = PACKED_OFFSET_RAIN_ICE + 2 * (p - 1)
        @inbounds slab[b + 1] = t2[c2.rain_mass, p]
        @inbounds slab[b + 2] = t2[c2.rain_number, p]
    end

    return slab
end

#####
##### Rain tabulation from Julia quadrature
#####
##### Rain 1D tables are NOT in the ASCII files. We generate them at startup
##### from Julia quadrature; see `rain_quadrature.jl` for the three evaluators.
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Materialize the three rain lookup tables of a [`RainDrops`](@ref) skeleton by integrating its
[`RainFallSpeed`](@ref) law with Chebyshev-Gauss quadrature.

Rain 1D tables are not present in the published P3 ASCII files, so they are generated here
at startup: the mass- and number-weighted terminal velocities and the velocity-diameter
integral used by evaporation, each tabulated against `log10(λʳ)` over `log_lambda_range`.

All three evaluators receive the same `rain.fall_speed`, so a configured fall-speed law
reaches every table. Only the three lookup placeholders are replaced; `fall_speed` and
`ventilation` are carried through unchanged, keeping custom values alive from the
constructor into the runtime rates.

# Arguments

- `rain`: the [`RainDrops`](@ref) skeleton whose lookup fields are still `nothing`
- `arch`: architecture the tabulated arrays are placed on (default `CPU()`)
- `FT`: float type of the tables

# Keyword Arguments

- `lambda_points`: number of tabulated `log10(λʳ)` nodes (default 200)
- `log_lambda_range`: tabulated `log10(λʳ)` range (default `(2.5, 5.5)`)
- `quadrature_points`: Chebyshev-Gauss points per integral (default 128)
- `floors`: [`NumericalFloors`](@ref), carried because tabulation runs before a scheme exists
"""
function tabulate_rain_from_quadrature(rain::RainDrops, arch=CPU(),
                                       FT::DataType = Oceananigans.defaults.FloatType;
                                       lambda_points::Int = 200,
                                       log_lambda_range = (FT(2.5), FT(5.5)),
                                       quadrature_points::Int = 128,
                                       floors = NumericalFloors(FT))

    # All three evaluators integrate the *same* configured 𝕎(D), so a custom fall-speed
    # law reaches the mass-weighted velocity, the number-weighted velocity, and the
    # evaporation velocity-diameter table alike.
    fall_speed = convert(RainFallSpeed{FT}, rain.fall_speed)

    mass_weighted_velocity = on_architecture(arch, RainMassWeightedVelocity(FT; points=quadrature_points, floors, fall_speed))
    number_weighted_velocity = on_architecture(arch, RainNumberWeightedVelocity(FT; points=quadrature_points, floors, fall_speed))
    velocity_diameter_integral = on_architecture(arch, RainVelocityDiameterIntegral(FT; points=quadrature_points, fall_speed))

    tab_vel_mass = TabulatedFunction(mass_weighted_velocity, arch, FT;
                                     range=log_lambda_range, points=lambda_points)
    tab_vel_num = TabulatedFunction(number_weighted_velocity, arch, FT;
                                    range=log_lambda_range, points=lambda_points)
    tab_evap = TabulatedFunction(velocity_diameter_integral, arch, FT;
                                 range=log_lambda_range, points=lambda_points)

    # Only the three lookup placeholders are replaced; every supplied physics parameter
    # is carried through unchanged.
    return RainDrops(fall_speed, convert(RainVentilation{FT}, rain.ventilation),
                     tab_vel_num, tab_vel_mass, tab_evap)
end

#####
##### Contiguous GPU backing slab for P3 ice lookup tables (L2 persistence)
#####

@inline function p3_ice_table_arrays(ice::IceParticles)
    slab = getfield(ice, :packed_slab)
    !isnothing(slab) && return (slab,)
    t1 = getfield(ice, :table_1)
    t2 = getfield(ice, :table_2)
    if !isnothing(t1) && !isnothing(t2) && !isnothing(t1.data) && !isnothing(t2.data)
        return (t1.data, t2.data)
    end
    return ()
end
