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

    # Parse Table 1 (ice integrals + embedded rain-ice collection)
    table1_fields, table2_fields = parse_lookup_table_file(table1_file, FT)

    # Build TabulatedFunction objects
    ice_tables_4d = build_table_1_functions(table1_fields, FT, arch)
    rain_ice_tables = build_table_2_functions(table2_fields, FT, arch)
    packed_tables = on_architecture(arch, build_packed_ice_tables(table1_fields, table2_fields, FT))

    # Build Ice with tabulated fields
    ice = build_ice_properties_from_tables(ice_tables_4d, rain_ice_tables, FT;
                                           thermodynamic_constants,
                                           packed = packed_tables)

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
##### Build Table 1 (4D) TabulatedFunction objects
#####

function build_table_1_functions(table1_fields::Dict, FT::Type, arch)
    ranges = ice_integrals_axes(FT)

    result = Dict{Symbol, RimeDensityIndexedTable4D}()
    for (name, data) in table1_fields
        table = make_lookup_table(data, ranges, arch)
        result[name] = RimeDensityIndexedTable4D(table)
    end
    return result
end

#####
##### Build Table 2 (5D) TabulatedFunction objects
#####

function build_table_2_functions(table2_fields::Dict, FT::Type, arch)
    ranges = rain_ice_collection_axes(FT)

    result = Dict{Symbol, RimeDensityIndexedTable5D}()
    for (name, data) in table2_fields
        table = make_lookup_table(data, ranges, arch)
        result[name] = RimeDensityIndexedTable5D(table)
    end
    return result
end

function pack_table_arrays(arrays::Tuple, ranges, arch, wrap)
    M = length(arrays)
    first_array = first(arrays)
    FT = eltype(first_array)
    N = ndims(first_array)
    dims = size(first_array)
    packed = Array{NTuple{M, FT}, N}(undef, dims)
    for I in CartesianIndices(dims)
        @inbounds packed[I] = ntuple(m -> arrays[m][I], Val(M))
    end
    return wrap(make_lookup_table(packed, ranges, arch))
end

function build_packed_ice_tables(table1_fields::Dict, table2_fields::Dict, FT::Type)
    ranges4 = ice_integrals_axes(FT)
    ranges5 = rain_ice_collection_axes(FT)
    pad = zeros(FT, size(table1_fields[:small_q]))

    diagnostic = pack_table_arrays(
        (table1_fields[:small_q], table1_fields[:large_q], table1_fields[:mean_density], pad),
        ranges4, CPU(), RimeDensityIndexedTable4D)
    ventilation = pack_table_arrays(
        (table1_fields[:ventilation], table1_fields[:enhanced_ventilation]),
        ranges4, CPU(), RimeDensityIndexedTable4D)
    melting = pack_table_arrays(
        (table1_fields[:small_ice_ventilation_constant],
         table1_fields[:small_ice_ventilation_reynolds],
         table1_fields[:large_ice_ventilation_constant],
         table1_fields[:large_ice_ventilation_reynolds]),
        ranges4, CPU(), RimeDensityIndexedTable4D)
    process = pack_table_arrays(
        (table1_fields[:aggregation],
         table1_fields[:cloud_collection],
         table1_fields[:mass_weighted],
         table1_fields[:shedding]),
        ranges4, CPU(), RimeDensityIndexedTable4D)
    fall_speed = pack_table_arrays(
        (table1_fields[:mass_weighted], table1_fields[:number_weighted]),
        ranges4, CPU(), RimeDensityIndexedTable4D)
    rain_ice = pack_table_arrays(
        (table2_fields[:rain_mass], table2_fields[:rain_number]),
        ranges5, CPU(), RimeDensityIndexedTable5D)

    return P3PackedIceTables(diagnostic, ventilation, melting, process, fall_speed, rain_ice)
end

#####
##### Build Ice from the tabulated ice integrals
#####

function build_ice_properties_from_tables(ice_4d, rain_ice, FT;
                                          thermodynamic_constants = ThermodynamicConstants(FT),
                                          packed = nothing)
    # Start from default Ice for physical constants
    ice_base = IceParticles(FT; thermodynamic_constants)

    # Build sub-structs with tabulated fields replacing integral placeholders
    fall_speed = IceFallSpeed(
        ice_base.fall_speed.reference_air_density,
        ice_4d[:number_weighted],
        ice_4d[:mass_weighted],
    )

    deposition = IceDeposition(
        ice_4d[:ventilation],
        ice_4d[:enhanced_ventilation],
        ice_4d[:small_ice_ventilation_constant],
        ice_4d[:small_ice_ventilation_reynolds],
        ice_4d[:large_ice_ventilation_constant],
        ice_4d[:large_ice_ventilation_reynolds]
    )

    bulk = IceBulk(
        ice_base.bulk.maximum_mean_diameter,
        ice_base.bulk.minimum_mean_diameter,
        ice_4d[:effective_radius],
        ice_4d[:mean_diameter],
        ice_4d[:mean_density],
        ice_4d[:reflectivity],
        ice_4d[:slope_parameter],
        ice_4d[:shape_parameter],
        ice_4d[:shedding]
    )

    collection = IceCollection(
        ice_4d[:aggregation],
        ice_4d[:cloud_collection],
        ice_4d[:cloud_aerosol_collection],
        ice_4d[:ice_aerosol_collection]
    )

    lambda_limiter = IceLambdaLimiter(
        ice_4d[:small_q],
        ice_4d[:large_q]
    )

    ice_rain_coll = IceRainCollection(
        rain_ice[:rain_mass],
        rain_ice[:rain_number],
    )

    return IceParticles(
        ice_base.minimum_rime_density,
        ice_base.maximum_rime_density,
        ice_base.maximum_shape_parameter,
        fall_speed,
        deposition,
        bulk,
        collection,
        lambda_limiter,
        ice_rain_coll,
        packed)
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
##### Contiguous GPU backing slab for P3 ice lookup tables
#####

@inline p3_table_array(table::Union{RimeDensityIndexedTable4D, RimeDensityIndexedTable5D}) = table.table.table
@inline p3_table_array(::Any) = nothing

@inline function p3_scalar_ice_table_arrays(ice::IceParticles)
    fall_speed = ice.fall_speed
    deposition = ice.deposition
    bulk = ice.bulk
    collection = ice.collection
    lambda_limiter = ice.lambda_limiter
    ice_rain = ice.ice_rain
    return (
        p3_table_array(fall_speed.number_weighted),
        p3_table_array(fall_speed.mass_weighted),
        p3_table_array(deposition.ventilation),
        p3_table_array(deposition.enhanced_ventilation),
        p3_table_array(deposition.small_ice_ventilation_constant),
        p3_table_array(deposition.small_ice_ventilation_reynolds),
        p3_table_array(deposition.large_ice_ventilation_constant),
        p3_table_array(deposition.large_ice_ventilation_reynolds),
        p3_table_array(bulk.effective_radius),
        p3_table_array(bulk.mean_diameter),
        p3_table_array(bulk.mean_density),
        p3_table_array(bulk.reflectivity),
        p3_table_array(bulk.slope),
        p3_table_array(bulk.shape),
        p3_table_array(bulk.shedding),
        p3_table_array(collection.aggregation),
        p3_table_array(collection.cloud_collection),
        p3_table_array(collection.cloud_aerosol_collection),
        p3_table_array(collection.ice_aerosol_collection),
        p3_table_array(lambda_limiter.small_q),
        p3_table_array(lambda_limiter.large_q),
        p3_table_array(ice_rain.mass),
        p3_table_array(ice_rain.number),
    )
end

@inline function p3_ice_table_arrays(ice::IceParticles)
    packed = ice.packed
    if !isnothing(packed)
        return (
            p3_table_array(packed.diagnostic),
            p3_table_array(packed.melting),
            p3_table_array(packed.process),
            p3_table_array(packed.ventilation),
            p3_table_array(packed.fall_speed),
            p3_table_array(packed.rain_ice),
        )
    end
    return p3_scalar_ice_table_arrays(ice)
end

function slice_packed_ice_table(device_slab, offset::Int, wrapper::Union{RimeDensityIndexedTable4D, RimeDensityIndexedTable5D})
    tabulated = wrapper.table
    T = eltype(tabulated.table)
    FT = eltype(device_slab)
    stride = div(sizeof(T), sizeof(FT))
    count = length(tabulated.table) * stride
    sliced = reshape(reinterpret(T, view(device_slab, offset + 1 : offset + count)), size(tabulated.table))
    updated = TabulatedFunction{ndims(sliced), typeof(tabulated.func), typeof(sliced), typeof(tabulated.range), typeof(tabulated.inverse_Δ)}(
        tabulated.func, sliced, tabulated.range, tabulated.inverse_Δ)
    rebuilt = wrapper isa RimeDensityIndexedTable4D ? RimeDensityIndexedTable4D(updated) : RimeDensityIndexedTable5D(updated)
    return rebuilt, offset + count
end

function pack_packed_ice_tables_on_architecture(arch, packed::P3PackedIceTables)
    wrappers = (packed.diagnostic, packed.melting, packed.process,
                packed.ventilation, packed.fall_speed, packed.rain_ice)
    arrays = map(p3_table_array, wrappers)
    first_array = first(arrays)
    first_array isa Array || return on_architecture(arch, packed)
    T0 = eltype(first_array)
    T0 <: Tuple || return on_architecture(arch, packed)
    FT = eltype(T0)
    all(a -> a isa Array && eltype(a) <: Tuple && eltype(eltype(a)) === FT, arrays) ||
        return on_architecture(arch, packed)

    total_scalars = sum(a -> length(a) * div(sizeof(eltype(a)), sizeof(FT)), arrays)
    host_slab = Vector{FT}(undef, total_scalars)
    offset = 0
    for array in arrays
        flat = reinterpret(FT, vec(array))
        count = length(flat)
        copyto!(host_slab, offset + 1, flat, 1, count)
        offset += count
    end

    device_slab = on_architecture(arch, host_slab)
    probe_stride = div(sizeof(T0), sizeof(FT))
    probe = reinterpret(T0, view(device_slab, 1:probe_stride))
    probe isa Base.ReinterpretArray && return on_architecture(arch, packed)

    offset = 0
    diagnostic, offset = slice_packed_ice_table(device_slab, offset, packed.diagnostic)
    melting, offset = slice_packed_ice_table(device_slab, offset, packed.melting)
    process, offset = slice_packed_ice_table(device_slab, offset, packed.process)
    ventilation, offset = slice_packed_ice_table(device_slab, offset, packed.ventilation)
    fall_speed, offset = slice_packed_ice_table(device_slab, offset, packed.fall_speed)
    rain_ice, offset = slice_packed_ice_table(device_slab, offset, packed.rain_ice)

    return P3PackedIceTables(diagnostic, ventilation, melting, process, fall_speed, rain_ice)
end

pack_packed_ice_tables_on_architecture(arch, ::Nothing) = nothing

function slice_ice_table(device_slab, offset::Int, wrapper::Union{RimeDensityIndexedTable4D, RimeDensityIndexedTable5D})
    tabulated = wrapper.table
    count = length(tabulated.table)
    sliced = reshape(view(device_slab, offset + 1 : offset + count), size(tabulated.table))
    updated = TabulatedFunction{ndims(sliced), typeof(tabulated.func), typeof(sliced), typeof(tabulated.range), typeof(tabulated.inverse_Δ)}(
        tabulated.func, sliced, tabulated.range, tabulated.inverse_Δ)
    rebuilt = wrapper isa RimeDensityIndexedTable4D ? RimeDensityIndexedTable4D(updated) : RimeDensityIndexedTable5D(updated)
    return rebuilt, offset + count
end

function pack_ice_tables_on_architecture(arch, ice::IceParticles)
    arrays = p3_scalar_ice_table_arrays(ice)
    first_array = first(arrays)
    first_array isa Array || return nothing
    FT = eltype(first_array)
    all(array -> array isa Array{FT}, arrays) || return nothing

    total_length = sum(length, arrays)
    host_slab = Vector{FT}(undef, total_length)
    offset = 0
    for array in arrays
        count = length(array)
        copyto!(host_slab, offset + 1, array, 1, count)
        offset += count
    end

    device_slab = on_architecture(arch, host_slab)
    # Require contiguous slices to stay native device arrays (e.g. CuArray) with zero wrapper overhead.
    view(device_slab, 1:1) isa typeof(device_slab) || return nothing

    offset = 0
    number_weighted, offset = slice_ice_table(device_slab, offset, ice.fall_speed.number_weighted)
    mass_weighted, offset = slice_ice_table(device_slab, offset, ice.fall_speed.mass_weighted)
    fall_speed = IceFallSpeed(ice.fall_speed.reference_air_density, number_weighted, mass_weighted)

    ventilation, offset = slice_ice_table(device_slab, offset, ice.deposition.ventilation)
    enhanced_ventilation, offset = slice_ice_table(device_slab, offset, ice.deposition.enhanced_ventilation)
    small_constant, offset = slice_ice_table(device_slab, offset, ice.deposition.small_ice_ventilation_constant)
    small_reynolds, offset = slice_ice_table(device_slab, offset, ice.deposition.small_ice_ventilation_reynolds)
    large_constant, offset = slice_ice_table(device_slab, offset, ice.deposition.large_ice_ventilation_constant)
    large_reynolds, offset = slice_ice_table(device_slab, offset, ice.deposition.large_ice_ventilation_reynolds)
    deposition = IceDeposition(ventilation, enhanced_ventilation,
                               small_constant, small_reynolds,
                               large_constant, large_reynolds)

    effective_radius, offset = slice_ice_table(device_slab, offset, ice.bulk.effective_radius)
    mean_diameter, offset = slice_ice_table(device_slab, offset, ice.bulk.mean_diameter)
    mean_density, offset = slice_ice_table(device_slab, offset, ice.bulk.mean_density)
    reflectivity, offset = slice_ice_table(device_slab, offset, ice.bulk.reflectivity)
    slope, offset = slice_ice_table(device_slab, offset, ice.bulk.slope)
    shape, offset = slice_ice_table(device_slab, offset, ice.bulk.shape)
    shedding, offset = slice_ice_table(device_slab, offset, ice.bulk.shedding)
    bulk = IceBulk(ice.bulk.maximum_mean_diameter, ice.bulk.minimum_mean_diameter,
                   effective_radius, mean_diameter, mean_density,
                   reflectivity, slope, shape, shedding)

    aggregation, offset = slice_ice_table(device_slab, offset, ice.collection.aggregation)
    cloud_collection, offset = slice_ice_table(device_slab, offset, ice.collection.cloud_collection)
    cloud_aerosol, offset = slice_ice_table(device_slab, offset, ice.collection.cloud_aerosol_collection)
    ice_aerosol, offset = slice_ice_table(device_slab, offset, ice.collection.ice_aerosol_collection)
    collection = IceCollection(aggregation, cloud_collection, cloud_aerosol, ice_aerosol)

    small_q, offset = slice_ice_table(device_slab, offset, ice.lambda_limiter.small_q)
    large_q, offset = slice_ice_table(device_slab, offset, ice.lambda_limiter.large_q)
    lambda_limiter = IceLambdaLimiter(small_q, large_q)

    rain_mass, offset = slice_ice_table(device_slab, offset, ice.ice_rain.mass)
    rain_number, offset = slice_ice_table(device_slab, offset, ice.ice_rain.number)
    ice_rain = IceRainCollection(rain_mass, rain_number)

    packed_tables = pack_packed_ice_tables_on_architecture(arch, ice.packed)

    return IceParticles(
        ice.minimum_rime_density,
        ice.maximum_rime_density,
        ice.maximum_shape_parameter,
        fall_speed,
        deposition,
        bulk,
        collection,
        lambda_limiter,
        ice_rain,
        packed_tables)
end
