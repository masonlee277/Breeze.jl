#####
##### P3 lookup table format
#####
##### Layout of the P3 ice ASCII lookup tables and the parser that reads them.
##### The tables ship with the reference P3 distribution as whitespace-separated
##### text; nothing about the format depends on the language that wrote them.
##### A single file holds two blocks, indexed by the coordinates its rows carry:
#####
#####   Table 1: ice integrals,          axes (Q̄, Fᶠ, Fˡ, ρᶠ index)
#####   Table 2: rain-ice collection,    axes (Q̄, λ_r, Fᶠ, Fˡ, ρᶠ index)
#####
##### The rime-density axis is stored as an index 1..5 over the non-uniform grid
##### {50, 250, 450, 650, 900} kg/m³; `RimeDensityIndexedTable4D`/`5D` apply the
##### coordinate transform on evaluation.
#####

using Oceananigans.Utils: TabulatedFunction

#####
##### Table dimension constants
#####

const N_NORMALIZED_MASS = 50
const N_RIME_FRACTION = 4
const N_LIQUID_FRACTION = 4
const N_RIME_DENSITY = 5
const N_RAIN_SLOPE = 30

#####
##### Axis range constants (matching the reference P3 grid generation)
#####
##### Table 1 mass axis: log_m = (i * 0.1 * log10(800)) - 18  for i = 11..60
##### Table 2 rain axis: log_lambda_r = -log10(1.24^j * 10e-6) for j = 1..30
#####

const LOG_MASS_MIN = 11 * 0.1 * log10(800) - 18
const LOG_MASS_MAX = 60 * 0.1 * log10(800) - 18
const LOG_LAMBDA_R_MIN = -log10(1.24^30 * 10e-6)
const LOG_LAMBDA_R_MAX = -log10(1.24^1 * 10e-6)

# Column order of the 21 ice integrals in Table 1 and the 2 rain-ice integrals in Table 2.
# Column 4 (`cloud_collection`) is the ice-cloud-water sweep-out integral ∫ 𝕎(D) A(D) N'(D) dD;
# ice-rain collection requires `λʳ` and lives in Table 2.
const TABLE_1_COLUMN_NAMES = (
    :number_weighted, :mass_weighted, :aggregation, :cloud_collection,
    :ventilation, :effective_radius, :small_q, :large_q,
    :reflectivity, :enhanced_ventilation, :mean_diameter, :mean_density,
    :slope_parameter, :shape_parameter,
    :small_ice_ventilation_constant, :small_ice_ventilation_reynolds,
    :large_ice_ventilation_constant, :large_ice_ventilation_reynolds,
    :shedding,
    :cloud_aerosol_collection, :ice_aerosol_collection,
)

const TABLE_2_COLUMN_NAMES = (:rain_number, :rain_mass)

const TABLE_1_COLUMN = NamedTuple{TABLE_1_COLUMN_NAMES}(1:length(TABLE_1_COLUMN_NAMES))
const TABLE_2_COLUMN = NamedTuple{TABLE_2_COLUMN_NAMES}(1:length(TABLE_2_COLUMN_NAMES))

const PACKED_TABLE_4D_SIZE      = N_NORMALIZED_MASS * N_RIME_FRACTION * N_LIQUID_FRACTION * N_RIME_DENSITY
const PACKED_TABLE_5D_SIZE      = N_NORMALIZED_MASS * N_RAIN_SLOPE * N_RIME_FRACTION * N_LIQUID_FRACTION * N_RIME_DENSITY
const PACKED_OFFSET_DIAGNOSTIC  = 0
const PACKED_OFFSET_MELTING     = 4 * PACKED_TABLE_4D_SIZE
const PACKED_OFFSET_PROCESS     = 8 * PACKED_TABLE_4D_SIZE
const PACKED_OFFSET_VENTILATION = 12 * PACKED_TABLE_4D_SIZE
const PACKED_OFFSET_FALL_SPEED  = 14 * PACKED_TABLE_4D_SIZE
const PACKED_OFFSET_RAIN_ICE    = 16 * PACKED_TABLE_4D_SIZE
const PACKED_SLAB_LENGTH        = PACKED_OFFSET_RAIN_ICE + 2 * PACKED_TABLE_5D_SIZE

@inline packed_ice_tables(::Nothing, t1, t2) = nothing
@inline packed_ice_tables(slab, ::Nothing, t2) = nothing
@inline packed_ice_tables(slab, t1, ::Nothing) = nothing

@inline function packed_ice_tables(slab, t1::RimeDensityTablePack{4}, t2::RimeDensityTablePack{5})
    return P3PackedIceTables(
        packed_tuple_table(slab, t1, Val(4), Val(PACKED_OFFSET_DIAGNOSTIC)),
        packed_tuple_table(slab, t1, Val(2), Val(PACKED_OFFSET_VENTILATION)),
        packed_tuple_table(slab, t1, Val(4), Val(PACKED_OFFSET_MELTING)),
        packed_tuple_table(slab, t1, Val(4), Val(PACKED_OFFSET_PROCESS)),
        packed_tuple_table(slab, t1, Val(2), Val(PACKED_OFFSET_FALL_SPEED)),
        packed_tuple_table(slab, t2, Val(2), Val(PACKED_OFFSET_RAIN_ICE)))
end

# Virtual concept views over `table_1` and `table_2`: preserve the six-container `p3.ice` API
# with zero runtime allocation while keeping GPU kernel parameter payloads compact (~3.2 KB smaller in Float64).
function Base.propertynames(::IceParticles, private::Bool = false)
    private && return fieldnames(IceParticles)
    return (:minimum_rime_density, :maximum_rime_density, :maximum_shape_parameter,
            :fall_speed, :deposition, :bulk, :collection, :lambda_limiter, :ice_rain)
end

Base.@constprop :aggressive @inline function Base.getproperty(ice::IceParticles, name::Symbol)
    if name === :fall_speed
        t1 = getfield(ice, :table_1)
        return IceFallSpeed(getfield(ice, :reference_air_density),
                            table_entry(t1, TABLE_1_COLUMN.number_weighted),
                            table_entry(t1, TABLE_1_COLUMN.mass_weighted))
    elseif name === :deposition
        t1 = getfield(ice, :table_1)
        return IceDeposition(table_entry(t1, TABLE_1_COLUMN.ventilation),
                             table_entry(t1, TABLE_1_COLUMN.enhanced_ventilation),
                             table_entry(t1, TABLE_1_COLUMN.small_ice_ventilation_constant),
                             table_entry(t1, TABLE_1_COLUMN.small_ice_ventilation_reynolds),
                             table_entry(t1, TABLE_1_COLUMN.large_ice_ventilation_constant),
                             table_entry(t1, TABLE_1_COLUMN.large_ice_ventilation_reynolds))
    elseif name === :bulk
        t1 = getfield(ice, :table_1)
        return IceBulk(getfield(ice, :maximum_mean_diameter),
                       getfield(ice, :minimum_mean_diameter),
                       table_entry(t1, TABLE_1_COLUMN.effective_radius),
                       table_entry(t1, TABLE_1_COLUMN.mean_diameter),
                       table_entry(t1, TABLE_1_COLUMN.mean_density),
                       table_entry(t1, TABLE_1_COLUMN.reflectivity),
                       table_entry(t1, TABLE_1_COLUMN.slope_parameter),
                       table_entry(t1, TABLE_1_COLUMN.shape_parameter),
                       table_entry(t1, TABLE_1_COLUMN.shedding))
    elseif name === :collection
        t1 = getfield(ice, :table_1)
        return IceCollection(table_entry(t1, TABLE_1_COLUMN.aggregation),
                             table_entry(t1, TABLE_1_COLUMN.cloud_collection),
                             table_entry(t1, TABLE_1_COLUMN.cloud_aerosol_collection),
                             table_entry(t1, TABLE_1_COLUMN.ice_aerosol_collection))
    elseif name === :lambda_limiter
        t1 = getfield(ice, :table_1)
        return IceLambdaLimiter(table_entry(t1, TABLE_1_COLUMN.small_q),
                                table_entry(t1, TABLE_1_COLUMN.large_q))
    elseif name === :ice_rain
        t2 = getfield(ice, :table_2)
        return IceRainCollection(table_entry(t2, TABLE_2_COLUMN.rain_mass),
                                 table_entry(t2, TABLE_2_COLUMN.rain_number))
    elseif name === :packed
        return packed_ice_tables(getfield(ice, :packed_slab),
                                 getfield(ice, :table_1),
                                 getfield(ice, :table_2))
    else
        return getfield(ice, name)
    end
end

#####
##### Line parsing
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Parse one whitespace-separated data line of a table file into a vector of
Float64. Handles the `E`-exponent scientific notation the files are written in
(e.g. `0.12345E+06`); integer fields are parsed as Float64 too.
"""
function parse_table_line(line::AbstractString)
    tokens = split(strip(line))
    return [parse(Float64, t) for t in tokens]
end

#####
##### Table file parser
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Parse the P3 ice ASCII table file, which carries both table blocks.

Returns two packed arrays with column index along the leading dimension:
- `table1_data`: `Array{FT, 5}` of size `(21, 50, 4, 4, 5)` for ice integrals, with axes
  `(column, normalized mass, Fᶠ, Fˡ, rime-density index)`
- `table2_data`: `Array{FT, 6}` of size `(2, 50, 30, 4, 4, 5)` for rain-ice collection, with axes
  `(column, normalized mass, λʳ reversed into ascending order, Fᶠ, Fˡ, rime-density index)`
"""
function parse_lookup_table_file(filepath::AbstractString, FT::Type)
    lines = readlines(filepath)

    Nq = N_NORMALIZED_MASS
    NFᶠ = N_RIME_FRACTION
    NFˡ = N_LIQUID_FRACTION
    Nρᶠ = N_RIME_DENSITY
    Nλʳ = N_RAIN_SLOPE

    n_ice_columns = length(TABLE_1_COLUMN_NAMES)
    n_rain_columns = length(TABLE_2_COLUMN_NAMES)

    table1_data = zeros(FT, n_ice_columns, Nq, NFᶠ, NFˡ, Nρᶠ)
    table2_data = zeros(FT, n_rain_columns, Nq, Nλʳ, NFᶠ, NFˡ, Nρᶠ)

    # Parse data lines (skip header line 1 and blank line 2)
    line_idx = 3  # 1-indexed; line 3 is first data line

    # Each row starts with its own coordinate indices, which are re-derived from the loop
    # counters instead of being read back, so they are skipped.
    ice_index_columns = 4
    rain_index_columns = 4

    # The file is one flat sequence of rows, and the loop nest below is not a choice: it
    # has to walk the axes in exactly the order the rows were written, outermost ρᶠ to
    # innermost λʳ, with the 50 ice rows of a (ρᶠ, Fᶠ, Fˡ) triple followed by its 50 × 30
    # rain-ice rows. Reordering any level silently mis-assigns every value.
    #
    #   ρᶠ index (1..5) → Fᶠ (1..4) → Fˡ (1..4) → { 50 ice rows; 50 × 30 rain-ice rows }
    for i_ρᶠ in 1:Nρᶠ
        for i_Fᶠ in 1:NFᶠ
            for i_Fˡ in 1:NFˡ
                for i_q in 1:Nq
                    vals = parse_table_line(lines[line_idx])
                    line_idx += 1
                    for column_index in 1:n_ice_columns
                        table1_data[column_index, i_q, i_Fᶠ, i_Fˡ, i_ρᶠ] = FT(vals[ice_index_columns + column_index])
                    end
                end

                for i_q in 1:Nq
                    for i_λʳ in 1:Nλʳ
                        vals = parse_table_line(lines[line_idx])
                        line_idx += 1
                        # CRITICAL: reverse the λʳ axis. File order runs from largest λʳ
                        # to smallest, so it is reversed into ascending λʳ order here.
                        j_λʳ = Nλʳ - i_λʳ + 1
                        for column_index in 1:n_rain_columns
                            # Rain number and mass are stored as log10 in the file
                            table2_data[column_index, i_q, j_λʳ, i_Fᶠ, i_Fˡ, i_ρᶠ] = FT(vals[rain_index_columns + column_index])
                        end
                    end
                end
            end
        end
    end

    return table1_data, table2_data
end

#####
##### TabulatedFunction construction from raw arrays
#####

function inverse_grid_spacing(ranges, points, FT)
    return map(ranges, points) do (lo, hi), n
        ifelse(n == 1, zero(FT), FT(1) / ((FT(hi) - FT(lo)) / (n - 1)))
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build a one- through five-dimensional `TabulatedFunction` directly from a
pre-computed data array and axis ranges.
"""
make_lookup_table(data::AbstractArray, ranges, arch) = TabulatedFunction(data, arch; range=ranges)

function make_table_pack(data::Array{FT}, ranges::NTuple{N, Tuple{FT, FT}}, arch) where {FT, N}
    N in (4, 5) || throw(ArgumentError("packed ice lookup tables support 4 or 5 dimensions, received $N"))
    ndims(data) == N + 1 || throw(ArgumentError("expected $(N + 1)-dimensional packed array for $N-dimensional ranges, received $(ndims(data))D"))
    n_columns = size(data, 1)
    points = ntuple(d -> size(data, d + 1), Val(N))
    inv_delta = inverse_grid_spacing(ranges, points, FT)
    flat_data = on_architecture(arch, vec(data))
    return RimeDensityTablePack{N, points, n_columns, typeof(flat_data), typeof(ranges), typeof(inv_delta)}(
        flat_data, ranges, inv_delta)
end

function ice_integrals_axes(FT)
    # Axes: (log_mass, Fᶠ, Fˡ, rime-density index). The two mass fractions span
    # [0, 1], and the rime-density index runs 1..5 over the non-uniform ρᶠ grid
    # (the wrapper applies the transform).
    return (
        (FT(LOG_MASS_MIN), FT(LOG_MASS_MAX)),
        (FT(0), FT(1)),
        (FT(0), FT(1)),
        (FT(1), FT(5))
    )
end

function rain_ice_collection_axes(FT)
    # Axes: (log_mass, log_lambda_r, Fᶠ, Fˡ, rime-density index); the ice
    # coordinates match `ice_integrals_axes`.
    return (
        (FT(LOG_MASS_MIN), FT(LOG_MASS_MAX)),
        (FT(LOG_LAMBDA_R_MIN), FT(LOG_LAMBDA_R_MAX)),
        (FT(0), FT(1)),
        (FT(0), FT(1)),
        (FT(1), FT(5))
    )
end
