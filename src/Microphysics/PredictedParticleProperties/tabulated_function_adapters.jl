using Oceananigans.Utils: Utils,
                          PreparedInterpolation,
                          TabulatedFunction,
                          TabulatedFunction1D,
                          TabulatedFunction4D,
                          TabulatedFunction5D,
                          prepare_interpolation

#####
##### Table wrappers carrying an indexed rime-density axis
#####
##### The ASCII lookup tables sample rime density on the non-uniform grid
##### {50, 250, 450, 650, 900} kg/m³. Rather than resample, the wrappers below
##### keep the table on its native index axis (1..5) and map a physical ρᶠ onto
##### that index with the same piecewise-linear transform the reference
##### implementation applies at runtime. This is the only thing that
##### distinguishes them from plain `TabulatedFunction4D`/`5D` objects.
#####

# Inverse of the {50, 250, 450, 650, 900} kg/m³ axis: 200 kg/m³ per index step up
# to index 4 at 650 (hence 1/200 = 0.005), then 250 kg/m³ per step (1/250 = 0.004).
@inline function rime_density_index(ρᶠ::FT) where FT
    return ifelse(ρᶠ ≤ FT(650),
                  (ρᶠ - FT(50))  * FT(0.005) + FT(1),
                  (ρᶠ - FT(650)) * FT(0.004) + FT(4))
end

struct RimeDensityIndexedTable4D{T}
    table :: T
end

@inline (f::RimeDensityIndexedTable4D)(log_m, Fᶠ, Fˡ, ρᶠ) = f.table(log_m, Fᶠ, Fˡ, rime_density_index(ρᶠ))
@inline (f::RimeDensityIndexedTable4D)(p::PreparedInterpolation{4}) = f.table(p)

struct RimeDensityIndexedTable5D{T}
    table :: T
end

@inline (f::RimeDensityIndexedTable5D)(log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ) = f.table(log_m, log_λʳ, Fᶠ, Fˡ, rime_density_index(ρᶠ))
@inline (f::RimeDensityIndexedTable5D)(p::PreparedInterpolation{5}) = f.table(p)

# Packed lookup tables sharing one `N`-dimensional coordinate axis across `C` columns.
# Data is stored in a single contiguous vector indexed with compile-time axis sizes `Dims`,
# interleaved by column (`column + C * linear_axis_index`) so co-located lookups at a grid
# point share cache lines and fold column offsets into compile-time immediates.
struct RimeDensityTablePack{N, Dims, C, A, R, D}
    data :: A
    range :: R
    inverse_Δ :: D
end

function Adapt.adapt_structure(to, pack::RimeDensityTablePack{N, Dims, C}) where {N, Dims, C}
    data = Adapt.adapt(to, pack.data)
    return RimeDensityTablePack{N, Dims, C, typeof(data), typeof(pack.range), typeof(pack.inverse_Δ)}(
        data, pack.range, pack.inverse_Δ)
end

function Architectures.on_architecture(arch, pack::RimeDensityTablePack{N, Dims, C}) where {N, Dims, C}
    data = on_architecture(arch, pack.data)
    return RimeDensityTablePack{N, Dims, C, typeof(data), typeof(pack.range), typeof(pack.inverse_Δ)}(
        data, pack.range, pack.inverse_Δ)
end

struct TableColumnSlice{T, N, Dims, C, A} <: AbstractArray{T, N}
    data :: A
    column :: Int
end

function Adapt.adapt_structure(to, s::TableColumnSlice{<:Any, N, Dims, C}) where {N, Dims, C}
    data = Adapt.adapt(to, s.data)
    return TableColumnSlice{eltype(data), N, Dims, C, typeof(data)}(data, s.column)
end

function Architectures.on_architecture(arch, s::TableColumnSlice{<:Any, N, Dims, C}) where {N, Dims, C}
    data = on_architecture(arch, s.data)
    return TableColumnSlice{eltype(data), N, Dims, C, typeof(data)}(data, s.column)
end

Base.size(::TableColumnSlice{<:Any, <:Any, Dims}) where Dims = Dims

@inline function Base.getindex(s::TableColumnSlice{<:Any, 4, Dims, C},
                               i::Integer, j::Integer, k::Integer, l::Integer) where {Dims, C}
    @boundscheck checkbounds(s, i, j, k, l)
    n₁, n₂, n₃, _ = Dims
    idx = s.column + C * ((i - 1) + n₁ * ((j - 1) + n₂ * ((k - 1) + n₃ * (l - 1))))
    return @inbounds s.data[idx]
end

@inline function Base.getindex(s::TableColumnSlice{<:Any, 5, Dims, C},
                               i::Integer, j::Integer, k::Integer, l::Integer, m::Integer) where {Dims, C}
    @boundscheck checkbounds(s, i, j, k, l, m)
    n₁, n₂, n₃, n₄, _ = Dims
    idx = s.column + C * ((i - 1) + n₁ * ((j - 1) + n₂ * ((k - 1) + n₃ * ((l - 1) + n₄ * (m - 1)))))
    return @inbounds s.data[idx]
end

@inline table_entry(::Nothing, column::Integer) = nothing
@inline table_entry(::RimeDensityTablePack{N, Dims, C, Nothing}, column::Integer) where {N, Dims, C} = nothing

@inline function table_entry(pack::RimeDensityTablePack{4, Dims, C, A}, column::Integer) where {Dims, C, A}
    slice = TableColumnSlice{eltype(A), 4, Dims, C, A}(pack.data, Int(column))
    return RimeDensityIndexedTable4D(
        TabulatedFunction{4, Nothing, typeof(slice), typeof(pack.range), typeof(pack.inverse_Δ)}(
            nothing, slice, pack.range, pack.inverse_Δ))
end

@inline function table_entry(pack::RimeDensityTablePack{5, Dims, C, A}, column::Integer) where {Dims, C, A}
    slice = TableColumnSlice{eltype(A), 5, Dims, C, A}(pack.data, Int(column))
    return RimeDensityIndexedTable5D(
        TabulatedFunction{5, Nothing, typeof(slice), typeof(pack.range), typeof(pack.inverse_Δ)}(
            nothing, slice, pack.range, pack.inverse_Δ))
end

@inline strip_table_pack_data(::Nothing) = nothing

@inline function strip_table_pack_data(pack::RimeDensityTablePack{N, Dims, C}) where {N, Dims, C}
    return RimeDensityTablePack{N, Dims, C, Nothing, typeof(pack.range), typeof(pack.inverse_Δ)}(
        nothing, pack.range, pack.inverse_Δ)
end

struct TableTupleSlice{T, N, Dims, M, Offset, A} <: AbstractArray{T, N}
    data :: A
end

function Adapt.adapt_structure(to, s::TableTupleSlice{<:Any, N, Dims, M, Offset}) where {N, Dims, M, Offset}
    data = Adapt.adapt(to, s.data)
    return TableTupleSlice{NTuple{M, eltype(data)}, N, Dims, M, Offset, typeof(data)}(data)
end

function Architectures.on_architecture(arch, s::TableTupleSlice{<:Any, N, Dims, M, Offset}) where {N, Dims, M, Offset}
    data = on_architecture(arch, s.data)
    return TableTupleSlice{NTuple{M, eltype(data)}, N, Dims, M, Offset, typeof(data)}(data)
end

Base.size(::TableTupleSlice{<:Any, <:Any, Dims}) where Dims = Dims

@inline function Base.getindex(s::TableTupleSlice{NTuple{M, FT}, 4, Dims, M, Offset},
                               i::Integer, j::Integer, k::Integer, l::Integer) where {M, FT, Dims, Offset}
    @boundscheck checkbounds(s, i, j, k, l)
    n₁, n₂, n₃, _ = Dims
    base = Offset + M * ((i - 1) + n₁ * ((j - 1) + n₂ * ((k - 1) + n₃ * (l - 1))))
    return ntuple(m -> @inbounds(s.data[base + m]), Val(M))
end

@inline function Base.getindex(s::TableTupleSlice{NTuple{M, FT}, 5, Dims, M, Offset},
                               i::Integer, j::Integer, k::Integer, l::Integer, p::Integer) where {M, FT, Dims, Offset}
    @boundscheck checkbounds(s, i, j, k, l, p)
    n₁, n₂, n₃, n₄, _ = Dims
    base = Offset + M * ((i - 1) + n₁ * ((j - 1) + n₂ * ((k - 1) + n₃ * ((l - 1) + n₄ * (p - 1)))))
    return ntuple(m -> @inbounds(s.data[base + m]), Val(M))
end

@inline function packed_tuple_table(slab::A, pack::RimeDensityTablePack{4, Dims}, ::Val{M}, ::Val{Offset}) where {A, Dims, M, Offset}
    slice = TableTupleSlice{NTuple{M, eltype(A)}, 4, Dims, M, Offset, A}(slab)
    return RimeDensityIndexedTable4D(
        TabulatedFunction{4, Nothing, typeof(slice), typeof(pack.range), typeof(pack.inverse_Δ)}(
            nothing, slice, pack.range, pack.inverse_Δ))
end

@inline function packed_tuple_table(slab::A, pack::RimeDensityTablePack{5, Dims}, ::Val{M}, ::Val{Offset}) where {A, Dims, M, Offset}
    slice = TableTupleSlice{NTuple{M, eltype(A)}, 5, Dims, M, Offset, A}(slab)
    return RimeDensityIndexedTable5D(
        TabulatedFunction{5, Nothing, typeof(slice), typeof(pack.range), typeof(pack.inverse_Δ)}(
            nothing, slice, pack.range, pack.inverse_Δ))
end

# Union alias for dispatch: accept either bare or rime-density-indexed ice tables.
const P3Table4D = Union{TabulatedFunction4D, RimeDensityIndexedTable4D}

@inline Utils.prepare_interpolation(f::RimeDensityIndexedTable4D, log_m, Fᶠ, Fˡ, ρᶠ) = prepare_interpolation(f.table, log_m, Fᶠ, Fˡ, rime_density_index(ρᶠ))
@inline Utils.prepare_interpolation(f::RimeDensityIndexedTable5D, log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ) = prepare_interpolation(f.table, log_m, log_λʳ, Fᶠ, Fˡ, rime_density_index(ρᶠ))
