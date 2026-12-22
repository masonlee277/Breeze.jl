#####
##### Opt-in temporal acoustic slab scheduler and L2-resident scratch layouts
#####

using Core: LLVMPtr
using KernelAbstractions: KernelAbstractions
using Oceananigans.Architectures: Architectures, AbstractArchitecture, array_type, convert_to_device
using Oceananigans.Grids: Grids, RectilinearGrid, LatitudeLongitudeGrid
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: kernel_backend, sync_device!, with_l2_persistence

@inline slab_zero_vector(arch::AbstractArchitecture, ::Type{T}, len::Int) where {T} = fill!(array_type(arch){T}(undef, len), zero(T))
@inline slab_zero_vector(::KernelAbstractions.CPU, ::Type{T}, len::Int) where {T} = zeros(T, len)
@inline slab_zero_vector(arch::AbstractArchitecture, ::Type{NTuple{2, T}}, len::Int) where {T} = fill!(array_type(arch){NTuple{2, T}}(undef, len), (zero(T), zero(T)))
@inline slab_zero_vector(::KernelAbstractions.CPU, ::Type{NTuple{2, T}}, len::Int) where {T} = fill((zero(T), zero(T)), len)

@inline slab_sync_backend!(arch::AbstractArchitecture) = sync_device!(arch)
@inline slab_sync_backend!(::KernelAbstractions.CPU) = nothing
@inline slab_sync_backend!(backend) = sync_device!(backend)

const GLOBAL_ADDRESS_SPACE = 1
const ACOUSTIC_SLAB_MIN_FIELD_TO_L2_RATIO = 2
const DEFAULT_CPU_L2_CACHE_BYTES = 4 * 1024 * 1024

const ACOUSTIC_SLAB_OVERRIDE = Ref{Union{Nothing, Bool}}(nothing)
const ACOUSTIC_SLAB_L2_BYTES_OVERRIDE = Ref{Int}(0)

#####
##### Section 1 — Branchless periodic and vertical clamping primitives
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Branchless single-wrap periodic index map equivalent to `mod1(idx, N)` for `idx` in `[1 - N, 2N]`.
"""
@inline function wrap_periodic(idx::Int, N::Int)
    idx = ifelse(idx < 1, idx + N, idx)
    idx = ifelse(idx > N, idx - N, idx)
    return idx
end

@inline function wrap_periodic(idx::Int32, N::Int32)
    idx = ifelse(idx < Int32(1), idx + N, idx)
    idx = ifelse(idx > N, idx - N, idx)
    return idx
end

@inline clamp_z(k::Int, Nz::Int) = clamp(k, 1, Nz)
@inline clamp_z(k::Int32, Nz::Int32) = clamp(k, Int32(1), Nz)

@generated datatype_alignment(::Type{T}) where {T} = :(Val($(Base.datatype_alignment(T))))

@inline slab_wrap_index(::Type{Periodic}, i::Int, N::Int) = wrap_periodic(i, N)
@inline slab_wrap_index(::Type{<:Any}, i::Int, N::Int) = i

#####
##### Section 2 — WrappedSlabGrid for continuous unwrapped periodic slab aprons
#####

"""
$(TYPEDEF)

Zero-overhead grid wrapper for temporal slab execution of acoustic kernels.
On `Periodic` horizontal axes, topology-aware difference and interpolation operators
index continuous unwrapped slab apron coordinates `(i - 1, i + 1, j - 1, j + 1)`
without jumping across `[1, Nx]` or `[1, Ny]`, while static metric lookups wrap into
the parent grid interior.
"""
struct WrappedSlabGrid{FT, TX, TY, TZ, Arch, SZ, G <: AbstractGrid{FT, TX, TY, TZ, Arch, SZ}} <: AbstractGrid{FT, TX, TY, TZ, Arch, SZ}
    parent :: G
    Nx :: Int
    Ny :: Int
    Nz :: Int
end

WrappedSlabGrid(grid::G) where {FT, TX, TY, TZ, Arch, SZ, G <: AbstractGrid{FT, TX, TY, TZ, Arch, SZ}} =
    WrappedSlabGrid{FT, TX, TY, TZ, Arch, SZ, G}(grid, size(grid, 1), size(grid, 2), size(grid, 3))

Adapt.adapt_structure(to, grid::WrappedSlabGrid) = WrappedSlabGrid(adapt(to, grid.parent))

@inline Base.size(grid::WrappedSlabGrid) = (grid.Nx, grid.Ny, grid.Nz)
@inline Base.size(grid::WrappedSlabGrid, d::Int) = size(grid.parent, d)
@inline Architectures.architecture(grid::WrappedSlabGrid) = architecture(grid.parent)
@inline Grids.halo_size(grid::WrappedSlabGrid) = halo_size(grid.parent)

const WrappedSlabGridXP = WrappedSlabGrid{FT, Periodic} where FT
const WrappedSlabGridYP = WrappedSlabGrid{FT, <:Any, Periodic} where FT
const HeightCompressibleDynamics = CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing}

# Continuous unwrapped periodic differences and interpolations on slab aprons
@inline δxTᶠᵃᵃ(i, j, k, grid::WrappedSlabGridXP, f, args...) = f(i, j, k, grid, args...) - f(i - 1, j, k, grid, args...)
@inline δyTᵃᶠᵃ(i, j, k, grid::WrappedSlabGridYP, f, args...) = f(i, j, k, grid, args...) - f(i, j - 1, k, grid, args...)
@inline δxTᶠᵃᵃ(i, j, k, grid::WrappedSlabGridXP, c::AbstractArray) = @inbounds c[i, j, k] - c[i - 1, j, k]
@inline δyTᵃᶠᵃ(i, j, k, grid::WrappedSlabGridYP, c::AbstractArray) = @inbounds c[i, j, k] - c[i, j - 1, k]

@inline δxTᶜᵃᵃ(i, j, k, grid::WrappedSlabGridXP, f, args...) = f(i + 1, j, k, grid, args...) - f(i, j, k, grid, args...)
@inline δyTᵃᶜᵃ(i, j, k, grid::WrappedSlabGridYP, f, args...) = f(i, j + 1, k, grid, args...) - f(i, j, k, grid, args...)
@inline δxTᶜᵃᵃ(i, j, k, grid::WrappedSlabGridXP, u::AbstractArray) = @inbounds u[i + 1, j, k] - u[i, j, k]
@inline δyTᵃᶜᵃ(i, j, k, grid::WrappedSlabGridYP, v::AbstractArray) = @inbounds v[i, j + 1, k] - v[i, j, k]

@inline ℑxTᶠᵃᵃ(i, j, k, grid::WrappedSlabGridXP{FT}, f, args...) where FT = (one(FT) / 2) * (f(i - 1, j, k, grid, args...) + f(i, j, k, grid, args...))
@inline ℑyTᵃᶠᵃ(i, j, k, grid::WrappedSlabGridYP{FT}, f, args...) where FT = (one(FT) / 2) * (f(i, j - 1, k, grid, args...) + f(i, j, k, grid, args...))
@inline ℑxTᶠᵃᵃ(i, j, k, grid::WrappedSlabGridXP{FT}, c::AbstractArray) where FT = @inbounds (one(FT) / 2) * (c[i - 1, j, k] + c[i, j, k])
@inline ℑyTᵃᶠᵃ(i, j, k, grid::WrappedSlabGridYP{FT}, c::AbstractArray) where FT = @inbounds (one(FT) / 2) * (c[i, j - 1, k] + c[i, j, k])

@inline ℑxTᶜᵃᵃ(i, j, k, grid::WrappedSlabGridXP{FT}, f, args...) where FT = (one(FT) / 2) * (f(i, j, k, grid, args...) + f(i + 1, j, k, grid, args...))
@inline ℑyTᵃᶜᵃ(i, j, k, grid::WrappedSlabGridYP{FT}, f, args...) where FT = (one(FT) / 2) * (f(i, j, k, grid, args...) + f(i, j + 1, k, grid, args...))
@inline ℑxTᶜᵃᵃ(i, j, k, grid::WrappedSlabGridXP{FT}, u::AbstractArray) where FT = @inbounds (one(FT) / 2) * (u[i, j, k] + u[i + 1, j, k])
@inline ℑyTᵃᶜᵃ(i, j, k, grid::WrappedSlabGridYP{FT}, v::AbstractArray) where FT = @inbounds (one(FT) / 2) * (v[i, j, k] + v[i, j + 1, k])

# Static grid metrics and stage-entry base fields wrap horizontal indices onto grid.parent
for metric in (:Δxᶠᶜᶜ, :Δyᶜᶠᶜ, :Δx⁻¹ᶠᶜᶜ, :Δy⁻¹ᶜᶠᶜ, :Δz⁻¹ᶜᶜᶜ, :Δz⁻¹ᶜᶜᶠ, :Axᶠᶜᶜ, :Ayᶜᶠᶜ, :Azᶜᶜᶠ, :V⁻¹ᶜᶜᶜ)
    @eval @inline Operators.$metric(i::Integer, j::Integer, k::Integer, grid::WrappedSlabGrid{FT, TX, TY}) where {FT, TX, TY} =
        Operators.$metric(slab_wrap_index(TX, Int(i), grid.Nx), slab_wrap_index(TY, Int(j), grid.Ny), k, grid.parent)
end

@inline AtmosphereModels.x_pressure_gradient(i, j, k, grid::WrappedSlabGrid{FT, TX, TY}, d::HeightCompressibleDynamics) where {FT, TX, TY} =
    AtmosphereModels.x_pressure_gradient(slab_wrap_index(TX, Int(i), grid.Nx), slab_wrap_index(TY, Int(j), grid.Ny), k, grid.parent, d)

@inline AtmosphereModels.y_pressure_gradient(i, j, k, grid::WrappedSlabGrid{FT, TX, TY}, d::HeightCompressibleDynamics) where {FT, TX, TY} =
    AtmosphereModels.y_pressure_gradient(slab_wrap_index(TX, Int(i), grid.Nx), slab_wrap_index(TY, Int(j), grid.Ny), k, grid.parent, d)

@inline AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid::WrappedSlabGrid{FT, TX, TY}, d::HeightCompressibleDynamics) where {FT, TX, TY} =
    AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(slab_wrap_index(TX, Int(i), grid.Nx), slab_wrap_index(TY, Int(j), grid.Ny), k, grid.parent, d)

@inline AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid::WrappedSlabGrid{FT, TX, TY}, d::HeightCompressibleDynamics) where {FT, TX, TY} =
    AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(slab_wrap_index(TX, Int(i), grid.Nx), slab_wrap_index(TY, Int(j), grid.Ny), k, grid.parent, d)

@inline AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid::WrappedSlabGrid{FT, TX, TY}, d::HeightCompressibleDynamics) where {FT, TX, TY} =
    AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(slab_wrap_index(TX, Int(i), grid.Nx), slab_wrap_index(TY, Int(j), grid.Ny), k, grid.parent, d)

@inline sponge_damping(i, j, k, grid::WrappedSlabGrid{FT, TX, TY}, sponge::UpperSponge) where {FT, TX, TY} =
    @inbounds sponge.damping_profile[slab_wrap_index(TX, Int(i), grid.Nx), slab_wrap_index(TY, Int(j), grid.Ny), k]

#####
##### Section 3 — Periodic global reader and interior-only velocity accumulator
#####

struct SlabWrappedGlobalView{TX, TY, T, A <: AbstractArray{T, 3}} <: AbstractArray{T, 3}
    data :: A
    Nx :: Int32
    Ny :: Int32
end

@inline function wrap_global_for_slab(field::AbstractArray{T, 3}, grid::AbstractGrid{<:Any, TX, TY}) where {T, TX, TY}
    return SlabWrappedGlobalView{TX, TY, T, typeof(field)}(field, Int32(size(grid, 1)), Int32(size(grid, 2)))
end

@inline Base.size(v::SlabWrappedGlobalView) = size(v.data)
@inline Base.IndexStyle(::Type{<:SlabWrappedGlobalView}) = IndexCartesian()

@inline function Base.getindex(v::SlabWrappedGlobalView{TX, TY}, i::Integer, j::Integer, k::Integer) where {TX, TY}
    i′ = slab_wrap_index(TX, Int(i), Int(v.Nx))
    j′ = slab_wrap_index(TY, Int(j), Int(v.Ny))
    @inbounds return v.data[i′, j′, Int(k)]
end

function Adapt.adapt_structure(to, v::SlabWrappedGlobalView{TX, TY}) where {TX, TY}
    adapted = adapt(to, v.data)
    return SlabWrappedGlobalView{TX, TY, eltype(adapted), typeof(adapted)}(adapted, v.Nx, v.Ny)
end

struct SlabInteriorMask{A}
    parent :: A
    i0 :: Int32
    i1 :: Int32
    j0 :: Int32
    j1 :: Int32
end

Adapt.adapt_structure(to, mask::SlabInteriorMask) = SlabInteriorMask(adapt(to, mask.parent), mask.i0, mask.i1, mask.j0, mask.j1)

@inline function accumulate_substep!(dest::SlabInteriorMask, i, j, k, value, first_substep)
    if (i >= dest.i0) & (i <= dest.i1) & (j >= dest.j0) & (j <= dest.j1)
        accumulate_substep!(dest.parent, i, j, k, value, first_substep)
    end
    return nothing
end

#####
##### Section 4 — Zero-overhead slab global layouts (AlignedXYZ, ColBlk32z, AoS2)
#####

struct AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, IsPeriodic, V <: AbstractVector{T}} <: AbstractArray{T, 3}
    buf :: V
end

struct AlignedGlobalField3DDev{T, Nx, Ny, Nz, H, SX, PadHead, IsPeriodic, AS} <: AbstractArray{T, 3}
    ptr :: LLVMPtr{T, AS}
end

function aligned_global_params(::Type{T}, Nx::Int, Ny::Int, Nz::Int, H::Int = 5; align_bytes::Int = 128) where {T}
    es = Base.aligned_sizeof(T)
    align_elems = max(1, align_bytes ÷ es)
    Tx = Nx + 2H
    Ty = Ny + 2H
    Tz = Nz + 2H
    SX = cld(Tx, align_elems) * align_elems
    PadHead = mod(-H, align_elems)
    origin_elem = (PadHead + H) + SX * (H + Ty * H)
    total_len = PadHead + SX * Ty * Tz
    return (; Nx, Ny, Nz, H, Tx, Ty, Tz, SX, PadHead, origin_elem, total_len)
end

function aligned_global_field(::Type{T}, Nx::Int, Ny::Int, Nz::Int;
                              H::Int = 5, periodic::Bool = true, backend = KernelAbstractions.CPU()) where {T}
    p = aligned_global_params(T, Nx, Ny, Nz, H)
    buf = slab_zero_vector(backend, T, p.total_len)
    return AlignedGlobalField3D{T, Nx, Ny, Nz, H, p.SX, p.PadHead, periodic, typeof(buf)}(buf)
end

Base.size(::Union{AlignedGlobalField3D{T, Nx, Ny, Nz}, AlignedGlobalField3DDev{T, Nx, Ny, Nz}}) where {T, Nx, Ny, Nz} = (Nx, Ny, Nz)
Base.IndexStyle(::Type{<:AlignedGlobalField3D}) = IndexCartesian()
Base.IndexStyle(::Type{<:AlignedGlobalField3DDev}) = IndexCartesian()
Base.parent(f::AlignedGlobalField3D) = f.buf

@inline function aligned_origin_000_elem(::Val{Ny}, ::Val{H}, ::Val{SX}, ::Val{PadHead}) where {Ny, H, SX, PadHead}
    Ty = Ny + 2H
    return (PadHead + H - 1) + SX * ((H - 1) + Ty * (H - 1))
end

@inline function aligned_rel_offset(::Val{true}, ::Val{Nx}, ::Val{Ny}, ::Val{Nz}, ::Val{H}, ::Val{SX},
                                    i::Int, j::Int, k::Int) where {Nx, Ny, Nz, H, SX}
    ix = wrap_periodic(i, Nx)
    iy = wrap_periodic(j, Ny)
    iz = clamp_z(k, Nz)
    Ty = Ny + 2H
    return ix + SX * (iy + Ty * iz)
end

@inline function aligned_rel_offset(::Val{false}, ::Val{Nx}, ::Val{Ny}, ::Val{Nz}, ::Val{H}, ::Val{SX},
                                    i::Int, j::Int, k::Int) where {Nx, Ny, Nz, H, SX}
    Ty = Ny + 2H
    return i + SX * (j + Ty * k)
end

@inline function Base.getindex(f::AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, Per}, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, H, SX, PadHead, Per}
    orig = aligned_origin_000_elem(Val(Ny), Val(H), Val(SX), Val(PadHead))
    off = aligned_rel_offset(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(H), Val(SX), Int(i), Int(j), Int(k))
    @inbounds return f.buf[orig + off + 1]
end

@inline function Base.setindex!(f::AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, Per}, v, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, H, SX, PadHead, Per}
    orig = aligned_origin_000_elem(Val(Ny), Val(H), Val(SX), Val(PadHead))
    off = aligned_rel_offset(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(H), Val(SX), Int(i), Int(j), Int(k))
    @inbounds f.buf[orig + off + 1] = convert(T, v)
    return f
end

@inline function Base.getindex(f::AlignedGlobalField3DDev{T, Nx, Ny, Nz, H, SX, PadHead, Per}, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, H, SX, PadHead, Per}
    off = aligned_rel_offset(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(H), Val(SX), Int(i), Int(j), Int(k))
    return Base.unsafe_load(f.ptr, off + 1, datatype_alignment(T))
end

@inline function Base.setindex!(f::AlignedGlobalField3DDev{T, Nx, Ny, Nz, H, SX, PadHead, Per}, v, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, H, SX, PadHead, Per}
    off = aligned_rel_offset(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(H), Val(SX), Int(i), Int(j), Int(k))
    Base.unsafe_store!(f.ptr, convert(T, v)::T, off + 1, datatype_alignment(T))
    return f
end

function Adapt.adapt_structure(to, f::AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, Per}) where {T, Nx, Ny, Nz, H, SX, PadHead, Per}
    dev = adapt(to, f.buf)
    return AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, Per, typeof(dev)}(dev)
end

struct ColBlk32zField3D{T, Nx, Ny, Nz, NBX, IsPeriodic, V <: AbstractVector{T}} <: AbstractArray{T, 3}
    buf :: V
end

struct ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, IsPeriodic, AS} <: AbstractArray{T, 3}
    ptr :: LLVMPtr{T, AS}
end

function colblk32z_field(::Type{T}, Nx::Int, Ny::Int, Nz::Int; periodic::Bool = true, backend = KernelAbstractions.CPU()) where {T}
    NBX = cld(Nx, 32)
    buf = slab_zero_vector(backend, T, 32 * Nz * NBX * Ny)
    return ColBlk32zField3D{T, Nx, Ny, Nz, NBX, periodic, typeof(buf)}(buf)
end

Base.size(::Union{ColBlk32zField3D{T, Nx, Ny, Nz}, ColBlk32zField3DDev{T, Nx, Ny, Nz}}) where {T, Nx, Ny, Nz} = (Nx, Ny, Nz)
Base.IndexStyle(::Type{<:ColBlk32zField3D}) = IndexCartesian()
Base.IndexStyle(::Type{<:ColBlk32zField3DDev}) = IndexCartesian()
Base.parent(f::ColBlk32zField3D) = f.buf

@inline function colblk32z_linear_idx(::Val{true}, ::Val{Nx}, ::Val{Ny}, ::Val{Nz}, ::Val{NBX},
                                      i::Int, j::Int, k::Int) where {Nx, Ny, Nz, NBX}
    ix0 = wrap_periodic(i, Nx) - 1
    iy0 = wrap_periodic(j, Ny) - 1
    iz0 = clamp_z(k, Nz) - 1
    return 1 + (ix0 & 31) + ((iz0 + Nz * ((ix0 >> 5) + NBX * iy0)) << 5)
end

@inline function colblk32z_linear_idx(::Val{false}, ::Val{Nx}, ::Val{Ny}, ::Val{Nz}, ::Val{NBX},
                                      i::Int, j::Int, k::Int) where {Nx, Ny, Nz, NBX}
    ix0 = i - 1
    iy0 = j - 1
    iz0 = k - 1
    return 1 + (ix0 & 31) + ((iz0 + Nz * ((ix0 >> 5) + NBX * iy0)) << 5)
end

@inline colblk32z_linear_idx(::Val{Nx}, ::Val{Ny}, ::Val{Nz}, ::Val{NBX}, i::Int, j::Int, k::Int) where {Nx, Ny, Nz, NBX} =
    colblk32z_linear_idx(Val(true), Val(Nx), Val(Ny), Val(Nz), Val(NBX), i, j, k)

@inline Base.getindex(f::ColBlk32zField3D{T, Nx, Ny, Nz, NBX, Per}, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, NBX, Per} =
    @inbounds f.buf[colblk32z_linear_idx(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(NBX), Int(i), Int(j), Int(k))]

@inline function Base.setindex!(f::ColBlk32zField3D{T, Nx, Ny, Nz, NBX, Per}, v, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, NBX, Per}
    @inbounds f.buf[colblk32z_linear_idx(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(NBX), Int(i), Int(j), Int(k))] = convert(T, v)
    return f
end

@inline Base.getindex(f::ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, Per}, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, NBX, Per} =
    Base.unsafe_load(f.ptr, colblk32z_linear_idx(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(NBX), Int(i), Int(j), Int(k)), datatype_alignment(T))

@inline function Base.setindex!(f::ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, Per}, v, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, NBX, Per}
    Base.unsafe_store!(f.ptr, convert(T, v)::T, colblk32z_linear_idx(Val(Per), Val(Nx), Val(Ny), Val(Nz), Val(NBX), Int(i), Int(j), Int(k)), datatype_alignment(T))
    return f
end

function Adapt.adapt_structure(to, f::ColBlk32zField3D{T, Nx, Ny, Nz, NBX, Per}) where {T, Nx, Ny, Nz, NBX, Per}
    dev = adapt(to, f.buf)
    return ColBlk32zField3D{T, Nx, Ny, Nz, NBX, Per, typeof(dev)}(dev)
end

struct AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX, V <: AbstractVector{NTuple{2, T}}} <: AbstractArray{NTuple{2, T}, 3}
    buf :: V
end

struct AoS2ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, AS} <: AbstractArray{NTuple{2, T}, 3}
    ptr :: LLVMPtr{NTuple{2, Base.VecElement{T}}, AS}
end

function aos2_colblk32z_field(::Type{T}, Nx::Int, Ny::Int, Nz::Int; backend = KernelAbstractions.CPU()) where {T}
    NBX = cld(Nx, 32)
    buf = slab_zero_vector(backend, NTuple{2, T}, 32 * Nz * NBX * Ny)
    return AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX, typeof(buf)}(buf)
end

Base.size(::Union{AoS2ColBlk32zField3D{T, Nx, Ny, Nz}, AoS2ColBlk32zField3DDev{T, Nx, Ny, Nz}}) where {T, Nx, Ny, Nz} = (Nx, Ny, Nz)
Base.IndexStyle(::Type{<:AoS2ColBlk32zField3D}) = IndexCartesian()
Base.IndexStyle(::Type{<:AoS2ColBlk32zField3DDev}) = IndexCartesian()
Base.parent(f::AoS2ColBlk32zField3D) = f.buf

@inline Base.getindex(f::AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX}, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, NBX} =
    @inbounds f.buf[colblk32z_linear_idx(Val(Nx), Val(Ny), Val(Nz), Val(NBX), Int(i), Int(j), Int(k))]

@inline function Base.setindex!(f::AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX}, v::NTuple{2, T}, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, NBX}
    @inbounds f.buf[colblk32z_linear_idx(Val(Nx), Val(Ny), Val(Nz), Val(NBX), Int(i), Int(j), Int(k))] = v
    return f
end

@inline function Base.getindex(f::AoS2ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX}, i::Integer, j::Integer, k::Integer) where {T, Nx, Ny, Nz, NBX}
    idx = colblk32z_linear_idx(Val(Nx), Val(Ny), Val(Nz), Val(NBX), Int(i), Int(j), Int(k))
    v = Base.unsafe_load(f.ptr, idx, Val(2 * Base.aligned_sizeof(T)))
    return (v[1].value, v[2].value)
end

function Adapt.adapt_structure(to, f::AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX}) where {T, Nx, Ny, Nz, NBX}
    dev = adapt(to, f.buf)
    return AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX, typeof(dev)}(dev)
end

function fill_field!(f::AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, Per}, h::Array{T, 3}; fill_halos::Bool = true) where {T, Nx, Ny, Nz, H, SX, PadHead, Per}
    size(h) == (Nx, Ny, Nz) || throw(ArgumentError("Input array size $(size(h)) must match field size ($Nx, $Ny, $Nz)"))
    tmp = zeros(T, length(f.buf))
    orig = aligned_origin_000_elem(Val(Ny), Val(H), Val(SX), Val(PadHead))
    Ty = Ny + 2H
    if fill_halos
        @inbounds for k in (1 - H):(Nz + H), j in (1 - H):(Ny + H), i in (1 - H):(Nx + H)
            ii = wrap_periodic(i, Nx)
            jj = wrap_periodic(j, Ny)
            kk = clamp_z(k, Nz)
            tmp[orig + (i + SX * (j + Ty * k)) + 1] = h[ii, jj, kk]
        end
    else
        fill!(tmp, T(NaN))
        @inbounds for k in 1:Nz, j in 1:Ny, i in 1:Nx
            tmp[orig + (i + SX * (j + Ty * k)) + 1] = h[i, j, k]
        end
    end
    copyto!(f.buf, tmp)
    return f
end

function fill_field!(f::ColBlk32zField3D{T, Nx, Ny, Nz, NBX}, h::Array{T, 3}) where {T, Nx, Ny, Nz, NBX}
    size(h) == (Nx, Ny, Nz) || throw(ArgumentError("Input array size $(size(h)) must match field size ($Nx, $Ny, $Nz)"))
    tmp = zeros(T, length(f.buf))
    @inbounds for k in 1:Nz, j in 1:Ny, i in 1:Nx
        tmp[colblk32z_linear_idx(Val(Nx), Val(Ny), Val(Nz), Val(NBX), i, j, k)] = h[i, j, k]
    end
    copyto!(f.buf, tmp)
    return f
end

function fill_field!(f::AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX}, a::Array{T, 3}, β::Array{T, 3}) where {T, Nx, Ny, Nz, NBX}
    (size(a) == (Nx, Ny, Nz) && size(β) == (Nx, Ny, Nz)) ||
        throw(ArgumentError("Input array sizes $(size(a)) and $(size(β)) must match field size ($Nx, $Ny, $Nz)"))
    tmp = fill((zero(T), zero(T)), length(f.buf))
    @inbounds for k in 1:Nz, j in 1:Ny, i in 1:Nx
        tmp[colblk32z_linear_idx(Val(Nx), Val(Ny), Val(Nz), Val(NBX), i, j, k)] = (a[i, j, k], β[i, j, k])
    end
    copyto!(f.buf, tmp)
    return f
end

function field_to_array(f::AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead}) where {T, Nx, Ny, Nz, H, SX, PadHead}
    tmp = Array(f.buf)
    h = Array{T, 3}(undef, Nx, Ny, Nz)
    orig = aligned_origin_000_elem(Val(Ny), Val(H), Val(SX), Val(PadHead))
    Ty = Ny + 2H
    @inbounds for k in 1:Nz, j in 1:Ny, i in 1:Nx
        h[i, j, k] = tmp[orig + (i + SX * (j + Ty * k)) + 1]
    end
    return h
end

function field_to_array(f::ColBlk32zField3D{T, Nx, Ny, Nz, NBX}) where {T, Nx, Ny, Nz, NBX}
    tmp = Array(f.buf)
    h = Array{T, 3}(undef, Nx, Ny, Nz)
    @inbounds for k in 1:Nz, j in 1:Ny, i in 1:Nx
        h[i, j, k] = tmp[colblk32z_linear_idx(Val(Nx), Val(Ny), Val(Nz), Val(NBX), i, j, k)]
    end
    return h
end

#####
##### Section 5 — L2-resident SlabScratchPool, PingPongSlabScratchPool, and (0,0,0) SlabScratchViewDev
#####

struct SlabScratchSlot{T, Layout, Nz, Sx, Sy, V <: AbstractVector{T}}
    buf :: V
    pad_x :: Int
    pad_y :: Int
    apron :: NTuple{4, Int}
    nbytes :: Int
end

struct SlabScratchView{T, Layout, Nz, Sx, Sy, V <: AbstractVector{T}} <: AbstractArray{T, 3}
    buf :: V
    off_x :: Int32
    off_y :: Int32
end

"""
$(TYPEDEF)

Device view over a `SlabScratchSlot`. For `:xyz` layout, `ptr` is pre-offset to
logical `(0, 0, 0)` so device indexing computes `i + Sx * (j + Sy * k)` without
subtracting `off_x` or `off_y` per access; `off_x` and `off_y` are retained to
reconstruct the exact allocation base pointer for alias extent queries.
"""
struct SlabScratchViewDev{T, Layout, Nz, Sx, Sy, AS} <: AbstractArray{T, 3}
    ptr :: LLVMPtr{T, AS}
    off_x :: Int32
    off_y :: Int32
end

"""
$(TYPEDEF)

Bounds-checked view over a `SlabScratchSlot` that logs any access outside the
slab's continuous unwrapped local window into `oob_log` and returns `NaN`.
"""
struct CheckedSlabScratchView{T, Layout, Nz, Sx, Sy, V <: AbstractVector{T}, F <: AbstractVector{Int32}} <: AbstractArray{T, 3}
    buf :: V
    oob_log :: F
    off_x :: Int32
    off_y :: Int32
end

Base.size(::Union{SlabScratchView{T, L, Nz, Sx, Sy}, SlabScratchViewDev{T, L, Nz, Sx, Sy}, CheckedSlabScratchView{T, L, Nz, Sx, Sy}}) where {T, L, Nz, Sx, Sy} = (Sx, Sy, Nz)
Base.IndexStyle(::Type{<:SlabScratchView}) = IndexCartesian()
Base.IndexStyle(::Type{<:SlabScratchViewDev}) = IndexCartesian()
Base.IndexStyle(::Type{<:CheckedSlabScratchView}) = IndexCartesian()
Base.parent(v::SlabScratchView) = v.buf
Base.parent(v::CheckedSlabScratchView) = v.buf

function scratch_slot_geometry(Tx::Int, Ty::Int, Nz::Int, apron::NTuple{4, Int}, layout::Symbol)
    ax_lo, ax_hi, ay_lo, ay_hi = apron
    if layout === :xyz
        pad_x = ax_lo == 0 ? 0 : (ax_lo <= 8 ? 8 : cld(ax_lo, 8) * 8)
        Sx = cld(pad_x + Tx + ax_hi, 8) * 8
        pad_y = ay_lo
        Sy = ay_lo + Ty + ay_hi
        len = Sx * Sy * Nz
    elseif layout === :col32z
        pad_x = ax_lo == 0 ? 0 : cld(ax_lo, 32) * 32
        NBX_s = cld(pad_x + Tx + ax_hi, 32)
        Sx = NBX_s
        pad_y = ay_lo
        Sy = ay_lo + Ty + ay_hi
        len = 32 * Nz * NBX_s * Sy
    else
        throw(ArgumentError("Unsupported scratch layout $(repr(layout)); expected :xyz or :col32z"))
    end
    return (; pad_x, pad_y, Sx, Sy, len)
end

function make_scratch_slot_from_buffer(buf::V, ::Type{T}, Nz::Int, apron::NTuple{4, Int},
                                       layout::Symbol, geom) where {T, V <: AbstractVector{T}}
    return SlabScratchSlot{T, layout, Nz, geom.Sx, geom.Sy, V}(buf, geom.pad_x, geom.pad_y, apron, geom.len * sizeof(T))
end

function make_scratch_slot(::Type{T}, Tx::Int, Ty::Int, Nz::Int, apron::NTuple{4, Int};
                           layout::Symbol = :xyz, backend = KernelAbstractions.CPU()) where {T}
    geom = scratch_slot_geometry(Tx, Ty, Nz, apron, layout)
    buf = slab_zero_vector(backend, T, geom.len)
    return make_scratch_slot_from_buffer(buf, T, Nz, apron, layout, geom)
end

@inline slab_scratch_origin_000_elem(off_x::Int32, off_y::Int32, ::Val{Sx}, ::Val{Sy}) where {Sx, Sy} =
    (-Int(off_x) - 1) + Sx * ((-Int(off_y) - 1) - Sy)

@inline slab_scratch_relative_offset(i::Int, j::Int, k::Int, ::Val{Nz}, ::Val{Sx}, ::Val{Sy}) where {Nz, Sx, Sy} =
    i + Sx * (j + Sy * clamp_z(k, Nz))

@inline function slab_scratch_base_pointer(a::SlabScratchViewDev{T, :xyz, Nz, Sx, Sy, AS}) where {T, Nz, Sx, Sy, AS}
    orig = slab_scratch_origin_000_elem(a.off_x, a.off_y, Val(Sx), Val(Sy))
    return a.ptr - orig * Base.aligned_sizeof(T)
end

@inline slab_scratch_base_pointer(a::SlabScratchViewDev{T, :col32z}) where {T} = a.ptr

@inline slab_scratch_total_bytes(::Type{T}, ::Val{:xyz}, ::Val{Nz}, ::Val{Sx}, ::Val{Sy}) where {T, Nz, Sx, Sy} =
    UInt(Sx * Sy * Nz * Base.aligned_sizeof(T))

@inline slab_scratch_total_bytes(::Type{T}, ::Val{:col32z}, ::Val{Nz}, ::Val{NBX}, ::Val{Sy}) where {T, Nz, NBX, Sy} =
    UInt(32 * Nz * NBX * Sy * Base.aligned_sizeof(T))

@inline function slab_scratch_alias_extent(a::SlabScratchViewDev{T, L, Nz, Sx, Sy}) where {T, L, Nz, Sx, Sy}
    base = UInt(slab_scratch_base_pointer(a))
    return base, base + slab_scratch_total_bytes(T, Val(L), Val(Nz), Val(Sx), Val(Sy))
end

@inline function make_slab_scratch_view_dev(::Type{T}, ::Val{:xyz}, ::Val{Nz}, ::Val{Sx}, ::Val{Sy},
                                            base_ptr::LLVMPtr{T, AS}, off_x::Int32, off_y::Int32) where {T, Nz, Sx, Sy, AS}
    orig = slab_scratch_origin_000_elem(off_x, off_y, Val(Sx), Val(Sy))
    ptr_000 = base_ptr + orig * Base.aligned_sizeof(T)
    return SlabScratchViewDev{T, :xyz, Nz, Sx, Sy, AS}(ptr_000, off_x, off_y)
end

@inline function make_slab_scratch_view_dev(::Type{T}, ::Val{:col32z}, ::Val{Nz}, ::Val{NBX}, ::Val{Sy},
                                            base_ptr::LLVMPtr{T, AS}, off_x::Int32, off_y::Int32) where {T, Nz, NBX, Sy, AS}
    return SlabScratchViewDev{T, :col32z, Nz, NBX, Sy, AS}(base_ptr, off_x, off_y)
end

@inline bind_slab(slot::SlabScratchSlot{T, L, Nz, Sx, Sy, V}, i0::Integer, j0::Integer) where {T, L, Nz, Sx, Sy, V} =
    SlabScratchView{T, L, Nz, Sx, Sy, V}(slot.buf, Int32(i0 - slot.pad_x - 1), Int32(j0 - slot.pad_y - 1))

@inline bind_slab_checked(slot::SlabScratchSlot{T, L, Nz, Sx, Sy, V}, i0::Integer, j0::Integer,
                          oob_log::F = zeros(Int32, 4)) where {T, L, Nz, Sx, Sy, V, F <: AbstractVector{Int32}} =
    CheckedSlabScratchView{T, L, Nz, Sx, Sy, V, F}(slot.buf, oob_log, Int32(i0 - slot.pad_x - 1), Int32(j0 - slot.pad_y - 1))

@inline function bind_slab(v::SlabScratchViewDev{T, L, Nz, Sx, Sy, AS}, i0::Int32, j0::Int32, pad_x::Int32, pad_y::Int32) where {T, L, Nz, Sx, Sy, AS}
    new_off_x = i0 - pad_x - Int32(1)
    new_off_y = j0 - pad_y - Int32(1)
    return make_slab_scratch_view_dev(T, Val(L), Val(Nz), Val(Sx), Val(Sy), slab_scratch_base_pointer(v), new_off_x, new_off_y)
end

@inline function scratch_linear_idx(::Val{:xyz}, i::Int, j::Int, k::Int, off_x::Int32, off_y::Int32,
                                    ::Val{Nz}, ::Val{Sx}, ::Val{Sy}) where {Nz, Sx, Sy}
    ix0 = i - Int(off_x) - 1
    iy0 = j - Int(off_y) - 1
    iz0 = clamp_z(k, Nz) - 1
    return 1 + ix0 + Sx * (iy0 + Sy * iz0)
end

@inline function scratch_linear_idx(::Val{:col32z}, i::Int, j::Int, k::Int, off_x::Int32, off_y::Int32,
                                    ::Val{Nz}, ::Val{NBX_s}, ::Val{Sy}) where {Nz, NBX_s, Sy}
    ix0 = i - Int(off_x) - 1
    iy0 = j - Int(off_y) - 1
    iz0 = clamp_z(k, Nz) - 1
    return 1 + (ix0 & 31) + ((iz0 + Nz * ((ix0 >> 5) + NBX_s * iy0)) << 5)
end

@inline Base.getindex(v::SlabScratchView{T, L, Nz, Sx, Sy}, i::Integer, j::Integer, k::Integer) where {T, L, Nz, Sx, Sy} =
    @inbounds v.buf[scratch_linear_idx(Val(L), Int(i), Int(j), Int(k), v.off_x, v.off_y, Val(Nz), Val(Sx), Val(Sy))]

@inline function Base.setindex!(v::SlabScratchView{T, L, Nz, Sx, Sy}, val, i::Integer, j::Integer, k::Integer) where {T, L, Nz, Sx, Sy}
    @inbounds v.buf[scratch_linear_idx(Val(L), Int(i), Int(j), Int(k), v.off_x, v.off_y, Val(Nz), Val(Sx), Val(Sy))] = convert(T, val)
    return v
end

@inline Base.getindex(v::SlabScratchViewDev{T, :xyz, Nz, Sx, Sy}, i::Integer, j::Integer, k::Integer) where {T, Nz, Sx, Sy} =
    Base.unsafe_load(v.ptr, slab_scratch_relative_offset(Int(i), Int(j), Int(k), Val(Nz), Val(Sx), Val(Sy)) + 1, datatype_alignment(T))

@inline function Base.setindex!(v::SlabScratchViewDev{T, :xyz, Nz, Sx, Sy}, val, i::Integer, j::Integer, k::Integer) where {T, Nz, Sx, Sy}
    Base.unsafe_store!(v.ptr, convert(T, val)::T, slab_scratch_relative_offset(Int(i), Int(j), Int(k), Val(Nz), Val(Sx), Val(Sy)) + 1, datatype_alignment(T))
    return v
end

@inline Base.getindex(v::SlabScratchViewDev{T, :col32z, Nz, NBX, Sy}, i::Integer, j::Integer, k::Integer) where {T, Nz, NBX, Sy} =
    Base.unsafe_load(v.ptr, scratch_linear_idx(Val(:col32z), Int(i), Int(j), Int(k), v.off_x, v.off_y, Val(Nz), Val(NBX), Val(Sy)), datatype_alignment(T))

@inline function Base.setindex!(v::SlabScratchViewDev{T, :col32z, Nz, NBX, Sy}, val, i::Integer, j::Integer, k::Integer) where {T, Nz, NBX, Sy}
    Base.unsafe_store!(v.ptr, convert(T, val)::T, scratch_linear_idx(Val(:col32z), Int(i), Int(j), Int(k), v.off_x, v.off_y, Val(Nz), Val(NBX), Val(Sy)), datatype_alignment(T))
    return v
end

@inline function scratch_index_out_of_bounds(::Val{L}, i::Int, j::Int, off_x::Int32, off_y::Int32, Sx::Int, Sy::Int) where {L}
    ix0 = i - Int(off_x) - 1
    iy0 = j - Int(off_y) - 1
    x_cap = (L === :col32z) ? (32 * Sx) : Sx
    return (ix0 < 0 || ix0 >= x_cap || iy0 < 0 || iy0 >= Sy), ix0
end

@inline function Base.getindex(v::CheckedSlabScratchView{T, L, Nz, Sx, Sy}, i::Integer, j::Integer, k::Integer) where {T, L, Nz, Sx, Sy}
    oob, ix0 = scratch_index_out_of_bounds(Val(L), Int(i), Int(j), v.off_x, v.off_y, Sx, Sy)
    if oob
        @inbounds begin
            v.oob_log[1] += Int32(1)
            v.oob_log[2] = Int32(i)
            v.oob_log[3] = Int32(j)
            v.oob_log[4] = Int32(ix0)
        end
        return T(NaN)
    end
    @inbounds return v.buf[scratch_linear_idx(Val(L), Int(i), Int(j), Int(k), v.off_x, v.off_y, Val(Nz), Val(Sx), Val(Sy))]
end

@inline function Base.setindex!(v::CheckedSlabScratchView{T, L, Nz, Sx, Sy}, val, i::Integer, j::Integer, k::Integer) where {T, L, Nz, Sx, Sy}
    oob, ix0 = scratch_index_out_of_bounds(Val(L), Int(i), Int(j), v.off_x, v.off_y, Sx, Sy)
    if oob
        @inbounds begin
            v.oob_log[1] += Int32(1)
            v.oob_log[2] = Int32(i)
            v.oob_log[3] = Int32(j)
            v.oob_log[4] = Int32(ix0)
        end
        return v
    end
    @inbounds v.buf[scratch_linear_idx(Val(L), Int(i), Int(j), Int(k), v.off_x, v.off_y, Val(Nz), Val(Sx), Val(Sy))] = convert(T, val)
    return v
end

function Adapt.adapt_structure(to, v::CheckedSlabScratchView{T, L, Nz, Sx, Sy}) where {T, L, Nz, Sx, Sy}
    dev = adapt(to, v.buf)
    olog = adapt(to, v.oob_log)
    return CheckedSlabScratchView{T, L, Nz, Sx, Sy, typeof(dev), typeof(olog)}(dev, olog, v.off_x, v.off_y)
end

function Adapt.adapt_structure(to, v::SlabScratchView{T, L, Nz, Sx, Sy}) where {T, L, Nz, Sx, Sy}
    dev = adapt(to, v.buf)
    return SlabScratchView{T, L, Nz, Sx, Sy, typeof(dev)}(dev, v.off_x, v.off_y)
end

struct SlabScratchPool
    slots :: Vector{SlabScratchSlot}
    field_to_slot :: Dict{Symbol, Int}
    total_bytes :: Int
end

"""
$(TYPEDEF)

Double-buffered `(bank_even, bank_odd)` scratch pool alternating banks between
consecutive slabs so adjacent slabs operate on disjoint scratch storage.
"""
struct PingPongSlabScratchPool
    banks :: NTuple{2, SlabScratchPool}
    total_bytes :: Int
end

PingPongSlabScratchPool(bank_even::SlabScratchPool, bank_odd::SlabScratchPool) =
    PingPongSlabScratchPool((bank_even, bank_odd), bank_even.total_bytes + bank_odd.total_bytes)

function make_ping_pong_scratch_pool(::Type{T}, Tx::Int, Ty::Int, Nz::Int,
                                      field_to_slot::Dict{Symbol, Int},
                                      slot_aprons::Vector{NTuple{4, Int}},
                                      slot_layouts::Vector{Symbol};
                                      backend = KernelAbstractions.CPU()) where {T}
    banks = ntuple(2) do _
        slots = SlabScratchSlot[
            make_scratch_slot(T, Tx, Ty, Nz, slot_aprons[s]; layout = slot_layouts[s], backend)
            for s in eachindex(slot_aprons)
        ]
        SlabScratchPool(slots, copy(field_to_slot), sum(s.nbytes for s in slots; init = 0))
    end
    return PingPongSlabScratchPool(banks[1], banks[2])
end

@inline slab_pool_bank(pool::PingPongSlabScratchPool, slab_index::Integer) = pool.banks[iseven(slab_index) ? 2 : 1]

struct ConcurrentSlabScratchPool
    pools :: Vector{SlabScratchPool}
    C_slab :: Int
    total_bytes :: Int
end

#####
##### Section 6 — Intra-slab SSA forwarding adapters and legal 4-phase DAG scheduler
#####

struct SlidingZWindow{T}
    k0 :: Int32
    v_cur :: T
    v_next :: T
end

@inline Base.eltype(::Type{SlidingZWindow{T}}) where {T} = T
@inline Base.eltype(::SlidingZWindow{T}) where {T} = T
@inline Base.getindex(w::SlidingZWindow{T}, i::Integer, j::Integer, k::Integer) where {T} = ifelse(Int(k) == Int(w.k0), w.v_cur, w.v_next)

struct LazyPointwiseView{F, Args <: Tuple, T} <: AbstractArray{T, 3}
    f :: F
    args :: Args
end

@inline LazyPointwiseView(::Type{T}, f::F, args::Args) where {T, F, Args <: Tuple} = LazyPointwiseView{F, Args, T}(f, args)
@inline Base.eltype(::Type{<:LazyPointwiseView{<:Any, <:Any, T}}) where {T} = T
@inline Base.getindex(v::LazyPointwiseView, i::Integer, j::Integer, k::Integer) = @inline v.f(Int(i), Int(j), Int(k), v.args...)
Adapt.adapt_structure(to, v::LazyPointwiseView{F, Args, T}) where {F, Args, T} = LazyPointwiseView(T, v.f, adapt(to, v.args))

struct DeadWriteSink{T} end
@inline Base.setindex!(s::DeadWriteSink, v, i::Integer, j::Integer, k::Integer) = s

@inline @generated function invoke_fused_producer(prod1, sub_ctx, ::Val{OutPos1}, slot1, args1::A1) where {OutPos1, A1 <: Tuple}
    n = fieldcount(A1) + 1
    ca = Any[]
    j = 1
    for p in 1:n
        if p == OutPos1
            push!(ca, :slot1)
        else
            push!(ca, :(args1[$j]))
            j += 1
        end
    end
    return quote
        Base.@_inline_meta
        @inline prod1(sub_ctx, $(ca...))
    end
end

struct SlabLazyColumnSlot{WT, OutPos, ProdF, Ctx, OutA, Args <: Tuple, T}
    prod_f :: ProdF
    ctx :: Ctx
    out :: OutA
    args :: Args
end

@inline SlabLazyColumnSlot{WT, OutPos, T}(prod_f::ProdF, ctx::Ctx, out::OutA, args::Args) where {WT, OutPos, T, ProdF, Ctx, OutA, Args <: Tuple} =
    SlabLazyColumnSlot{WT, OutPos, ProdF, Ctx, OutA, Args, T}(prod_f, ctx, out, args)

@static if isdefined(KernelAbstractions, :FusedContext) && isdefined(KernelAbstractions, :ForwardedSlot)
    @inline function Base.getindex(s::SlabLazyColumnSlot{WT, OutPos, ProdF, Ctx, OutA, Args, T},
                                   i::Integer, j::Integer, k::Integer) where {WT, OutPos, ProdF, Ctx, OutA, Args, T}
        fctx = KernelAbstractions.FusedContext(s.ctx, (Int(i), Int(j), Int(k)))
        slot = KernelAbstractions.ForwardedSlot{WT, OutA, T}(s.out, zero(T))
        invoke_fused_producer(s.prod_f, fctx, Val(OutPos), slot, s.args)
        return slot.val
    end
end

const LEGAL_PHASES = (:phase1_state_tke, :phase2_tendencies, :phase3_acoustics, :phase4_rk3_tridiag)

struct LegalDAGError <: Exception
    msg :: String
end
Base.showerror(io::IO, e::LegalDAGError) = print(io, "LegalDAGError: ", e.msg)

normalize_stencil(r::Int) = (r, r, r, r)
normalize_stencil(r::NTuple{2, Int}) = (r[1], r[1], r[2], r[2])
normalize_stencil(r::NTuple{4, Int}) = r

struct FusedSlabStage
    name :: Symbol
    phase :: Symbol
    kind :: Symbol
    workgroup :: Tuple
    n_original_kernels :: Int
    reads :: Vector{Pair{Symbol, NTuple{4, Int}}}
    writes :: Vector{Symbol}
    launch_fn :: Function
end

function FusedSlabStage(name::Symbol, phase::Symbol, kind::Symbol, workgroup::Tuple,
                        n_original_kernels::Int, reads::AbstractVector{<:Pair},
                        writes::AbstractVector{Symbol}, launch_fn::Function)
    phase in LEGAL_PHASES || throw(LegalDAGError("Unknown phase :$phase for stage :$name"))
    norm_reads = Pair{Symbol, NTuple{4, Int}}[p.first => normalize_stencil(p.second) for p in reads]
    return FusedSlabStage(name, phase, kind, workgroup, n_original_kernels, norm_reads, Vector{Symbol}(writes), launch_fn)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Verify that all stages in a slab plan belong to a single legal RK3 stage phase.
"""
function validate_legal_breeze_dag(stages::Vector{FusedSlabStage})
    isempty(stages) && throw(LegalDAGError("Stage list must be non-empty"))
    p0 = stages[1].phase
    for st in stages
        st.phase === p0 || throw(LegalDAGError("Stage :$(st.name) belongs to :$(st.phase), expected :$p0"))
    end
    return p0
end

function compute_stage_aprons(stages::Vector{FusedSlabStage})
    M = length(stages)
    stage_aprons = fill((0, 0, 0, 0), M)
    field_demand = Dict{Symbol, NTuple{4, Int}}()
    for m in M:-1:1
        st = stages[m]
        a = (0, 0, 0, 0)
        for w in st.writes
            if haskey(field_demand, w)
                d = field_demand[w]
                a = (max(a[1], d[1]), max(a[2], d[2]), max(a[3], d[3]), max(a[4], d[4]))
            end
        end
        stage_aprons[m] = a
        for (rfield, sten) in st.reads
            req = (a[1] + sten[1], a[2] + sten[2], a[3] + sten[3], a[4] + sten[4])
            if haskey(field_demand, rfield)
                prev = field_demand[rfield]
                field_demand[rfield] = (max(prev[1], req[1]), max(prev[2], req[2]),
                                        max(prev[3], req[3]), max(prev[4], req[4]))
            else
                field_demand[rfield] = req
            end
        end
    end
    return stage_aprons, field_demand
end

function compute_scratch_coloring(stages::Vector{FusedSlabStage}, scratch_names::Set{Symbol},
                                  stage_aprons::Vector{NTuple{4, Int}};
                                  scratch_layouts::Dict{Symbol, Symbol} = Dict{Symbol, Symbol}())
    M = length(stages)
    first_w = Dict{Symbol, Int}()
    last_r = Dict{Symbol, Int}()
    f_apron = Dict{Symbol, NTuple{4, Int}}()
    for m in 1:M
        st = stages[m]
        a = stage_aprons[m]
        for w in st.writes
            if w in scratch_names
                first_w[w] = min(get(first_w, w, m), m)
                prev = get(f_apron, w, (0, 0, 0, 0))
                f_apron[w] = (max(prev[1], a[1]), max(prev[2], a[2]), max(prev[3], a[3]), max(prev[4], a[4]))
            end
        end
        for (r, sten) in st.reads
            if r in scratch_names
                last_r[r] = max(get(last_r, r, m), m)
                req = (a[1] + sten[1], a[2] + sten[2], a[3] + sten[3], a[4] + sten[4])
                prev = get(f_apron, r, (0, 0, 0, 0))
                f_apron[r] = (max(prev[1], req[1]), max(prev[2], req[2]), max(prev[3], req[3]), max(prev[4], req[4]))
            end
        end
    end
    ordered = sort(collect(keys(first_w)); by = s -> (first_w[s], String(s)))
    field_to_slot = Dict{Symbol, Int}()
    slot_end = Int[]
    slot_aprons = NTuple{4, Int}[]
    slot_layouts = Symbol[]
    for f in ordered
        fw = first_w[f]
        lr = max(get(last_r, f, fw), fw)
        fa = f_apron[f]
        fl = get(scratch_layouts, f, :xyz)
        assigned = 0
        for s in eachindex(slot_end)
            if slot_layouts[s] === fl && slot_end[s] < fw
                assigned = s
                slot_end[s] = lr
                sa = slot_aprons[s]
                slot_aprons[s] = (max(sa[1], fa[1]), max(sa[2], fa[2]), max(sa[3], fa[3]), max(sa[4], fa[4]))
                break
            end
        end
        if assigned == 0
            push!(slot_end, lr)
            push!(slot_aprons, fa)
            push!(slot_layouts, fl)
            assigned = length(slot_end)
        end
        field_to_slot[f] = assigned
    end
    return field_to_slot, slot_aprons, slot_layouts
end

@inline function morton_key(x::Int, y::Int)
    res = 0
    for b in 0:15
        res |= ((x >> b) & 1) << (2b)
        res |= ((y >> b) & 1) << (2b + 1)
    end
    return res
end

function slab_coordinates(Nx::Int, Ny::Int, Tx::Int, Ty::Int; order::Symbol = :morton)
    nbx = cld(Nx, Tx)
    nby = cld(Ny, Ty)
    tiles = [(tx, ty) for ty in 0:(nby - 1) for tx in 0:(nbx - 1)]
    order === :morton && sort!(tiles; by = t -> morton_key(t[1], t[2]))
    slabs = NTuple{4, Int}[]
    for (tx, ty) in tiles
        i0 = tx * Tx + 1
        j0 = ty * Ty + 1
        push!(slabs, (i0, j0, min(i0 + Tx - 1, Nx), min(j0 + Ty - 1, Ny)))
    end
    return slabs
end

@inline slab_tile_xy(s::NTuple{4, Int}, Tx::Int, Ty::Int) = ((s[1] - 1) ÷ Tx, (s[2] - 1) ÷ Ty)

@inline function slabs_non_adjacent(s1::NTuple{4, Int}, s2::NTuple{4, Int}, Tx::Int, Ty::Int, nbx::Int, nby::Int)
    x1, y1 = slab_tile_xy(s1, Tx, Ty)
    x2, y2 = slab_tile_xy(s2, Tx, Ty)
    dx = min(abs(x1 - x2), nbx - abs(x1 - x2))
    dy = min(abs(y1 - y2), nby - abs(y1 - y2))
    return max(dx, dy) >= 2
end

function concurrent_slab_batches(Nx::Int, Ny::Int, Tx::Int, Ty::Int; C_slab::Int = 1, order::Symbol = :morton)
    slabs = slab_coordinates(Nx, Ny, Tx, Ty; order)
    C_slab <= 1 && return [[s] for s in slabs]
    used = falses(length(slabs))
    batches = Vector{Vector{NTuple{4, Int}}}()
    nbx = cld(Nx, Tx)
    nby = cld(Ny, Ty)
    for i in eachindex(slabs)
        used[i] && continue
        used[i] = true
        batch = NTuple{4, Int}[slabs[i]]
        partner = 0
        for j in (i + 1):length(slabs)
            if !used[j] && slabs_non_adjacent(slabs[i], slabs[j], Tx, Ty, nbx, nby)
                partner = j
                break
            end
        end
        if partner == 0
            for j in (i + 1):length(slabs)
                if !used[j]
                    partner = j
                    break
                end
            end
        end
        if partner != 0
            used[partner] = true
            push!(batch, slabs[partner])
        end
        push!(batches, batch)
    end
    return batches
end

struct LegalSlabPlan
    phase :: Symbol
    Nx :: Int
    Ny :: Int
    Nz :: Int
    Tx :: Int
    Ty :: Int
    C_slab :: Int
    stages :: Vector{FusedSlabStage}
    stage_aprons :: Vector{NTuple{4, Int}}
    batches :: Vector{Vector{NTuple{4, Int}}}
    global_env :: Dict{Symbol, Any}
    concurrent_pool :: ConcurrentSlabScratchPool
    backend :: Any
    checked_scratch :: Bool
    oob_log :: Vector{Int32}
    n_original_kernels_per_slab :: Int
    n_fused_kernels_per_slab :: Int
    total_graph_nodes :: Int
end

function build_legal_plan(stages::Vector{FusedSlabStage},
                          global_env::Dict{Symbol, Any},
                          scratch_names::Set{Symbol};
                          Nx::Int, Ny::Int, Nz::Int,
                          Tx::Int = 128, Ty::Int = 64,
                          C_slab::Int = 1, order::Symbol = :morton,
                          scratch_layouts::Dict{Symbol, Symbol} = Dict{Symbol, Symbol}(),
                          scratch_eltype::Type = Float32,
                          checked_scratch::Bool = false,
                          backend = KernelAbstractions.CPU())
    phase = validate_legal_breeze_dag(stages)
    stage_aprons, _ = compute_stage_aprons(stages)
    field_to_slot, slot_aprons, slot_layouts = compute_scratch_coloring(
        stages, scratch_names, stage_aprons; scratch_layouts
    )
    batches = concurrent_slab_batches(Nx, Ny, Tx, Ty; C_slab, order)
    pools = SlabScratchPool[]
    for _ in 1:C_slab
        slots = SlabScratchSlot[
            make_scratch_slot(scratch_eltype, Tx, Ty, Nz, slot_aprons[s]; layout = slot_layouts[s], backend)
            for s in eachindex(slot_aprons)
        ]
        push!(pools, SlabScratchPool(slots, field_to_slot, sum(s.nbytes for s in slots; init = 0)))
    end
    cpool = ConcurrentSlabScratchPool(pools, C_slab, sum(p.total_bytes for p in pools; init = 0))
    n_orig = sum(st.n_original_kernels for st in stages)
    n_fused = length(stages)
    n_slabs = sum(length(b) for b in batches)
    return LegalSlabPlan(phase, Nx, Ny, Nz, Tx, Ty, C_slab, stages, stage_aprons,
                         batches, global_env, cpool, backend, checked_scratch, zeros(Int32, 4),
                         n_orig, n_fused, n_slabs * n_fused)
end

function execute_legal_plan!(plan::LegalSlabPlan)
    fill!(plan.oob_log, Int32(0))
    envs = [copy(plan.global_env) for _ in 1:plan.C_slab]
    for batch in plan.batches
        for (branch_idx, (i0, j0, i1, j1)) in enumerate(batch)
            env = envs[branch_idx]
            pool = plan.concurrent_pool.pools[branch_idx]
            for (fname, slot_id) in pool.field_to_slot
                env[fname] = plan.checked_scratch ?
                    bind_slab_checked(pool.slots[slot_id], i0, j0, plan.oob_log) :
                    bind_slab(pool.slots[slot_id], i0, j0)
            end
            for (m, st) in enumerate(plan.stages)
                ax_lo, ax_hi, ay_lo, ay_hi = plan.stage_aprons[m]
                st.launch_fn(plan.backend, env, i0 - ax_lo, i1 + ax_hi, j0 - ay_lo, j1 + ay_hi, plan.Nz)
            end
        end
    end
    slab_sync_backend!(plan.backend)
    return nothing
end

#####
##### Section 7 — Cooperative slab table, barrier descriptors, and occupancy helper
#####

struct SlabCoordTableDev{AS}
    ptr :: LLVMPtr{NTuple{4, Int32}, AS}
    n_slabs :: Int32
end

@inline load_slab_box(tbl::SlabCoordTableDev, s::Int32) = Base.unsafe_load(tbl.ptr, Int(s), Val(16))

struct SlabAtomicBarrierDev{AS}
    ptr :: LLVMPtr{UInt32, AS}
end

function ptx_nanosleep end
function slab_grid_sync! end
function slab_atomic_barrier_sync! end

function coop_max_active_blocks(regs::Int, threads_per_block::Int, n_sms::Int; smem_bytes::Int = 0)
    warps_per_cta = cld(threads_per_block, 32)
    regs_per_warp = cld(max(regs, 1) * 32, 256) * 256
    max_warps_reg = min(64, 65536 ÷ regs_per_warp)
    max_blocks_reg = max(0, max_warps_reg ÷ warps_per_cta)
    max_blocks_smem = smem_bytes == 0 ? 32 : (228 * 1024) ÷ smem_bytes
    max_blocks_sm = min(32, max_blocks_reg, max_blocks_smem)
    active_warps = max_blocks_sm * warps_per_cta
    return (
        max_blocks_per_sm = max_blocks_sm,
        max_coop_blocks = max_blocks_sm * n_sms,
        warps_per_sm = active_warps,
        occ_pct = 100 * active_warps / 64,
    )
end

struct OfflineAlignedStub{T, Nx, Ny, Nz, H, SX, PadHead, IsPeriodic}
    id :: UInt
end
Base.eltype(::Type{<:OfflineAlignedStub{T}}) where {T} = T
Base.eltype(::OfflineAlignedStub{T}) where {T} = T

struct OfflineColBlkStub{T, Nx, Ny, Nz, NBX, IsPeriodic}
    id :: UInt
end
OfflineColBlkStub{T, Nx, Ny, Nz, NBX}(id::UInt) where {T, Nx, Ny, Nz, NBX} = OfflineColBlkStub{T, Nx, Ny, Nz, NBX, true}(id)
Base.eltype(::Type{<:OfflineColBlkStub{T}}) where {T} = T
Base.eltype(::OfflineColBlkStub{T}) where {T} = T

struct OfflineAoS2Stub{T, Nx, Ny, Nz, NBX}
    id :: UInt
end
Base.eltype(::Type{<:OfflineAoS2Stub{T}}) where {T} = NTuple{2, T}
Base.eltype(::OfflineAoS2Stub{T}) where {T} = NTuple{2, T}

struct OfflineScratchStub{T, Layout, Nz, Sx, Sy}
    id :: UInt
end
Base.eltype(::Type{<:OfflineScratchStub{T}}) where {T} = T
Base.eltype(::OfflineScratchStub{T}) where {T} = T

struct OfflineSlabTableStub end
struct OfflineBarrierStub end

to_device_type(::OfflineAlignedStub{T, Nx, Ny, Nz, H, SX, PadHead, Per}) where {T, Nx, Ny, Nz, H, SX, PadHead, Per} =
    AlignedGlobalField3DDev{T, Nx, Ny, Nz, H, SX, PadHead, Per, GLOBAL_ADDRESS_SPACE}
to_device_type(::OfflineColBlkStub{T, Nx, Ny, Nz, NBX, Per}) where {T, Nx, Ny, Nz, NBX, Per} = ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, Per, GLOBAL_ADDRESS_SPACE}
to_device_type(::OfflineAoS2Stub{T, Nx, Ny, Nz, NBX}) where {T, Nx, Ny, Nz, NBX} = AoS2ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, GLOBAL_ADDRESS_SPACE}
to_device_type(::OfflineScratchStub{T, L, Nz, Sx, Sy}) where {T, L, Nz, Sx, Sy} = SlabScratchViewDev{T, L, Nz, Sx, Sy, GLOBAL_ADDRESS_SPACE}
to_device_type(::OfflineSlabTableStub) = SlabCoordTableDev{GLOBAL_ADDRESS_SPACE}
to_device_type(::OfflineBarrierStub) = SlabAtomicBarrierDev{GLOBAL_ADDRESS_SPACE}
to_device_type(t::Tuple) = Tuple{map(to_device_type, t)...}
to_device_type(x) = typeof(x)

#####
##### Section 8 — Acoustic slab eligibility gates, L2 auto-gate, and Selective Graph execution
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `true` when the opt-in temporal acoustic slab scheduler is enabled via
`ENV["BREEZE_ACOUSTIC_SLAB"] == "1"` or an explicit `use_acoustic_slab!` override.
"""
function use_acoustic_slab()
    override = ACOUSTIC_SLAB_OVERRIDE[]
    override !== nothing && return override
    return haskey(ENV, "BREEZE_ACOUSTIC_SLAB") && ENV["BREEZE_ACOUSTIC_SLAB"] == "1"
end

use_acoustic_slab!(enabled::Union{Nothing, Bool}) = (ACOUSTIC_SLAB_OVERRIDE[] = enabled)

acoustic_slab_l2_bytes!(bytes::Integer) = (ACOUSTIC_SLAB_L2_BYTES_OVERRIDE[] = Int(bytes))

function device_l2_cache_bytes(::CPU)
    override = ACOUSTIC_SLAB_L2_BYTES_OVERRIDE[]
    return override > 0 ? override : DEFAULT_CPU_L2_CACHE_BYTES
end

function device_l2_cache_bytes(::Any)
    override = ACOUSTIC_SLAB_L2_BYTES_OVERRIDE[]
    return override > 0 ? override : 0
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Auto-gate predicate for L2 temporal slab tiling: returns `true` only when a single
3D field footprint exceeds twice the device L2 cache capacity (`field_mb / l2_mb >= 2.0`).
"""
@inline acoustic_slab_l2_gate(field_mb::Real, l2_mb::Real) = l2_mb > 0 && field_mb >= ACOUSTIC_SLAB_MIN_FIELD_TO_L2_RATIO * l2_mb

@inline function field_storage_bytes(field)
    parent_array = parent(field)
    return length(parent_array) * Base.aligned_sizeof(eltype(parent_array))
end

function acoustic_slab_eligible(Nτ::Integer, model, substepper)
    use_acoustic_slab() || return false
    Nτ >= 2 || return false

    grid = model.grid
    arch = architecture(grid)
    arch isa Union{CPU, GPU} || return false
    grid isa MultiRegionGrids && return false
    grid isa MutableGridOfSomeKind && return false
    grid isa ImmersedBoundaryGrid && return false
    (grid isa RectilinearGrid || grid isa LatitudeLongitudeGrid) || return false

    model.dynamics isa HeightCompressibleDynamics || return false
    horizontal_substep_form(model.timestepper) isa ForwardBackwardSubsteps || return false
    substepper.damping isa Union{NoDivergenceDamping, ThermalDivergenceDamping} || return false

    TX, TY, TZ = topology(grid)
    (TX === Periodic || TX === Bounded) || return false
    (TY === Periodic || TY === Bounded) || return false
    TZ === Bounded || return false
    has_open_sides(model.momentum.ρu, model.momentum.ρv) && return false

    Nx, Ny, _ = size(grid)
    (Nx >= 4 && Ny >= 4) || return false

    field_bytes = field_storage_bytes(substepper.density_perturbation)
    l2_bytes = device_l2_cache_bytes(arch)
    return acoustic_slab_l2_gate(field_bytes, l2_bytes)
end

function acoustic_slab_chunk_schedule(Nτ::Int)
    Nτ <= 3 && return Int[Nτ]
    chunks = Int[]
    remaining = Nτ
    while remaining > 4
        push!(chunks, 3)
        remaining -= 3
    end
    if remaining == 4
        push!(chunks, 2, 2)
    elseif remaining > 0
        push!(chunks, remaining)
    end
    return chunks
end

function acoustic_slab_scratch_bytes(::Type{Tsub}, ::Type{FT}, Tx::Int, Ty::Int, Nz::Int) where {Tsub, FT}
    sx_xyz = cld(8 + Tx + 3, 8) * 8
    sy_uv = 2 + Ty + 3
    sy_c = 2 + Ty + 2
    nbx_w = cld(32 + Tx + 2, 32)
    uv_bytes = 2 * sx_xyz * sy_uv * Nz * sizeof(Tsub)
    center_bytes = 5 * sx_xyz * sy_c * Nz * sizeof(Tsub)
    w_bytes = 32 * (Nz + 1) * nbx_w * sy_c * sizeof(FT)
    return uv_bytes + center_bytes + w_bytes
end

function choose_acoustic_slab_tile(Nx::Int, Ny::Int, Nz::Int, ::Type{Tsub}, ::Type{FT}, l2_bytes::Int) where {Tsub, FT}
    for (cx, cy) in ((128, 128), (128, 64), (96, 64), (64, 64), (64, 32), (32, 32), (16, 16), (8, 8))
        Tx = min(Nx, cx)
        Ty = min(Ny, cy)
        scratch_bytes = acoustic_slab_scratch_bytes(Tsub, FT, Tx, Ty, Nz)
        if l2_bytes <= 0 || 20 * scratch_bytes <= 13 * l2_bytes
            return Tx, Ty
        end
    end
    return min(Nx, 8), min(Ny, 8)
end

struct AcousticSlabWorkspace{SU, SC, SW, CF, UF, VF, WF, SA}
    Tx :: Int
    Ty :: Int
    slabs :: Vector{NTuple{4, Int}}
    ρu_slot :: SU
    ρv_slot :: SU
    ρ_slot :: SC
    ρθ_slot :: SC
    ρθ_prev_slot :: SC
    ρ★_slot :: SC
    ρθ★_slot :: SC
    ρw_slot :: SW
    staging_ρ :: CF
    staging_ρθ :: CF
    staging_ρθ_prev :: CF
    staging_ρu :: UF
    staging_ρv :: VF
    staging_ρw :: WF
    scratch_arena :: SA
end

const ACOUSTIC_SLAB_WORKSPACES_LOCK = ReentrantLock()
const ACOUSTIC_SLAB_WORKSPACES = Dict{UInt, Vector{Tuple{WeakRef, AcousticSlabWorkspace}}}()

function slab_workspace_key(substepper)
    storage = substepper.density_perturbation
    while !ismutable(storage)
        next_storage = parent(storage)
        next_storage === storage && break
        storage = next_storage
    end
    return storage
end

@inline align_arena_offset(offset::Int, align_elems::Int) = cld(offset, align_elems) * align_elems

function build_acoustic_slab_workspace(grid, substepper; Tx::Int = 0, Ty::Int = 0)
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    FT = eltype(grid)
    Tsub = eltype(substepper.density_perturbation)
    l2_bytes = device_l2_cache_bytes(arch)
    chosen_Tx, chosen_Ty = (Tx > 0 && Ty > 0) ? (min(Nx, Tx), min(Ny, Ty)) :
                           choose_acoustic_slab_tile(Nx, Ny, Nz, Tsub, FT, l2_bytes)

    slabs = slab_coordinates(Nx, Ny, chosen_Tx, chosen_Ty; order = :morton)
    uv_apron = (2, 3, 2, 3)
    c_apron = (2, 2, 2, 2)
    geom_uv = scratch_slot_geometry(chosen_Tx, chosen_Ty, Nz, uv_apron, :xyz)
    geom_c = scratch_slot_geometry(chosen_Tx, chosen_Ty, Nz, c_apron, :xyz)
    geom_w = scratch_slot_geometry(chosen_Tx, chosen_Ty, Nz + 1, c_apron, :col32z)

    align_elems = max(128, cld(512, Base.aligned_sizeof(Tsub)))
    off_ρu = 0
    off_ρv = align_arena_offset(off_ρu + geom_uv.len, align_elems)
    off_ρ = align_arena_offset(off_ρv + geom_uv.len, align_elems)
    off_ρθ = align_arena_offset(off_ρ + geom_c.len, align_elems)
    off_ρθ_prev = align_arena_offset(off_ρθ + geom_c.len, align_elems)
    off_ρ★ = align_arena_offset(off_ρθ_prev + geom_c.len, align_elems)
    off_ρθ★ = align_arena_offset(off_ρ★ + geom_c.len, align_elems)
    arena_end_sub = off_ρθ★ + geom_c.len

    if Tsub === FT
        off_ρw = align_arena_offset(arena_end_sub, align_elems)
        scratch_arena = slab_zero_vector(arch, FT, off_ρw + geom_w.len)
        ρw_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρw + 1):(off_ρw + geom_w.len)), FT, Nz + 1, c_apron, :col32z, geom_w)
    else
        scratch_arena = slab_zero_vector(arch, Tsub, arena_end_sub)
        ρw_slot = make_scratch_slot(FT, chosen_Tx, chosen_Ty, Nz + 1, c_apron; layout = :col32z, backend = arch)
    end

    ρu_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρu + 1):(off_ρu + geom_uv.len)), Tsub, Nz, uv_apron, :xyz, geom_uv)
    ρv_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρv + 1):(off_ρv + geom_uv.len)), Tsub, Nz, uv_apron, :xyz, geom_uv)
    ρ_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρ + 1):(off_ρ + geom_c.len)), Tsub, Nz, c_apron, :xyz, geom_c)
    ρθ_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρθ + 1):(off_ρθ + geom_c.len)), Tsub, Nz, c_apron, :xyz, geom_c)
    ρθ_prev_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρθ_prev + 1):(off_ρθ_prev + geom_c.len)), Tsub, Nz, c_apron, :xyz, geom_c)
    ρ★_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρ★ + 1):(off_ρ★ + geom_c.len)), Tsub, Nz, c_apron, :xyz, geom_c)
    ρθ★_slot = make_scratch_slot_from_buffer(view(scratch_arena, (off_ρθ★ + 1):(off_ρθ★ + geom_c.len)), Tsub, Nz, c_apron, :xyz, geom_c)

    staging_ρ = CenterField(grid, Tsub)
    staging_ρθ = CenterField(grid, Tsub)
    staging_ρθ_prev = CenterField(grid, Tsub)
    staging_ρu = XFaceField(grid, Tsub)
    staging_ρv = YFaceField(grid, Tsub)
    staging_ρw = ZFaceField(grid)

    return AcousticSlabWorkspace(chosen_Tx, chosen_Ty, slabs,
                                 ρu_slot, ρv_slot, ρ_slot, ρθ_slot, ρθ_prev_slot, ρ★_slot, ρθ★_slot, ρw_slot,
                                 staging_ρ, staging_ρθ, staging_ρθ_prev, staging_ρu, staging_ρv, staging_ρw,
                                 scratch_arena)
end

function get_acoustic_slab_workspace(grid, substepper)
    key = slab_workspace_key(substepper)
    oid = objectid(key)
    return lock(ACOUSTIC_SLAB_WORKSPACES_LOCK) do
        bucket = get(ACOUSTIC_SLAB_WORKSPACES, oid, nothing)
        if bucket !== nothing
            for (ref, ws) in bucket
                ref.value === key && return ws
            end
            filter!(entry -> entry[1].value !== nothing, bucket)
        else
            bucket = Tuple{WeakRef, AcousticSlabWorkspace}[]
            ACOUSTIC_SLAB_WORKSPACES[oid] = bucket
        end
        ws = build_acoustic_slab_workspace(grid, substepper)
        push!(bucket, (WeakRef(key), ws))
        return ws
    end
end

function set_acoustic_slab_workspace!(substepper, workspace::AcousticSlabWorkspace)
    key = slab_workspace_key(substepper)
    oid = objectid(key)
    return lock(ACOUSTIC_SLAB_WORKSPACES_LOCK) do
        bucket = get!(ACOUSTIC_SLAB_WORKSPACES, oid) do
            Tuple{WeakRef, AcousticSlabWorkspace}[]
        end
        filter!(entry -> entry[1].value !== nothing && entry[1].value !== key, bucket)
        push!(bucket, (WeakRef(key), workspace))
        return workspace
    end
end

#####
##### Section 9 — Slab acoustic kernels (single-binary dynamic offset, reusing Breeze physics)
#####

@inline function slab_launch_kernel!(arch, grid, ndrange::NTuple{N, Int}, kernel!::F, args...) where {N, F}
    dev = kernel_backend(arch, grid, kernel!)
    workgroup = slab_workgroup(arch, ndrange)
    loop! = kernel!(dev, workgroup)
    converted = convert_to_device(arch, args)
    GC.@preserve args loop!(converted...; ndrange)
    return nothing
end

@inline slab_workgroup(::CPU, ndrange::NTuple{2, Int}) = (min(ndrange[1], 16), min(ndrange[2], 16))
@inline slab_workgroup(::CPU, ndrange::NTuple{3, Int}) = (min(ndrange[1], 16), min(ndrange[2], 16), 1)
@inline slab_workgroup(::GPU, ::NTuple{2, Int}) = (32, 4)
@inline slab_workgroup(::GPU, ::NTuple{3, Int}) = (32, 4, 1)

@inline function commit_slab_horizontal_momentum!(::Nothing, ::Nothing, i, j, k, ρu_val, ρv_val,
                                                  u_valid, v_valid, ci0, ci1, cj0, cj1, Nx, Ny, east_wall, north_wall)
    return nothing
end

@inline function commit_slab_horizontal_momentum!(ρu′_out, ρv′_out, i, j, k, ρu_val, ρv_val,
                                                  u_valid, v_valid, ci0, ci1, cj0, cj1, Nx, Ny, east_wall, north_wall)
    u_ci1 = ifelse(east_wall & (ci1 == Nx), Nx + 1, ci1)
    v_cj1 = ifelse(north_wall & (cj1 == Ny), Ny + 1, cj1)
    @inbounds begin
        if u_valid & (i >= ci0) & (i <= u_ci1) & (j >= cj0) & (j <= cj1)
            ρu′_out[i, j, k] = ρu_val
        end
        if v_valid & (i >= ci0) & (i <= ci1) & (j >= cj0) & (j <= v_cj1)
            ρv′_out[i, j, k] = ρv_val
        end
    end
    return nothing
end

@kernel function _slab_explicit_horizontal_step!(ρu′_s, ρv′_s, ρu′_out, ρv′_out, ρu′_in, ρv′_in,
                                                 grid::WrappedSlabGrid{FT, TX, TY}, dynamics, Δτᵐ,
                                                 ρθ′, Cᴸ, Gⁿρu, Gⁿρv, il::Int32, jl::Int32,
                                                 ci0::Int32, ci1::Int32, cj0::Int32, cj1::Int32) where {FT, TX, TY}
    i_loc, j_loc, k = @index(Global, NTuple)
    i = Int(il) + i_loc - 1
    j = Int(jl) + j_loc - 1
    Nx = grid.Nx
    Ny = grid.Ny
    west_wall, east_wall = closed_sides(TX)
    south_wall, north_wall = closed_sides(TY)

    u_valid = (!south_wall & !north_wall) | (j <= Ny)
    v_valid = (!west_wall & !east_wall) | (i <= Nx)
    u_on_wall = (west_wall & (i == 1)) | (east_wall & (i == Nx + 1))
    v_on_wall = (south_wall & (j == 1)) | (north_wall & (j == Ny + 1))

    Φu = eltype(ρu′_s)
    Φv = eltype(ρv′_s)
    ρu_new = zero(Φu)
    ρv_new = zero(Φv)

    @inbounds begin
        if u_valid
            if !u_on_wall
                qᵈˣ = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics)
                ∂x_p = AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics) +
                       ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)
                ρu_new = convert(Φu, ρu′_in[i, j, k] + Δτᵐ * (Gⁿρu[i, j, k] - qᵈˣ * ∂x_p))
            end
            ρu′_s[i, j, k] = ρu_new
        end

        if v_valid
            if !v_on_wall
                qᵈʸ = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics)
                ∂y_p = AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics) +
                       ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)
                ρv_new = convert(Φv, ρv′_in[i, j, k] + Δτᵐ * (Gⁿρv[i, j, k] - qᵈʸ * ∂y_p))
            end
            ρv′_s[i, j, k] = ρv_new
        end
    end

    commit_slab_horizontal_momentum!(ρu′_out, ρv′_out, i, j, k, ρu_new, ρv_new,
                                     u_valid, v_valid, ci0, ci1, cj0, cj1, Nx, Ny, east_wall, north_wall)
end

@kernel function _slab_damped_explicit_horizontal_step!(ρu′_s, ρv′_s, ρu′_out, ρv′_out, ρu′_in, ρv′_in,
                                                        grid::WrappedSlabGrid{FT, TX, TY}, dynamics, Δτ, Δτᵐ,
                                                        ρθ′, Cᴸ, Gⁿρu, Gⁿρv, ρθ′ˢ⁻, θᴸ, x_damping_scale, y_damping_scale,
                                                        il::Int32, jl::Int32,
                                                        ci0::Int32, ci1::Int32, cj0::Int32, cj1::Int32) where {FT, TX, TY}
    i_loc, j_loc, k = @index(Global, NTuple)
    i = Int(il) + i_loc - 1
    j = Int(jl) + j_loc - 1
    Nx = grid.Nx
    Ny = grid.Ny
    west_wall, east_wall = closed_sides(TX)
    south_wall, north_wall = closed_sides(TY)

    u_valid = (!south_wall & !north_wall) | (j <= Ny)
    v_valid = (!west_wall & !east_wall) | (i <= Nx)
    u_on_wall = (west_wall & (i == 1)) | (east_wall & (i == Nx + 1))
    v_on_wall = (south_wall & (j == 1)) | (north_wall & (j == Ny + 1))

    Φu = eltype(ρu′_s)
    Φv = eltype(ρv′_s)
    ρu_new = zero(Φu)
    ρv_new = zero(Φv)

    @inbounds begin
        if u_valid
            if !u_on_wall
                qᵈˣ = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics)
                ∂x_p = AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics) +
                       ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)
                ρu′ᵈ = ρu′_in[i, j, k] - x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
                ρu_new = convert(Φu, ρu′ᵈ + Δτᵐ * (Gⁿρu[i, j, k] - qᵈˣ * ∂x_p))
            end
            ρu′_s[i, j, k] = ρu_new
        end

        if v_valid
            if !v_on_wall
                qᵈʸ = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics)
                ∂y_p = AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics) +
                       ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)
                ρv′ᵈ = ρv′_in[i, j, k] - y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)
                ρv_new = convert(Φv, ρv′ᵈ + Δτᵐ * (Gⁿρv[i, j, k] - qᵈʸ * ∂y_p))
            end
            ρv′_s[i, j, k] = ρv_new
        end
    end

    commit_slab_horizontal_momentum!(ρu′_out, ρv′_out, i, j, k, ρu_new, ρv_new,
                                     u_valid, v_valid, ci0, ci1, cj0, cj1, Nx, Ny, east_wall, north_wall)
end

@kernel function _slab_build_predictors!(ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄, ρ′, ρθ′, ρw′, ρu′, ρv′,
                                         grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep, il::Int32, jl::Int32)
    i_loc, j_loc, k = @index(Global, NTuple)
    i = Int(il) + i_loc - 1
    j = Int(jl) + j_loc - 1

    @inbounds begin
        ρθ′ˢ⁻[i, j, k] = ρθ′[i, j, k]
        ρ★, ρθ★ = compute_predictors(i, j, k, ρ′, ρθ′, ρw′, ρu′, ρv′,
                                     grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ)
        ρ′★[i, j, k] = ρ★
        ρθ′★[i, j, k] = ρθ★
        accumulate_substep!(ū, i, j, k, ρu′[i, j, k], first_substep)
        accumulate_substep!(v̄, i, j, k, ρv′[i, j, k], first_substep)
    end
end

@kernel function _slab_build_and_solve_implicit_advection_predictors!(ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄,
                                                                      ρ′, ρθ′, ρw′, ρu′, ρv′,
                                                                      a, β, t,
                                                                      grid, Δτ, δτˢ⁻,
                                                                      Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep,
                                                                      il::Int32, jl::Int32)
    i_loc, j_loc = @index(Global, NTuple)
    i = Int(il) + i_loc - 1
    j = Int(jl) + j_loc - 1
    Nz = size(grid, 3)
    Φ = eltype(ρθ′★)

    @inbounds begin
        ρθ★, θρ★ = predictor_perturbation_rhs!(i, j, 1, ρ′★, ρθ′ˢ⁻, ū, v̄,
                                               ρ′, ρθ′, ρw′, ρu′, ρv′,
                                               grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)
        f¹ = convert(Φ, convert(Φ, ρθ★) - θρ★)
        ϕ⁻ = convert(Φ, f¹ / β[i, j, 1])

        if Nz == 1
            ρθ′★[i, j, 1] = ϕ⁻ + θρ★
        else
            ρθ′★[i, j, 1] = ϕ⁻

            for k = 2:Nz
                ρθ★, θρ★ = predictor_perturbation_rhs!(i, j, k, ρ′★, ρθ′ˢ⁻, ū, v̄,
                                                       ρ′, ρθ′, ρw′, ρu′, ρv′,
                                                       grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)
                fᵏ = convert(Φ, convert(Φ, ρθ★) - θρ★)
                aᵏ⁻¹ = a[i, j, k - 1]
                βᵏ = β[i, j, k]
                definitely_diagonally_dominant = abs(βᵏ) > 10 * eps(Φ)
                ϕ★ = (fᵏ - masked_multiply(aᵏ⁻¹, ϕ⁻)) / βᵏ
                ϕ⁻ = convert(Φ, ifelse(definitely_diagonally_dominant, ϕ★, fᵏ))
                k < Nz && (ρθ′★[i, j, k] = ϕ⁻)
            end

            ϕ⁺ = ϕ⁻
            ρθ′★[i, j, Nz] = ϕ⁺ + θρ★
            for k = Nz-1:-1:1
                ϕ⁺ = convert(Φ, ρθ′★[i, j, k] - masked_multiply(t[i, j, k + 1], ϕ⁺))
                ρθ′★[i, j, k] = ϕ⁺ + θᴸ[i, j, k] * ρ′★[i, j, k]
            end
        end
    end
end

@kernel function _slab_solve_vertical_momentum_and_recover!(ρ′_out, ρθ′_out, ρw′_out, w̄,
                                                            ρ′_in, ρθ′_in, ρw′_in,
                                                            ρ′★, ρθ′★, a, β, t,
                                                            grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
                                                            θᴸ, Cᴸ, g, dˢ⁻,
                                                            fw, Gˢρw, sponge, first_substep,
                                                            il::Int32, jl::Int32)
    i_loc, j_loc = @index(Global, NTuple)
    i = Int(il) + i_loc - 1
    j = Int(jl) + j_loc - 1
    Nz = size(grid, 3)
    FT = eltype(grid)
    Φ = eltype(ρw′_out)

    @inbounds begin
        ρw⁻ = ρw′_in[i, j, 1]
        ϕ⁻ = zero(Φ)
        ρw′_out[i, j, 1] = ϕ⁻

        if Nz >= 2
            ρw⁰ = ρw′_in[i, j, 2]
            C⁻ = Cᴸ[i, j, 1]
            p′★⁻ = C⁻ * ρθ′★[i, j, 1]
            p′⁻ = C⁻ * ρθ′_in[i, j, 1]
            ρ′★⁻ = ρ′★[i, j, 1]
            ρ′⁻ = ρ′_in[i, j, 1]

            for k = 2:Nz
                ρw⁺ = (dˢ⁻ != 0 || k < Nz) ? ρw′_in[i, j, k + 1] : zero(Φ)

                Gρwᵖ, Gρwᵇ, p′★⁻, p′⁻, ρ′★⁻, ρ′⁻ =
                    vertical_pressure_and_buoyancy_rhs(i, j, k, grid, dynamics,
                                                       ρ′★, ρθ′★, ρ′_in, ρθ′_in, Cᴸ, g, δτᵐ⁺, δτˢ⁻,
                                                       p′★⁻, p′⁻, ρ′★⁻, ρ′⁻, FT)

                Gρwᵈ = vertical_damping_rhs(i, j, k, grid, dˢ⁻, ρw⁻, ρw⁰, ρw⁺)
                Gρwˢ = sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw⁰)

                rhs = ρw⁰ + Δτ * fw * Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ

                aᵏ⁻¹ = a[i, j, k - 1]
                βᵏ = β[i, j, k]
                definitely_diagonally_dominant = abs(βᵏ) > 10 * eps(Φ)
                ϕ★ = (rhs - masked_multiply(aᵏ⁻¹, ϕ⁻)) / βᵏ
                ϕ⁻ = convert(Φ, ifelse(definitely_diagonally_dominant, ϕ★, rhs))
                ρw′_out[i, j, k] = ϕ⁻

                ρw⁻ = ρw⁰
                ρw⁰ = ρw⁺
            end
        end

        ϕ⁺ = ρw′_in[i, j, Nz + 1]
        ρw′_out[i, j, Nz + 1] = ϕ⁺
        θₖ = θᴸ[i, j, Nz]
        θF⁺ = ℑbzᵃᵃᶠ_from_neighbors(i, j, Nz + 1, grid, θᴸ[i, j, Nz + 1], θₖ) * ϕ⁺

        if Nz == 1
            accumulate_substep!(w̄, i, j, 1, ϕ⁻, first_substep)
            θFₖ = ℑbzᵃᵃᶠ_from_neighbors(i, j, 1, grid, θₖ, θᴸ[i, j, 0]) * ϕ⁻
            Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, 1, grid)
            ρ′_out[i, j, 1] = ρ′★[i, j, 1] - δτᵐ⁺ * ((ϕ⁺ - ϕ⁻) * Δz⁻¹)
            ρθ′_out[i, j, 1] = ρθ′★[i, j, 1] - δτᵐ⁺ * ((θF⁺ - θFₖ) * Δz⁻¹)
        else
            accumulate_substep!(w̄, i, j, Nz, ϕ⁻, first_substep)
            θ⁻ = θᴸ[i, j, Nz - 1]
            θFₖ = ℑbzᵃᵃᶠ_from_neighbors(i, j, Nz, grid, θₖ, θ⁻) * ϕ⁻
            Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, Nz, grid)
            ρ′_out[i, j, Nz] = ρ′★[i, j, Nz] - δτᵐ⁺ * ((ϕ⁺ - ϕ⁻) * Δz⁻¹)
            ρθ′_out[i, j, Nz] = ρθ′★[i, j, Nz] - δτᵐ⁺ * ((θF⁺ - θFₖ) * Δz⁻¹)

            ϕ⁺ = ϕ⁻
            θF⁺ = θFₖ
            θₖ = θ⁻

            for k = Nz-1:-1:2
                ϕₖ = convert(Φ, ρw′_out[i, j, k] - masked_multiply(t[i, j, k + 1], ϕ⁺))
                ρw′_out[i, j, k] = ϕₖ
                accumulate_substep!(w̄, i, j, k, ϕₖ, first_substep)

                θ⁻ = θᴸ[i, j, k - 1]
                θFₖ = ℑbzᵃᵃᶠ_from_neighbors(i, j, k, grid, θₖ, θ⁻) * ϕₖ
                Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
                ρ′_out[i, j, k] = ρ′★[i, j, k] - δτᵐ⁺ * ((ϕ⁺ - ϕₖ) * Δz⁻¹)
                ρθ′_out[i, j, k] = ρθ′★[i, j, k] - δτᵐ⁺ * ((θF⁺ - θFₖ) * Δz⁻¹)

                ϕ⁺ = ϕₖ
                θF⁺ = θFₖ
                θₖ = θ⁻
            end

            ϕ¹ = zero(Φ)
            accumulate_substep!(w̄, i, j, 1, ϕ¹, first_substep)
            θF¹ = ℑbzᵃᵃᶠ_from_neighbors(i, j, 1, grid, θₖ, θᴸ[i, j, 0]) * ϕ¹
            Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, 1, grid)
            ρ′_out[i, j, 1] = ρ′★[i, j, 1] - δτᵐ⁺ * ((ϕ⁺ - ϕ¹) * Δz⁻¹)
            ρθ′_out[i, j, 1] = ρθ′★[i, j, 1] - δτᵐ⁺ * ((θF⁺ - θF¹) * Δz⁻¹)
        end
    end
end

function launch_slab_step_a!(::NoDivergenceDamping, arch, wgrid, dynamics, Δτ,
                             ρu′_s, ρv′_s, ρu′_out, ρv′_out, ρu′_in, ρv′_in,
                             ρθ′_cur, ρθ′_prev_cur, Cᴸ, θᴸ, Gⁿρu, Gⁿρv,
                             il::Int, ih::Int, jl::Int, jh::Int, Nz::Int,
                             i0::Int, i1::Int, j0::Int, j1::Int)
    slab_launch_kernel!(arch, wgrid.parent, (ih - il + 1, jh - jl + 1, Nz),
                        _slab_explicit_horizontal_step!,
                        ρu′_s, ρv′_s, ρu′_out, ρv′_out, ρu′_in, ρv′_in,
                        wgrid, dynamics, Δτ, ρθ′_cur, Cᴸ, Gⁿρu, Gⁿρv,
                        Int32(il), Int32(jl), Int32(i0), Int32(i1), Int32(j0), Int32(j1))
    return nothing
end

function launch_slab_step_a!(damping::ThermalDivergenceDamping, arch, wgrid, dynamics, Δτ,
                             ρu′_s, ρv′_s, ρu′_out, ρv′_out, ρu′_in, ρv′_in,
                             ρθ′_cur, ρθ′_prev_cur, Cᴸ, θᴸ, Gⁿρu, Gⁿρv,
                             il::Int, ih::Int, jl::Int, jh::Int, Nz::Int,
                             i0::Int, i1::Int, j0::Int, j1::Int)
    x_damping_scale, y_damping_scale = horizontal_damping_scales(damping, wgrid.parent)
    slab_launch_kernel!(arch, wgrid.parent, (ih - il + 1, jh - jl + 1, Nz),
                        _slab_damped_explicit_horizontal_step!,
                        ρu′_s, ρv′_s, ρu′_out, ρv′_out, ρu′_in, ρv′_in,
                        wgrid, dynamics, Δτ, Δτ, ρθ′_cur, Cᴸ, Gⁿρu, Gⁿρv,
                        ρθ′_prev_cur, θᴸ, x_damping_scale, y_damping_scale,
                        Int32(il), Int32(jl), Int32(i0), Int32(i1), Int32(j0), Int32(j1))
    return nothing
end

function launch_slab_step_b!(arch, wgrid, advection, substepper,
                             ρ★_s, ρθ★_s, ρθ_prev_dst, ū_mask, v̄_mask,
                             ρ_cur, ρθ_cur, ρw_cur, ρu_s, ρv_s,
                             Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, θᴸ, first_substep,
                             il::Int, ih::Int, jl::Int, jh::Int, Nz::Int)
    slab_launch_kernel!(arch, wgrid.parent, (ih - il + 1, jh - jl + 1, Nz),
                        _slab_build_predictors!,
                        ρ★_s, ρθ★_s, ρθ_prev_dst, ū_mask, v̄_mask,
                        ρ_cur, ρθ_cur, ρw_cur, ρu_s, ρv_s,
                        wgrid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ,
                        substepper.thermodynamic_tendency_factor, θᴸ,
                        first_substep, Int32(il), Int32(jl))
    return nothing
end

function launch_slab_step_b!(arch, wgrid, ::AdaptiveImplicitVerticalAdvection, substepper,
                             ρ★_s, ρθ★_s, ρθ_prev_dst, ū_mask, v̄_mask,
                             ρ_cur, ρθ_cur, ρw_cur, ρu_s, ρv_s,
                             Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, θᴸ, first_substep,
                             il::Int, ih::Int, jl::Int, jh::Int, Nz::Int)
    solver = substepper.implicit_advection_solver
    a_w = wrap_global_for_slab(solver.factors.a, wgrid.parent)
    β_w = wrap_global_for_slab(solver.factors.β, wgrid.parent)
    t_w = wrap_global_for_slab(solver.t, wgrid.parent)
    slab_launch_kernel!(arch, wgrid.parent, (ih - il + 1, jh - jl + 1),
                        _slab_build_and_solve_implicit_advection_predictors!,
                        ρ★_s, ρθ★_s, ρθ_prev_dst, ū_mask, v̄_mask,
                        ρ_cur, ρθ_cur, ρw_cur, ρu_s, ρv_s,
                        a_w, β_w, t_w,
                        wgrid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ,
                        substepper.thermodynamic_tendency_factor, θᴸ,
                        first_substep, Int32(il), Int32(jl))
    return nothing
end

function run_acoustic_slab_chunk!(chunk_substeps::Int, start_substep::Int,
                                  in_fields, out_fields,
                                  model, substepper, stage, advection, workspace::AcousticSlabWorkspace)
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)
    Nx, Ny, Nz = size(grid)
    TX, TY, _ = topology(grid)
    periodic_x = TX === Periodic
    periodic_y = TY === Periodic
    wgrid = WrappedSlabGrid(grid)

    (; Δτ, δτᵐ⁺, δτˢ⁻, Gˢρᵡ) = stage
    Gⁿ = model.timestepper.Gⁿ
    g = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    ω = FT(substepper.forward_weight)
    _, dˢ⁻ = implicit_damping_factors(substepper.damping, ω, grid, FT)
    damping_fused = fused_divergence_damping(substepper.damping)

    θᴸ_w = wrap_global_for_slab(substepper.linearization_potential_temperature, grid)
    Cᴸ_w = wrap_global_for_slab(substepper.linearization_pressure_coefficient, grid)
    Gˢρ_w = wrap_global_for_slab(Gⁿ.ρᵈ, grid)
    Gˢρᵡ_w = wrap_global_for_slab(Gˢρᵡ, grid)
    Gⁿρu_w = wrap_global_for_slab(Gⁿ.ρu, grid)
    Gⁿρv_w = wrap_global_for_slab(Gⁿ.ρv, grid)
    Gˢρw_w = wrap_global_for_slab(substepper.slow_vertical_momentum_tendency, grid)

    vsolver = substepper.vertical_solver
    va_w = wrap_global_for_slab(vsolver.factors.a, grid)
    vβ_w = wrap_global_for_slab(vsolver.factors.β, grid)
    vt_w = wrap_global_for_slab(vsolver.t, grid)

    ρ_in_w = wrap_global_for_slab(in_fields.ρ, grid)
    ρθ_in_w = wrap_global_for_slab(in_fields.ρθ, grid)
    ρθ_prev_in_w = wrap_global_for_slab(in_fields.ρθ_prev, grid)
    ρu_in_w = wrap_global_for_slab(in_fields.ρu, grid)
    ρv_in_w = wrap_global_for_slab(in_fields.ρv, grid)
    ρw_in_w = wrap_global_for_slab(in_fields.ρw, grid)

    for (i0, j0, i1, j1) in workspace.slabs
        ρu_s = bind_slab(workspace.ρu_slot, i0, j0)
        ρv_s = bind_slab(workspace.ρv_slot, i0, j0)
        ρ_s = bind_slab(workspace.ρ_slot, i0, j0)
        ρθ_s = bind_slab(workspace.ρθ_slot, i0, j0)
        ρθ_prev_s = bind_slab(workspace.ρθ_prev_slot, i0, j0)
        ρ★_s = bind_slab(workspace.ρ★_slot, i0, j0)
        ρθ★_s = bind_slab(workspace.ρθ★_slot, i0, j0)
        ρw_s = bind_slab(workspace.ρw_slot, i0, j0)

        ū_mask = SlabInteriorMask(substepper.time_averaged_velocities.u, Int32(i0), Int32(i1), Int32(j0), Int32(j1))
        v̄_mask = SlabInteriorMask(substepper.time_averaged_velocities.v, Int32(i0), Int32(i1), Int32(j0), Int32(j1))
        w̄_mask = SlabInteriorMask(substepper.time_averaged_velocities.w, Int32(i0), Int32(i1), Int32(j0), Int32(j1))

        for s in 1:chunk_substeps
            r = chunk_substeps - s
            is_first_in_chunk = (s == 1)
            is_last_in_chunk = (s == chunk_substeps)
            first_substep = (start_substep + s - 1 == 1)

            il_a = periodic_x ? (i0 - r) : max(1, i0 - r)
            ih_a = periodic_x ? (i1 + r + 1) : min(Nx + 1, i1 + r + 1)
            jl_a = periodic_y ? (j0 - r) : max(1, j0 - r)
            jh_a = periodic_y ? (j1 + r + 1) : min(Ny + 1, j1 + r + 1)

            il_c = periodic_x ? (i0 - r) : max(1, i0 - r)
            ih_c = periodic_x ? (i1 + r) : min(Nx, i1 + r)
            jl_c = periodic_y ? (j0 - r) : max(1, j0 - r)
            jh_c = periodic_y ? (j1 + r) : min(Ny, j1 + r)

            ρu_src = is_first_in_chunk ? ρu_in_w : ρu_s
            ρv_src = is_first_in_chunk ? ρv_in_w : ρv_s
            ρ_src = is_first_in_chunk ? ρ_in_w : ρ_s
            ρθ_src = is_first_in_chunk ? ρθ_in_w : ρθ_s
            ρθ_prev_src = is_first_in_chunk ? ρθ_prev_in_w : ρθ_prev_s
            ρw_src = is_first_in_chunk ? ρw_in_w : ρw_s

            ρu_commit = is_last_in_chunk ? out_fields.ρu : nothing
            ρv_commit = is_last_in_chunk ? out_fields.ρv : nothing
            ρθ_prev_dst = is_last_in_chunk ? out_fields.ρθ_prev : ρθ_prev_s
            ρ_dst = is_last_in_chunk ? out_fields.ρ : ρ_s
            ρθ_dst = is_last_in_chunk ? out_fields.ρθ : ρθ_s
            ρw_dst = is_last_in_chunk ? out_fields.ρw : ρw_s

            launch_slab_step_a!(damping_fused, arch, wgrid, model.dynamics, Δτ,
                                ρu_s, ρv_s, ρu_commit, ρv_commit, ρu_src, ρv_src,
                                ρθ_src, ρθ_prev_src, Cᴸ_w, θᴸ_w, Gⁿρu_w, Gⁿρv_w,
                                il_a, ih_a, jl_a, jh_a, Nz, i0, i1, j0, j1)

            launch_slab_step_b!(arch, wgrid, advection, substepper,
                                ρ★_s, ρθ★_s, ρθ_prev_dst, ū_mask, v̄_mask,
                                ρ_src, ρθ_src, ρw_src, ρu_s, ρv_s,
                                Δτ, δτˢ⁻, Gˢρ_w, Gˢρᵡ_w, θᴸ_w, first_substep,
                                il_c, ih_c, jl_c, jh_c, Nz)

            slab_launch_kernel!(arch, grid, (ih_c - il_c + 1, jh_c - jl_c + 1),
                                _slab_solve_vertical_momentum_and_recover!,
                                ρ_dst, ρθ_dst, ρw_dst, w̄_mask,
                                ρ_src, ρθ_src, ρw_src,
                                ρ★_s, ρθ★_s, va_w, vβ_w, vt_w,
                                wgrid, model.dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
                                θᴸ_w, Cᴸ_w, g, dˢ⁻,
                                substepper.vertical_momentum_tendency_factor,
                                Gˢρw_w, substepper.sponge, first_substep,
                                Int32(il_c), Int32(jl_c))
        end
    end

    return nothing
end

function copy_perturbation_state!(dst, src)
    copy_parent!(dst.ρ, src.ρ)
    copy_parent!(dst.ρθ, src.ρθ)
    copy_parent!(dst.ρθ_prev, src.ρθ_prev)
    copy_parent!(dst.ρu, src.ρu)
    copy_parent!(dst.ρv, src.ρv)
    copy_parent!(dst.ρw, src.ρw)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Execute `Nτ` acoustic substeps using Morton-ordered temporal slabs (`S <= 3` substeps
per chunk) over L2-resident scratch buffers, followed by final horizontal damping and
wall impenetrability enforcement.
"""
function run_acoustic_substeps_slab!(Nτ::Int, model, substepper, stage, advection, workspace::AcousticSlabWorkspace)
    arch = architecture(model.grid)
    chunks = acoustic_slab_chunk_schedule(Nτ)

    live_fields = (ρ = substepper.density_perturbation,
                   ρθ = substepper.density_potential_temperature_perturbation,
                   ρθ_prev = substepper.previous_density_potential_temperature_perturbation,
                   ρu = substepper.momentum_perturbation.u,
                   ρv = substepper.momentum_perturbation.v,
                   ρw = substepper.momentum_perturbation.w)

    staging_fields = (ρ = workspace.staging_ρ,
                      ρθ = workspace.staging_ρθ,
                      ρθ_prev = workspace.staging_ρθ_prev,
                      ρu = workspace.staging_ρu,
                      ρv = workspace.staging_ρv,
                      ρw = workspace.staging_ρw)

    with_l2_persistence(arch, workspace.scratch_arena) do
        start_substep = 1
        in_live = true
        for chunk_size in chunks
            in_fields = in_live ? live_fields : staging_fields
            out_fields = in_live ? staging_fields : live_fields
            run_acoustic_slab_chunk!(chunk_size, start_substep, in_fields, out_fields,
                                     model, substepper, stage, advection, workspace)
            start_substep += chunk_size
            in_live = !in_live
        end
        in_live || copy_perturbation_state!(live_fields, staging_fields)
    end

    finish_horizontal_momentum_perturbations!(model, substepper, stage)
    return nothing
end
