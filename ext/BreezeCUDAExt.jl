module BreezeCUDAExt

using Adapt: Adapt, adapt
using Core: LLVMPtr
using CUDA: CUDA, AS, CUDABackend, CuDeviceArray, CuVector, KernelAdaptor
using Oceananigans.Architectures: GPU

using Breeze.CompressibleEquations:
    CompressibleEquations,
    ACOUSTIC_SLAB_L2_BYTES_OVERRIDE,
    AlignedGlobalField3D,
    AlignedGlobalField3DDev,
    ColBlk32zField3D,
    ColBlk32zField3DDev,
    AoS2ColBlk32zField3D,
    AoS2ColBlk32zField3DDev,
    SlabScratchView,
    SlabScratchViewDev,
    SlabAtomicBarrierDev,
    aligned_origin_000_elem,
    make_slab_scratch_view_dev,
    slab_scratch_alias_extent

#####
##### Device L2 cache query for the acoustic slab auto-gate
#####

function CompressibleEquations.device_l2_cache_bytes(::GPU)
    override = ACOUSTIC_SLAB_L2_BYTES_OVERRIDE[]
    override > 0 && return override
    CUDA.functional() || return 0
    return Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_L2_CACHE_SIZE))
end

@inline CompressibleEquations.slab_zero_vector(::CUDABackend, ::Type{T}, len::Int) where {T} = fill!(CuVector{T}(undef, len), zero(T))
@inline CompressibleEquations.slab_zero_vector(::CUDABackend, ::Type{NTuple{2, T}}, len::Int) where {T} = fill!(CuVector{NTuple{2, T}}(undef, len), (zero(T), zero(T)))

#####
##### CUDA KernelAdaptor conversions (with (0,0,0) pre-offset pointers)
#####

function Adapt.adapt_structure(to::KernelAdaptor, f::AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, Per}) where {T, Nx, Ny, Nz, H, SX, PadHead, Per}
    dev = adapt(to, f.buf)
    dev isa CuDeviceArray || return AlignedGlobalField3D{T, Nx, Ny, Nz, H, SX, PadHead, Per, typeof(dev)}(dev)
    orig = aligned_origin_000_elem(Val(Ny), Val(H), Val(SX), Val(PadHead))
    ptr_000 = pointer(dev) + orig * Base.aligned_sizeof(T)
    return AlignedGlobalField3DDev{T, Nx, Ny, Nz, H, SX, PadHead, Per, AS.Global}(ptr_000)
end

function Adapt.adapt_structure(to::KernelAdaptor, f::ColBlk32zField3D{T, Nx, Ny, Nz, NBX, Per}) where {T, Nx, Ny, Nz, NBX, Per}
    dev = adapt(to, f.buf)
    dev isa CuDeviceArray || return ColBlk32zField3D{T, Nx, Ny, Nz, NBX, Per, typeof(dev)}(dev)
    return ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, Per, AS.Global}(pointer(dev))
end

function Adapt.adapt_structure(to::KernelAdaptor, f::AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX}) where {T, Nx, Ny, Nz, NBX}
    dev = adapt(to, f.buf)
    dev isa CuDeviceArray || return AoS2ColBlk32zField3D{T, Nx, Ny, Nz, NBX, typeof(dev)}(dev)
    vptr = reinterpret(LLVMPtr{NTuple{2, Base.VecElement{T}}, AS.Global}, pointer(dev))
    return AoS2ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, AS.Global}(vptr)
end

function Adapt.adapt_structure(to::KernelAdaptor, v::SlabScratchView{T, L, Nz, Sx, Sy}) where {T, L, Nz, Sx, Sy}
    dev = adapt(to, v.buf)
    dev isa CuDeviceArray || return SlabScratchView{T, L, Nz, Sx, Sy, typeof(dev)}(dev, v.off_x, v.off_y)
    return make_slab_scratch_view_dev(T, Val(L), Val(Nz), Val(Sx), Val(Sy), pointer(dev), v.off_x, v.off_y)
end

#####
##### CUDACore argument alias extents and streaming-store L2 guard
#####

if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_pointer_offset)
    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:AlignedGlobalField3DDev{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::AlignedGlobalField3DDev{T, Nx, Ny, Nz, H, SX, PadHead, <:Any, AS.Global}) where {T, Nx, Ny, Nz, H, SX, PadHead}
        es = Base.aligned_sizeof(T)
        Ty = Ny + 2H
        Tz = Nz + 2H
        orig = aligned_origin_000_elem(Val(Ny), Val(H), Val(SX), Val(PadHead))
        base = UInt(a.ptr - orig * es)
        return base, base + UInt((PadHead + SX * Ty * Tz) * es)
    end

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:ColBlk32zField3DDev{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, AS.Global}}) = 0
    @inline CUDA.CUDACore.alias_extent(a::ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, <:Any, AS.Global}) where {T, Nx, Ny, Nz, NBX} =
        (UInt(a.ptr), UInt(a.ptr) + UInt(32 * Nz * NBX * Ny * Base.aligned_sizeof(T)))

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:AoS2ColBlk32zField3DDev{<:Any, <:Any, <:Any, <:Any, <:Any, AS.Global}}) = 0
    @inline CUDA.CUDACore.alias_extent(a::AoS2ColBlk32zField3DDev{T, Nx, Ny, Nz, NBX, AS.Global}) where {T, Nx, Ny, Nz, NBX} =
        (UInt(a.ptr), UInt(a.ptr) + UInt(32 * Nz * NBX * Ny * 2 * Base.aligned_sizeof(T)))

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:SlabScratchViewDev{<:Any, <:Any, <:Any, <:Any, <:Any, AS.Global}}) = 0
    @inline CUDA.CUDACore.alias_extent(a::SlabScratchViewDev{T, L, Nz, Sx, Sy, AS.Global}) where {T, L, Nz, Sx, Sy} = slab_scratch_alias_extent(a)
end

# Keep L2-resident slab scratch buffers out of streaming evict-first stores.
if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_streaming_aligned)
    @inline CUDA.CUDACore.alias_streaming_aligned(::SlabScratchViewDev) = false
    @inline CUDA.CUDACore.alias_streaming_aligned(::AlignedGlobalField3DDev{T, <:Any, <:Any, <:Any, <:Any, SX}) where {T, SX} =
        (SX * Base.aligned_sizeof(T)) % 32 == 0
    @inline CUDA.CUDACore.alias_streaming_aligned(::ColBlk32zField3DDev) = true
    @inline CUDA.CUDACore.alias_streaming_aligned(::AoS2ColBlk32zField3DDev) = true
end

#####
##### Cooperative barrier primitives
#####

if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :nanosleep)
    @inline CompressibleEquations.ptx_nanosleep(ns::UInt32) = CUDA.CUDACore.nanosleep(ns)
end

if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :CG)
    @inline function CompressibleEquations.slab_grid_sync!(gg::CUDA.CUDACore.CG.grid_group)
        CUDA.CUDACore.CG.sync(gg)
        return nothing
    end
end

if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :barrier_sync) && isdefined(CUDA, :atomic_add!)
    @inline function CompressibleEquations.slab_atomic_barrier_sync!(bar::SlabAtomicBarrierDev{AS.Global},
                                                                     group_id::Int32,
                                                                     n_group_blocks::UInt32,
                                                                     expected_gen::UInt32)
        CUDA.CUDACore.barrier_sync(0)
        if CUDA.CUDACore.threadIdx().x == Int32(1) && CUDA.CUDACore.threadIdx().y == Int32(1) && CUDA.CUDACore.threadIdx().z == Int32(1)
            off_bytes = Int64(group_id - Int32(1)) * Int64(128)
            cnt_ptr = bar.ptr + off_bytes
            gen_ptr = bar.ptr + off_bytes + Int64(4)
            CUDA.threadfence()
            arrived = CUDA.atomic_add!(cnt_ptr, UInt32(1)) + UInt32(1)
            if arrived == n_group_blocks
                CUDA.atomic_xchg!(cnt_ptr, UInt32(0))
                CUDA.threadfence()
                CUDA.atomic_xchg!(gen_ptr, expected_gen)
            else
                while CUDA.atomic_or!(gen_ptr, UInt32(0)) != expected_gen
                    CompressibleEquations.ptx_nanosleep(UInt32(64))
                end
                CUDA.threadfence()
            end
        end
        CUDA.CUDACore.barrier_sync(0)
        return expected_gen + UInt32(1)
    end
end

end # module BreezeCUDAExt
