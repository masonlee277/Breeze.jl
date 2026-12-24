#####
##### Opt-in runtime hooks for GPU field layouts, VMM tagging, sparse warp masks, CoW swaps, and green contexts
#####

using Oceananigans: instantiated_location
using Oceananigans.Architectures: ReactantState, architecture, array_type, child_architecture
using Oceananigans.Fields: Field
using Oceananigans.Grids: Grids, offset_data
using Oceananigans.Utils: Utils, StaticStridesOffsetArray, isregional, rewrap

#####
##### Scoped field layout and VMM compression hints
#####

const COLBLK_LAYOUT_MODE = Ref{Symbol}(:off)
const VMM_SEL48_ENABLED = Ref{Bool}(false)

colblk_layout_mode() = COLBLK_LAYOUT_MODE[]
vmm_sel48_enabled() = VMM_SEL48_ENABLED[]

function colblk_layout_mode!(mode::Symbol)
    mode in (:off, :tier_a, :tier_b) || throw(ArgumentError("`BREEZE_COLBLK_LAYOUT` must be :off, :tier_a, or :tier_b, got $(repr(mode))"))
    COLBLK_LAYOUT_MODE[] = mode
    return mode
end

vmm_sel48_enabled!(enabled::Bool) = (VMM_SEL48_ENABLED[] = enabled)

tier_a_field_layout() = COLBLK_LAYOUT_MODE[] in (:tier_a, :tier_b) ? :column_blocked : :default
tier_b_field_layout() = COLBLK_LAYOUT_MODE[] === :tier_b ? :column_blocked : :default

function with_gpu_field_layout(f::F, layout::Symbol; compressed::Bool = false) where F
    if (layout !== :default || compressed) && isdefined(Grids, :with_field_layout)
        return getfield(Grids, :with_field_layout)(f, layout; compressed)
    end
    return f()
end

#####
##### Sparse warp activity masks (1 bit per 32-cell x-warp)
#####

@inline sparse_warp_index(i, j, k, Nx, Ny) = ((i - 1) >>> 5) + cld(Nx, 32) * ((j - 1) + Ny * (k - 1))

function allocate_warp_mask(arch, grid)
    Nx, Ny, Nz = size(grid)
    warps_x = cld(Nx, 32)
    if isdefined(Utils, :allocate_sparse_warp_mask)
        return getfield(Utils, :allocate_sparse_warp_mask)(arch, (32 * warps_x, Ny, Nz); block_size = 128)
    end
    nwarps = max(1, warps_x * Ny * Nz)
    ArrayType = array_type(child_architecture(arch))
    return fill!(ArrayType{UInt8}(undef, nwarps), zero(UInt8))
end

reset_warp_mask!(::Nothing) = nothing

function reset_warp_mask!(mask)
    if isdefined(Utils, :zero_sparse_warp_mask!)
        return getfield(Utils, :zero_sparse_warp_mask!)(mask)
    end
    fill!(mask, zero(eltype(mask)))
    return mask
end

@inline mark_warp_active!(::Nothing, i, j, k, Nx, Ny, active::Bool) = nothing

@inline function mark_warp_active!(mask::AbstractVector{UInt8}, i, j, k, Nx, Ny, active::Bool)
    if active
        wid = sparse_warp_index(i, j, k, Nx, Ny)
        @inbounds mask[wid + 1] = one(UInt8)
    end
    return nothing
end

@inline function mark_warp_active!(mask, i, j, k, Nx, Ny, active::Bool)
    if isdefined(Utils, :mark_active_warp!)
        wid = sparse_warp_index(i, j, k, Nx, Ny)
        getfield(Utils, :mark_active_warp!)(mask, wid, active)
    end
    return nothing
end

@inline warp_active(::Nothing, i, j, k, Nx, Ny) = true

@inline function warp_active(mask::AbstractVector{UInt8}, i, j, k, Nx, Ny)
    wid = sparse_warp_index(i, j, k, Nx, Ny)
    return (@inbounds mask[wid + 1]) != zero(UInt8)
end

@inline function warp_active(mask, i, j, k, Nx, Ny)
    if isdefined(Utils, :warp_is_active)
        wid = sparse_warp_index(i, j, k, Nx, Ny)
        return getfield(Utils, :warp_is_active)(mask, wid)
    end
    return true
end

#####
##### The fastest fall in each line of 32 cells
#####
##### In half of the lines nothing falls, and in few of the others it falls so fast that the vertical solve takes a part of it
##### implicitly. The kernel that computes the fall speeds leaves the largest of each line here, so that another one can tell
##### from one number for 32 cells whether it has to load the speeds. Whoever computes new speeds writes these with them.
##### `FastestFalls` stands where a mask of active warps does, and says more.
#####
##### After a restart from a file, or a callback that may write the fall speeds itself, `doubt_fastest_falls!` has to run before
##### the next launch that reads them. NOBODY CALLS IT YET, so the switch F144 isn't safe there.
#####

"""
$(TYPEDEF)

The largest fall speed of each line of 32 cells along x, for each fall speed of the microphysics. The first `M` speeds are those
of the masses in `model.sedimentation`.
"""
struct FastestFalls{M, A}
    "Speeds at the faces: line, number of the speed, j, k, with the face above the highest cell"
    array :: A
end

FastestFalls{M}(array::A) where {M, A} = FastestFalls{M, A}(array)
Adapt.adapt_structure(to, falls::FastestFalls{M}) where M = FastestFalls{M}(Adapt.adapt(to, falls.array))

function FastestFalls{M}(arch, grid, speeds) where M
    Nx, Ny, Nz = size(grid)
    array = array_type(child_architecture(arch)){eltype(grid)}(undef, cld(Nx, 32), speeds, Ny, Nz + 1)
    return FastestFalls{M}(fill!(array, 0))
end

reset_warp_mask!(::FastestFalls) = nothing      # every line is written anew

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Say that anything may fall in every line. This is always right, and it costs one stage in which every line is looked at. It has to
run after something other than the microphysics may have written the fall speeds: a restart from a file, or a callback. It is a
launch on the device, so it also belongs before a step that is replayed.
"""
doubt_fastest_falls!(falls::FastestFalls) = (fill!(falls.array, convert(eltype(falls.array), Inf)); nothing)
doubt_fastest_falls!(mask) = nothing

@inline line_of_cell(i) = (i - 1) >> 5 + 1

# All cells of a line reach this together (see `Utils.warp_maximum`), and the first one writes
@inline function store_fastest_fall!(falls::FastestFalls, i, j, k, speed, n)
    fastest = Utils.warp_maximum(abs(speed))
    (i - 1) & 31 == 0 && (@inbounds falls.array[line_of_cell(i), n, j, k] = fastest)
    return nothing
end

# Does anything fall through the bottom or the top of a cell of this line? (`!=`, so that NaN says "yes")
@inline warp_active(falls::FastestFalls{M}, i, j, k, Nx, Ny) where M =
    reduce(|, ntuple(n -> (@inbounds (falls.array[line_of_cell(i), n, j, k] != 0) | (falls.array[line_of_cell(i), n, j, k + 1] != 0)), Val(M)))

#####
##### Copy-on-Write scalar prognostic swap hooks
#####

const COW_SCALAR_SWAP = Ref{Bool}(false)

cow_scalar_swap() = COW_SCALAR_SWAP[]
cow_scalar_swap!(enabled::Bool) = (COW_SCALAR_SWAP[] = enabled)
cow_scalar_swap_available() = COW_SCALAR_SWAP[] && isdefined(Utils, :cow_pair)

function cow_copy_parent_array!(dst, src)
    if isdefined(Utils, :cow_copy_parent!)
        return getfield(Utils, :cow_copy_parent!)(dst, src)
    end
    return copyto!(dst, src)
end

function prepare_cow_write!(field; overwrite_mode::Symbol = :full_interior)
    if isdefined(Utils, :prepare_write!)
        getfield(Utils, :prepare_write!)(parent(field); overwrite_mode)
    end
    return nothing
end

@inline cow_parent_parity(arr) = isdefined(Utils, :cow_parity) ? Bool(getfield(Utils, :cow_parity)(arr)) : false

function rewrap_field_data(field::Field, new_parent)
    data = field.data
    if data isa StaticStridesOffsetArray
        return rewrap(data, new_parent)
    end
    return offset_data(new_parent, field.grid, instantiated_location(field), field.indices)
end

# The field, and a second one for copies of it that shares its memory until one of them is written to (`prepare_cow_write!`), so that
# a copy moves nothing. `nothing` in its place where fields can't share memory. Listing `F16w` in the environment variable
# `AEOLUS_INFRA_DISABLE` turns it off.
field_with_copy(field) = can_share_memory(field) && !Utils.switched_off("F16w") ? cow_pair_scalar_field(field) : (field, nothing)

can_share_memory(field) = cow_scalar_swap_available() && !isregional(field.grid) && field.data isa StaticStridesOffsetArray &&
                          !(child_architecture(architecture(field.grid)) isa ReactantState)

# The field, with memory that it can share with another one after `copy_parent!`, until one of them is written to. For a pair that is
# made in two places. Listing `F16d` in `AEOLUS_INFRA_DISABLE` turns it off.
function shareable_field(field)
    can_share_memory(field) && !Utils.switched_off("F16d") || return field
    memory = getfield(Utils, :CoWPointerSwapArray)(parent(field); allocate_spare = false)
    return Field(instantiated_location(field), field.grid; data = rewrap_field_data(field, memory),
                 field.boundary_conditions, field.indices)
end

same_memory(field, copy) = getfield(Utils, :active_data)(parent(field)) === getfield(Utils, :active_data)(parent(copy))
same_memory(field, ::Nothing) = false

function cow_pair_scalar_field(field::Field)
    if !(field.data isa StaticStridesOffsetArray)
        initial_field = with_gpu_field_layout(:default; compressed = false) do
            similar(field)
        end
        return field, initial_field
    end
    primary_parent = parent(field)
    snapshot_parent = similar(primary_parent)
    fill!(snapshot_parent, zero(eltype(snapshot_parent)))
    cow_primary, cow_snapshot = getfield(Utils, :cow_pair)(primary_parent, snapshot_parent)
    loc = instantiated_location(field)
    live_field = Field(loc, field.grid;
                       data = rewrap_field_data(field, cow_primary),
                       boundary_conditions = field.boundary_conditions,
                       indices = field.indices)
    initial_field = Field(loc, field.grid;
                          data = rewrap_field_data(field, cow_snapshot),
                          boundary_conditions = field.boundary_conditions,
                          indices = field.indices)
    return live_field, initial_field
end

#####
##### Green context fork-join hooks
#####

const USE_GREEN_CTX = Ref{Bool}(false)

green_context_enabled() = USE_GREEN_CTX[]
green_context_enabled!(enabled::Bool) = (USE_GREEN_CTX[] = enabled)

function create_green_context(arch)
    if USE_GREEN_CTX[] && isdefined(Utils, :green_ctx_create)
        return getfield(Utils, :green_ctx_create)(arch)
    end
    return nothing
end

function active_green_context_split(arch, green_context)
    if !isnothing(green_context) && isdefined(Utils, :green_ctx_active_split)
        return getfield(Utils, :green_ctx_active_split)(arch, green_context)
    end
    return nothing
end

function fork_join_green_context!(branch_a::FA, branch_b::FB, arch, green_context) where {FA, FB}
    if !isnothing(green_context) && isdefined(Utils, :green_ctx_fork_join!)
        return getfield(Utils, :green_ctx_fork_join!)(arch, green_context, branch_a, branch_b)
    end
    return (branch_a(), branch_b())
end

#####
##### Microphysics and time-stepper dispatch hooks (extended by concrete modules)
#####

@inline should_flush_p3_subfloor(microphysics) = false
@inline flush_p3_subfloor!(i, j, k, microphysics, microphysical_fields, moisture_density, ρ, flush) = nothing
@inline sedimentation_active_warps(microphysics, microphysical_fields) = nothing

# The fields of the fall speeds, in the order of the numbers in `FastestFalls`
fall_speeds(microphysics, microphysical_fields) = ()
@inline supports_green_context_microphysics(microphysics) = false
@inline green_context_handle(timestepper) = nothing
