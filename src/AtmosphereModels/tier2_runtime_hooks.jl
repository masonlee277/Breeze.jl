#####
##### Opt-in runtime hooks for GPU field layouts, VMM tagging, sparse warp masks, and CoW swaps
#####

using Oceananigans: Face, instantiated_location, location
using Oceananigans.Architectures: ReactantState, architecture, array_type, child_architecture
using Oceananigans.BoundaryConditions: BoundaryConditions, BoundaryCondition, ContinuousBoundaryFunction, DistributedCommunication, Flux, Gradient, NormalFlow, Value
using Oceananigans.Fields: Field
using Oceananigans.Grids: Flat, Grids, offset_data, topology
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
##### Copy-on-Write scalar prognostic swap hooks
#####

# A field of the state takes turns with its start state: both share their memory at the start of a step, and the first launch that
# overwrites the field stores to the other one, so that nothing is copied. Between two steps the field lies in the memory that the next
# step starts from, so who reads or changes it there finds the right values. Keep the field, its interior or a view, which follow it. The bare
# array beneath (`parent(parent(field))`, or a pointer) is only one of the two memories, and holds the start of the last step after every other one.
const COW_SCALAR_SWAP = Ref{Bool}(false)

cow_scalar_swap() = COW_SCALAR_SWAP[]

"""
    cow_scalar_swap!(enabled)

Let the prognostic fields of models that are made from now on take turns with their start state instead of being copied in each step. Fields and
views of them follow the values. A bare array that is taken out of a field (`parent(parent(field))`) doesn't.
"""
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

# Which of its memories a field lies in. A dry density has three.
memory_number(field) = isdefined(Utils, :buffer_number) ? getfield(Utils, :buffer_number)(parent(field)) : 1 + cow_parent_parity(parent(field))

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
function field_with_copy(field)
    lid_is_computed = true      # (of both vertical velocities)
    shares = can_share_memory(field; lid_is_computed) && !Utils.switched_off("F16w")
    return shares ? cow_pair_scalar_field(field; lid_is_computed) : (field, nothing)
end

can_share_memory(field; lid_is_computed = false) =
    cow_scalar_swap_available() && !isregional(field.grid) && field.data isa StaticStridesOffsetArray &&
    !(child_architecture(architecture(field.grid)) isa ReactantState) && !keeps_state_outside(field; lid_is_computed)

# The field, with memory that it can share with another one after `copy_parent!`, until one of them is written to. For a pair that is
# made in two places. Listing `F16d` in `AEOLUS_INFRA_DISABLE` turns it off.
function shareable_field(field; lid_is_computed = false)
    can_share_memory(field; lid_is_computed) && !Utils.switched_off("F16d") || return field
    memory = getfield(Utils, :CoWPointerSwapArray)(parent(field); allocate_spare = false)
    return Field(instantiated_location(field), field.grid; data = rewrap_field_data(field, memory),
                 field.boundary_conditions, field.indices)
end

# A field of the flow, and its start state, which take turns. The recovery at the end of a stage overwrites the field. Listing `F157` in
# `AEOLUS_INFRA_DISABLE` turns it off, and `F157d` for the dry density, whose stages take turns, too.
flow_field(field) = Utils.switched_off("F157") ? field : shareable_field(field)

function start_state_of_flow(name, field)
    start_state = similar(field)
    copied = Utils.switched_off("F157") || name === :ρᵈ && Utils.switched_off("F157d") || keeps_state_outside(field)
    return copied ? start_state : shareable_field(start_state; lid_is_computed = true)      # (the lid moves along with that of the field)
end

# Who holds the values of `field` once it has got other memory to be overwritten (`prepare_cow_write!`): the first copy that shares its memory now
holder_of_values(field) = field
holder_of_values(field, copy, copies...) = copy isa Field && same_memory(field, copy) ? copy : holder_of_values(field, copies...)

same_memory(field, copy) = getfield(Utils, :active_data)(parent(field)) === getfield(Utils, :active_data)(parent(copy))
same_memory(field, ::Nothing) = false

# Two fields that can take each other's memory (`exchange_memory!`), and that don't have the same one now
have_two_memories(field, copy) = isdefined(Utils, :exchange_memory!) && getfield(Utils, :can_exchange_memory)(parent(field), parent(copy)) &&
                                 !same_memory(field, copy) && !keeps_state_outside(field) && !keeps_state_outside(copy)

exchange_memory!(field, copy) = (getfield(Utils, :exchange_memory!)(parent(field), parent(copy)); nothing)

# Whether a field may hold something outside of its cells that a fill of its halos doesn't compute anew: it would lose that with other
# memory. A condition with a scheme like `PerturbationAdvection` keeps its state in the halo or at the last face, a function may read its
# own old value there, and a side without a condition isn't filled at all. So this knows the conditions that keep nothing, and any other
# one, like a scheme of a user, counts as one that does. That costs only time. With `lid_is_computed`, whoever computes the field does so on
# its walls, too.
function keeps_state_outside(field; lid_is_computed = false)
    bcs = field.boundary_conditions
    isnothing(bcs) && return true
    ways = ((bcs.west, bcs.east), (bcs.south, bcs.north), (bcs.bottom, bcs.top))
    return any(zip(ways, topology(field.grid), location(field))) do (way, topo, loc)
        needs_none = topo === Flat || loc === Nothing || lid_is_computed && loc === Face
        any(bc -> isnothing(bc) ? !needs_none : !is_filled_anew(bc), way)
    end
end

# (Filling a halo doesn't ask for a flux. `Periodic` is also the name of a topology.)
is_filled_anew(bc) = false
is_filled_anew(::BoundaryCondition{<:Union{BoundaryConditions.Periodic, Flux, DistributedCommunication}}) = true
is_filled_anew(bc::BoundaryCondition{<:Union{Value{Nothing}, Gradient, NormalFlow{Nothing}}}) = is_given(bc.condition)

is_given(condition) = condition isa Union{Nothing, Number, AbstractArray}
is_given(condition::ContinuousBoundaryFunction) = isempty(condition.field_dependencies)

function cow_pair_scalar_field(field::Field; lid_is_computed = false)
    if !(field.data isa StaticStridesOffsetArray) || keeps_state_outside(field; lid_is_computed)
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
##### Microphysics and time-stepper dispatch hooks (extended by concrete modules)
#####

@inline should_flush_p3_subfloor(microphysics) = false
@inline flush_p3_subfloor!(i, j, k, microphysics, microphysical_fields, moisture_density, ρ, flush) = nothing
@inline sedimentation_active_warps(microphysics, microphysical_fields) = nothing
