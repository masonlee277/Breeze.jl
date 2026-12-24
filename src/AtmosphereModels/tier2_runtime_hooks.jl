#####
##### Opt-in runtime hooks for GPU field layouts, VMM tagging, sparse warp masks, and CoW swaps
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
##### implicitly. The kernel that computes the fall speeds leaves a bound for each line and speed here, so that another one can
##### tell from one word for 32 cells whether it has to load the speeds. `FastestFalls` stands where a mask of active warps does,
##### and says more. Who may write it, and when it is valid: see `Oceananigans.Utils.LineWords`.
#####

"""
$(TYPEDEF)

A bound for the fall speeds of each line of 32 cells along x, for up to five speeds of the microphysics in one word. The first `M`
speeds are those of the masses in `model.sedimentation`.
"""
struct FastestFalls{M, n, W}
    "The `n`-th of these words belongs to the falls, for each line and level, at the lower face of the cells"
    words :: W
    FastestFalls{M, n}(words::W) where {M, n, W} = new{M, n, W}(words)
end

Adapt.adapt_structure(to, falls::FastestFalls{M, n}) where {M, n} = FastestFalls{M, n}(Adapt.adapt(to, falls.words))
TimeSteppers.fields_were_written!(falls::FastestFalls) = TimeSteppers.fields_were_written!(falls.words)
TimeSteppers.remembers_fields(::FastestFalls) = true

reset_warp_mask!(::FastestFalls) = nothing      # every line is written anew

# All cells of a line reach this together. (Nobody writes the speeds at the uppermost face, so its words say "anything" for ever.
# That is right for every value there, and costs one level a look.)
@inline store_fastest_falls!(falls::FastestFalls{M, n}, i, j, k, speeds::Tuple) where {M, n} =
    Utils.store_line_word!(falls.words, Val(n), i, j, k, Utils.bounds_of_line(speeds, i))

# The word at the lower face of a cell, or at the uppermost face, and the words at both faces of a cell. For interior cells only
@inline fastest_fall(falls::FastestFalls{M, n}, i, j, k) where {M, n} = @inbounds Utils.line_word(falls.words, Val(n), i, j, k)
@inline fastest_falls(falls::FastestFalls, i, j, k) = fastest_fall(falls, i, j, k), fastest_fall(falls, i, j, k + 1)

@inline mass_falls(::FastestFalls{M}, word) where M = word & (one(UInt32) << (Utils.BOUND_BITS * M) - one(UInt32)) != 0

# Does a mass fall through the bottom or the top of a cell of this line?
@inline function warp_active(falls::FastestFalls, i, j, k, Nx, Ny)
    word⁻, word⁺ = fastest_falls(falls, i, j, k)
    return mass_falls(falls, word⁻ | word⁺)
end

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

# Two fields that can take each other's memory (`exchange_memory!`), and that don't have the same one now
have_two_memories(field, copy) = isdefined(Utils, :exchange_memory!) && getfield(Utils, :can_exchange_memory)(parent(field), parent(copy)) &&
                                 !same_memory(field, copy)

exchange_memory!(field, copy) = (getfield(Utils, :exchange_memory!)(parent(field), parent(copy)); nothing)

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
##### Microphysics and time-stepper dispatch hooks (extended by concrete modules)
#####

@inline should_flush_p3_subfloor(microphysics) = false
@inline flush_p3_subfloor!(i, j, k, microphysics, microphysical_fields, moisture_density, ρ, flush) = nothing
@inline sedimentation_active_warps(microphysics, microphysical_fields) = nothing
# An `EmptyLines` of the diagnosed fields, for a scheme whose `update_microphysical_fields!` alone writes them
@inline lines_without_condensate(microphysics, microphysical_fields) = nothing
# The fields of the fall speeds, in the order of the numbers in `FastestFalls`
fall_speeds(microphysics, microphysical_fields) = ()

# The `FastestFalls` of the model with the fall speeds that it bounds, for the question which columns of the implicit solve have an
# implicit fall. `nothing` without them. (`F210` switches it on)
function bounds_of_falls(model)
    falls = sedimentation_active_warps(model.microphysics, model.microphysical_fields)
    return falls isa FastestFalls && Utils.switched_on("F210") ? (falls, fall_speeds(model.microphysics, model.microphysical_fields)) : nothing
end
