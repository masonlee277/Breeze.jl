#####
##### Face-sliding vertical tridiagonal column sweep for `DensityWeightedImplicitOperator`
#####
##### Evaluates each vertical interface's diffusive conductance, implicit advective flux,
##### and density once per column sweep, carrying them in registers from level `k - 1` to `k`.
#####

using Oceananigans.Advection: implicit_vertical_velocityᶜᶜᶜ
using Oceananigans.Architectures: CPU, GPU
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Grids: AbstractGrid, Periodic, RectilinearGrid, ZFlatGrid, TwoSided, Closed, peripheral_node, topology
using Oceananigans.Operators: Δz⁻¹, V⁻¹
using Oceananigans.Solvers: AsksOnceAColumn, BatchedTridiagonalSolver, LoadLevels, float_eltype, get_coefficient, load_arguments, load_spacings, masked_multiply,
                            solve_columns_locally!
using Oceananigans.TurbulenceClosures: AbstractScalarDiffusivity, getclosure, ivd_diffusivity
using Oceananigans.Utils: as_from_memory, reciprocal

const NativeArchitecture = Union{CPU, GPU, Distributed{<:Union{CPU, GPU}}}
const NativeGrid = AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:NativeArchitecture}

const DensityWeightedImplicitSolver = BatchedTridiagonalSolver{
    <:VerticallyImplicitDiffusionLowerDiagonal,
    <:VerticallyImplicitDiffusionDiagonal,
    <:VerticallyImplicitDiffusionUpperDiagonal,
    <:Any, <:NativeGrid, <:Any, <:ZDirection, Nothing}

#####
##### Closure eligibility and total diffusivity
#####

# Closures whose implicit contribution is fully described by `ivd_diffusivity` and
# `_implicit_linear_coefficient` may use the face-sliding sweep. Any closure defining custom
# off-diagonal or implicit-transport hooks defaults to `false` and uses Oceananigans' generic solve.
@inline supports_face_sliding(closure) = false
@inline supports_face_sliding(::Nothing) = true
@inline supports_face_sliding(::AbstractScalarDiffusivity) = true
@inline supports_face_sliding(::AbstractArray{<:AbstractScalarDiffusivity}) = true
@inline supports_face_sliding(::Tuple{}) = true

@inline function supports_face_sliding(closures::Tuple)
    return supports_face_sliding(first(closures)) && supports_face_sliding(Base.tail(closures))
end

@inline total_ivd_diffusivity(i, j, k, grid, ::Nothing, K, id, ℓx, ℓy, ℓz, clk, fields) = zero(grid)

@inline function total_ivd_diffusivity(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, clk, fields)
    return ivd_diffusivity(i, j, k, grid, ℓx, ℓy, ℓz, getclosure(i, j, closure), K, id, clk, fields)
end

@inline function total_ivd_diffusivity(i, j, k, grid, closures::Tuple{Any}, Ks::Tuple{Any}, id, ℓx, ℓy, ℓz, clk, fields)
    return total_ivd_diffusivity(i, j, k, grid, first(closures), first(Ks), id, ℓx, ℓy, ℓz, clk, fields)
end

@inline function total_ivd_diffusivity(i, j, k, grid, closures::Tuple, Ks::Tuple, id, ℓx, ℓy, ℓz, clk, fields)
    return total_ivd_diffusivity(i, j, k, grid, first(closures), first(Ks), id, ℓx, ℓy, ℓz, clk, fields) +
           total_ivd_diffusivity(i, j, k, grid, Base.tail(closures), Base.tail(Ks), id, ℓx, ℓy, ℓz, clk, fields)
end

#####
##### Sliding density cursors
#####

@inline face_mean_density(grid::AbstractGrid{FT}, lower, upper) where FT = FT(0.5) * (lower + upper)

@inline base_densityᶜᶜᶜ(i, j, k, grid, ::Nothing) = one(grid)
@inline base_densityᶜᶜᶜ(i, j, k, grid, ρ::StageEndDensity) = @inbounds ρ.stage_entry_density[i, j, k]
@inline base_densityᶜᶜᶜ(i, j, k, grid, ρ) = @inbounds ρ[i, j, k]

"""
$(TYPEDEF)

An array of densities that whoever solves the columns has checked, with the halo cells at both ends: `Oceananigans.Utils.reciprocal` divides by
them, and by the mean of two, without asking for their range.
"""
struct CheckedDensity{D}
    density :: D
end

Adapt.@adapt_structure CheckedDensity

@inline base_densityᶜᶜᶜ(i, j, k, grid, ρ::CheckedDensity) = @inbounds ρ.density[i, j, k]
@inline inverse_density(ρ, value) = inv(value)
@inline inverse_density(::CheckedDensity, value) = reciprocal(value)

@inline cell_density_from_base(i, j, k, grid, ::Nothing, base_density) = one(grid)
@inline cell_density_from_base(i, j, k, grid, ρ, base_density) = base_density

@inline function cell_density_from_base(i, j, k, grid, ρ::StageEndDensity, base_density)
    @inbounds begin
        end_continuity_density = ρ.continuity_density[i, j, k]
        entry_continuity_density = ρ.stage_entry_continuity_density[i, j, k]
    end
    return ifelse(entry_continuity_density == 0, base_density, base_density * end_continuity_density / entry_continuity_density)
end

@inline inverse_cell_density(i, j, k, grid, ::Nothing, base_density) = one(grid)
@inline inverse_cell_density(i, j, k, grid, ρ, base_density) = inverse_density(ρ, base_density)

@inline function inverse_cell_density(i, j, k, grid, ρ::StageEndDensity, base_density)
    @inbounds begin
        end_continuity_density = ρ.continuity_density[i, j, k]
        entry_continuity_density = ρ.stage_entry_continuity_density[i, j, k]
    end
    zero_continuity = entry_continuity_density == 0
    return ifelse(zero_continuity, one(base_density), entry_continuity_density) /
           ifelse(zero_continuity, base_density, base_density * end_continuity_density)
end

# Load each cell's density once and slide it across `(k, k + 1)` interfaces.
@inline seed_density(::Nothing, i, j, k, grid) = nothing
@inline seed_density(ρ, i, j, k, grid) = base_densityᶜᶜᶜ(i, j, k, grid, ρ)

@inline center_density_step(::Nothing, ::Nothing, i, j, k, grid) = (one(grid), one(grid), nothing)

@inline function center_density_step(ρ, current_base, i, j, k, grid)
    inverse_density = inverse_cell_density(i, j, k, grid, ρ, current_base)
    next_base = base_densityᶜᶜᶜ(i, j, k + 1, grid, ρ)
    return inverse_density, face_mean_density(grid, current_base, next_base), next_base
end

@inline center_density_end(::Nothing, ::Nothing, i, j, Nz, grid) = (one(grid), one(grid), nothing)

@inline function center_density_end(ρ, current_base, i, j, Nz, grid)
    return inverse_cell_density(i, j, Nz, grid, ρ, current_base), one(grid), current_base
end

@inline face_density_step(::Nothing, ::Nothing, i, j, k, grid) = (one(grid), one(grid), nothing)

@inline function face_density_step(ρ, previous_base, i, j, k, grid)
    current_base = base_densityᶜᶜᶜ(i, j, k, grid, ρ)
    inverse_face_density = inverse_density(ρ, face_mean_density(grid, previous_base, current_base))
    return inverse_face_density, cell_density_from_base(i, j, k, grid, ρ, current_base), current_base
end

@inline face_density_end(::Nothing, ::Nothing, i, j, Nz, grid) = (one(grid), nothing, nothing)

@inline function face_density_end(ρ, last_base, i, j, Nz, grid)
    above_base = base_densityᶜᶜᶜ(i, j, Nz + 1, grid, ρ)
    return inverse_density(ρ, face_mean_density(grid, last_base, above_base)), nothing, nothing
end

# Share one cursor when `operator.density === nothing` and run paired diffusion/advection cursors otherwise.
@inline function initial_density_cursor(operator::DensityWeightedImplicitOperator{<:Any, Nothing}, clo, ρ, i, j, k, grid)
    active_density = (isnothing(clo) && !(operator.scheme isa AIVA)) ? nothing : ρ
    return seed_density(active_density, i, j, k, grid)
end

@inline function initial_density_cursor(operator, clo, ρ, i, j, k, grid)
    diffusion_density = isnothing(clo) ? nothing : operator.density
    advection_density = operator.scheme isa AIVA ? ρ : nothing
    return (seed_density(diffusion_density, i, j, k, grid), seed_density(advection_density, i, j, k, grid))
end

@inline function step_density_pair(stepper::F, operator::DensityWeightedImplicitOperator{<:Any, Nothing}, clo, ρ, cursor, args...) where F
    active_density = (isnothing(clo) && !(operator.scheme isa AIVA)) ? nothing : ρ
    first_value, second_value, next_cursor = stepper(active_density, cursor, args...)
    return (first_value, first_value), (second_value, second_value), next_cursor
end

@inline function step_density_pair(stepper::F, operator, clo, ρ, (diffusion_cursor, advection_cursor), args...) where F
    diffusion_density = isnothing(clo) ? nothing : operator.density
    advection_density = operator.scheme isa AIVA ? ρ : nothing
    first_diffusion, second_diffusion, next_diffusion = stepper(diffusion_density, diffusion_cursor, args...)
    first_advection, second_advection, next_advection = stepper(advection_density, advection_cursor, args...)
    return (first_diffusion, first_advection), (second_diffusion, second_advection), (next_diffusion, next_advection)
end

#####
##### Flux helpers for z-Center and z-Face columns
#####

@inline has_bottom_advection(grid, ::OutflowEnabledVelocity) = true
@inline has_bottom_advection(grid, w) = !(topology(grid, 3) <: TwoSided{Closed})
@inline has_top_advection(grid, ::OutflowEnabledVelocity) = true
@inline has_top_advection(grid, w) = !(topology(grid, 3) <: TwoSided{<:Any, Closed})
@inline has_bottom_face_stress(grid) = !(topology(grid, 3) <: TwoSided{Closed})

@inline active_advection_face(active, ::OutflowEnabledVelocity) = true
@inline active_advection_face(active, w) = active

@inline function combine_flux(::Nothing, diffusive_term, advective_term, (inverse_density, _))
    return masked_multiply(diffusive_term + advective_term, inverse_density)
end

@inline function combine_flux(_, diffusive_term, advective_term, (diffusion_inverse_density, advection_inverse_density))
    return masked_multiply(diffusive_term, diffusion_inverse_density) +
           masked_multiply(advective_term, advection_inverse_density)
end

@inline upper_flux(::Nothing, diffusive_upper, advective_upper) = diffusive_upper + advective_upper
@inline upper_flux(_, diffusive_upper, advective_upper) = (diffusive_upper, advective_upper)

@inline scale_upper(upper, (inverse_density, _)) = masked_multiply(upper, inverse_density)

@inline function scale_upper((diffusive_upper, advective_upper)::Tuple, (diffusion_inverse_density, advection_inverse_density))
    return masked_multiply(diffusive_upper, diffusion_inverse_density) +
           masked_multiply(advective_upper, advection_inverse_density)
end

#####
##### Entries of a row
#####
##### An entry is masked: where its flux is zero, the inverse density may be infinite. A sweep without advection that asks once a column whether an entry
##### was zero (`AsksOnceAColumn`, in the place of the advection scheme) needs no mask, and no question whether a face lies at an end of the column.
#####

const UnmaskedOperator = DensityWeightedImplicitOperator{AsksOnceAColumn}

@inline row_entry(operator, diffusive_term, advective_term, inverse_densities) = combine_flux(operator.density, diffusive_term, advective_term, inverse_densities)
@inline row_entry(::UnmaskedOperator, diffusive_term, advective_term, (inverse_density, _)) = as_from_memory(diffusive_term * inverse_density)

@inline upper_term(operator, diffusive_upper, advective_upper) = upper_flux(operator.density, diffusive_upper, advective_upper)
@inline upper_term(::UnmaskedOperator, diffusive_upper, advective_upper) = diffusive_upper

@inline upper_entry(operator, upper, inverse_densities) = scale_upper(upper, inverse_densities)
@inline upper_entry(::UnmaskedOperator, upper, (inverse_density, _)) = as_from_memory(upper * inverse_density)

# Whether only the ends of a column can lie on or behind a boundary
@inline is_inner_column(grid, ℓx, ℓy) = false
@inline is_inner_column(grid::RectilinearGrid, ℓx, ℓy) =
    (ℓx isa Center || topology(grid, 1) === Periodic) && (ℓy isa Center || topology(grid, 2) === Periodic)

# Whether a face lies between two cells, for all faces of a column but its ends. Without masks that is known where the column is an inner one
@inline is_inner_face(operator, i, j, k, grid, ℓx, ℓy) = !peripheral_node(i, j, k, grid, ℓx, ℓy, Face())
@inline is_inner_face(::UnmaskedOperator, i, j, k, grid, ℓx, ℓy) = is_inner_column(grid, ℓx, ℓy) || !peripheral_node(i, j, k, grid, ℓx, ℓy, Face())

@inline inner_conductance(operator, conductance, is_inner) = conductance * is_inner
@inline inner_conductance(::UnmaskedOperator, conductance, is_inner) = as_from_memory(conductance * is_inner)

@inline function row_diagonal(i, j, k, grid, ℓz, args, diffusive_diagonal, advective_diagonal, inverse_densities)
    clo, K, id, ℓx, ℓy, _, Δt, clk, fields, operator, _, _, top_bc, bottom_bc, immersed_bc, ϕ_bc = args
    linear_term = _implicit_linear_coefficient(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    boundary_diagonal = boundary_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, top_bc, bottom_bc, immersed_bc, ϕ_bc)
    flux_diagonal = row_entry(operator, diffusive_diagonal, advective_diagonal, inverse_densities)
    return one(grid) - Δt * linear_term + flux_diagonal + boundary_diagonal
end

@inline center_diffusive_conductance(i, j, k, grid, ::Nothing, K, id, ℓx, ℓy, Δt, clk, fields, face_density, operator) = zero(grid)

@inline function center_diffusive_conductance(i, j, k, grid, clo, K, id, ℓx, ℓy, Δt, clk, fields, face_density, operator)
    diffusivity = total_ivd_diffusivity(i, j, k, grid, clo, K, id, ℓx, ℓy, Face(), clk, fields)
    return inner_conductance(operator, Δt * diffusivity * Δz⁻¹(i, j, k, grid, ℓx, ℓy, Face()) * face_density, is_inner_face(operator, i, j, k, grid, ℓx, ℓy))
end

@inline center_advective_face_flux(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, face_density) = (zero(grid), zero(grid), false, false)

@inline function center_advective_face_flux(i, j, k, grid, advection::AIVA, w, Δt, ℓx, ℓy, face_density)
    scheme = vertical_scheme(advection)
    wⁱ = implicit_vertical_velocity(ℓx, ℓy, i, j, k, grid, scheme, time_discretization(scheme), w)
    mass_scale = Δt * Az(i, j, k, grid, ℓx, ℓy, Face()) * face_density
    active = !peripheral_node(i, j, k, grid, ℓx, ℓy, Face())
    return mass_scale * max(wⁱ, zero(wⁱ)), mass_scale * min(wⁱ, zero(wⁱ)), active, active_advection_face(active, w)
end

@inline boundary_bottom_advection(i, j, grid, scheme, w, Δt, ℓx, ℓy, ρ) = zero(grid)

@inline function boundary_bottom_advection(i, j, grid, advection::AIVA, w, Δt, ℓx, ℓy, ρ)
    has_bottom_advection(grid, w) || return zero(grid)
    face_density = densityᶜᶜᶠ(i, j, 1, grid, ρ)
    _, downward_flux, _, active = center_advective_face_flux(i, j, 1, grid, advection, w, Δt, ℓx, ℓy, face_density)
    return downward_flux * active
end

@inline boundary_top_advection(i, j, Nz, grid, scheme, w, Δt, ℓx, ℓy, ρ) = zero(grid)

@inline function boundary_top_advection(i, j, Nz, grid, advection::AIVA, w, Δt, ℓx, ℓy, ρ)
    has_top_advection(grid, w) || return zero(grid)
    face_density = densityᶜᶜᶠ(i, j, Nz + 1, grid, ρ)
    upward_flux, _, _, active = center_advective_face_flux(i, j, Nz + 1, grid, advection, w, Δt, ℓx, ℓy, face_density)
    return upward_flux * active
end

@inline face_diffusive_conductance(i, j, k, grid, ::Nothing, K, id, ℓx, ℓy, Δt, clk, fields, cell_density) = zero(grid)

@inline function face_diffusive_conductance(i, j, k, grid, clo, K, id, ℓx, ℓy, Δt, clk, fields, cell_density)
    diffusivity = total_ivd_diffusivity(i, j, k, grid, clo, K, id, ℓx, ℓy, Center(), clk, fields)
    return Δt * diffusivity * Δz⁻¹(i, j, k, grid, ℓx, ℓy, Center()) * cell_density
end

@inline face_advective_center_flux(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, cell_density) = (zero(grid), zero(grid))

@inline function face_advective_center_flux(i, j, k, grid, advection::AIVA, w, Δt, ℓx, ℓy, cell_density)
    scheme = vertical_scheme(advection)
    wⁱ = implicit_vertical_velocityᶜᶜᶜ(i, j, k, grid, scheme, time_discretization(scheme), w)
    active = !peripheral_node(i, j, k, grid, ℓx, ℓy, Center())
    mass_scale = Δt * Az(i, j, k, grid, ℓx, ℓy, Center()) * cell_density * active
    return mass_scale * max(wⁱ, zero(wⁱ)), mass_scale * min(wⁱ, zero(wⁱ))
end

#####
##### Face-sliding column state machine: z-Center
#####

@inline function init_density_weighted_column(i, j, grid, Nz, ::Center, args)
    clo, K, id, ℓx, ℓy, _, Δt, clk, fields, operator, w, ρ = args
    scheme = operator.scheme
    initial_cursor = initial_density_cursor(operator, clo, ρ, i, j, 1, grid)
    density_stepper = Nz >= 2 ? center_density_step : center_density_end
    inverse_densities, face_densities, density_cursor =
        step_density_pair(density_stepper, operator, clo, ρ, initial_cursor, i, j, 1, grid)

    inverse_spacing = isnothing(clo) ? zero(grid) : Δz⁻¹(i, j, 1, grid, ℓx, ℓy, Center())
    inverse_volume = scheme isa AIVA ? V⁻¹(i, j, 1, grid, ℓx, ℓy, Center()) : zero(grid)
    downward_flux_below = boundary_bottom_advection(i, j, grid, scheme, w, Δt, ℓx, ℓy, ρ)

    if Nz >= 2
        conductance_above = center_diffusive_conductance(i, j, 2, grid, clo, K, id, ℓx, ℓy, Δt, clk, fields, face_densities[1], operator)
        upward_flux, downward_flux, active_face, active_diagonal =
            center_advective_face_flux(i, j, 2, grid, scheme, w, Δt, ℓx, ℓy, face_densities[2])
        upward_flux_above = upward_flux * active_diagonal
        downward_flux_above = downward_flux * active_diagonal
        upper_numerator = upper_term(operator, -conductance_above * inverse_spacing, downward_flux * active_face * inverse_volume)
    else
        conductance_above = zero(grid)
        upward_flux = zero(grid)
        upward_flux_above = boundary_top_advection(i, j, 1, grid, scheme, w, Δt, ℓx, ℓy, ρ)
        downward_flux_above = zero(grid)
        upper_numerator = upper_term(operator, zero(grid), zero(grid))
    end

    b¹ = row_diagonal(i, j, 1, grid, Center(), args,
                      inverse_spacing * conductance_above, inverse_volume * (upward_flux_above - downward_flux_below),
                      inverse_densities)
    diffusion_state = isnothing(clo) ? nothing : conductance_above
    advection_state = scheme isa AIVA ? (upward_flux, downward_flux_above) : nothing
    return b¹, zero(grid), (upper_numerator, diffusion_state, advection_state, inverse_densities, density_cursor)
end

@inline function advance_density_weighted_column(i, j, k, grid, ::Center, args, state)
    clo, K, id, ℓx, ℓy, _, Δt, clk, fields, operator, w, ρ = args
    scheme = operator.scheme
    upper_numerator, diffusion_state, advection_state, previous_inverse_densities, density_cursor = state
    inverse_densities, face_densities, next_density_cursor =
        step_density_pair(center_density_step, operator, clo, ρ, density_cursor, i, j, k, grid)

    inverse_spacing = isnothing(clo) ? zero(grid) : Δz⁻¹(i, j, k, grid, ℓx, ℓy, Center())
    inverse_volume = scheme isa AIVA ? V⁻¹(i, j, k, grid, ℓx, ℓy, Center()) : zero(grid)

    conductance_below = isnothing(clo) ? zero(grid) : diffusion_state
    upward_flux_below = scheme isa AIVA ? advection_state[1] : zero(grid)
    downward_flux_below = scheme isa AIVA ? advection_state[2] : zero(grid)

    conductance_above = center_diffusive_conductance(i, j, k + 1, grid, clo, K, id, ℓx, ℓy, Δt, clk, fields, face_densities[1], operator)
    upward_flux, downward_flux, active_face, active_diagonal =
        center_advective_face_flux(i, j, k + 1, grid, scheme, w, Δt, ℓx, ℓy, face_densities[2])
    upward_flux_above = upward_flux * active_diagonal
    downward_flux_above = downward_flux * active_diagonal

    cᵏ⁻¹ = upper_entry(operator, upper_numerator, inverse_densities)
    active_below = scheme isa AIVA ? !peripheral_node(i, j, k - 1, grid, ℓx, ℓy, Center()) : false
    aᵏ⁻¹ = row_entry(operator, -conductance_below * inverse_spacing,
                     -upward_flux_below * active_below * inverse_volume, previous_inverse_densities)
    bᵏ = row_diagonal(i, j, k, grid, Center(), args,
                      inverse_spacing * (conductance_above + conductance_below),
                      inverse_volume * (upward_flux_above - downward_flux_below), inverse_densities)

    next_upper_numerator = upper_term(operator, -conductance_above * inverse_spacing, downward_flux * active_face * inverse_volume)
    next_diffusion_state = isnothing(clo) ? nothing : conductance_above
    next_advection_state = scheme isa AIVA ? (upward_flux, downward_flux_above) : nothing
    next_state = (next_upper_numerator, next_diffusion_state, next_advection_state, inverse_densities, next_density_cursor)
    return cᵏ⁻¹, bᵏ, aᵏ⁻¹, next_state
end

@inline function finish_density_weighted_column(i, j, Nz, grid, ::Center, args, state)
    clo, _, _, ℓx, ℓy, _, Δt, _, _, operator, w, ρ = args
    scheme = operator.scheme
    upper_numerator, diffusion_state, advection_state, previous_inverse_densities, density_cursor = state
    inverse_densities, _, _ = step_density_pair(center_density_end, operator, clo, ρ, density_cursor, i, j, Nz, grid)

    inverse_spacing = isnothing(clo) ? zero(grid) : Δz⁻¹(i, j, Nz, grid, ℓx, ℓy, Center())
    inverse_volume = scheme isa AIVA ? V⁻¹(i, j, Nz, grid, ℓx, ℓy, Center()) : zero(grid)

    conductance_below = isnothing(clo) ? zero(grid) : diffusion_state
    upward_flux_below = scheme isa AIVA ? advection_state[1] : zero(grid)
    downward_flux_below = scheme isa AIVA ? advection_state[2] : zero(grid)
    upward_flux_above = boundary_top_advection(i, j, Nz, grid, scheme, w, Δt, ℓx, ℓy, ρ)

    cᴺ⁻¹ = upper_entry(operator, upper_numerator, inverse_densities)
    active_below = scheme isa AIVA ? !peripheral_node(i, j, Nz - 1, grid, ℓx, ℓy, Center()) : false
    aᴺ⁻¹ = row_entry(operator, -conductance_below * inverse_spacing,
                     -upward_flux_below * active_below * inverse_volume, previous_inverse_densities)
    bᴺ = row_diagonal(i, j, Nz, grid, Center(), args,
                      inverse_spacing * conductance_below, inverse_volume * (upward_flux_above - downward_flux_below),
                      inverse_densities)
    return cᴺ⁻¹, bᴺ, aᴺ⁻¹, zero(grid)
end

#####
##### Face-sliding column state machine: z-Face (`ρw`)
#####

@inline function face_level_step(i, j, k, grid, args, conductance_below, downward_flux_below, density_cursor, active_face)
    clo, K, id, ℓx, ℓy, _, Δt, clk, fields, operator, w, ρ = args
    scheme = operator.scheme
    inverse_densities, cell_densities, next_density_cursor =
        step_density_pair(face_density_step, operator, clo, ρ, density_cursor, i, j, k, grid)

    inverse_spacing = isnothing(clo) ? zero(grid) : Δz⁻¹(i, j, k, grid, ℓx, ℓy, Face())
    inverse_volume = scheme isa AIVA ? V⁻¹(i, j, k, grid, ℓx, ℓy, Face()) : zero(grid)

    conductance_above = face_diffusive_conductance(i, j, k, grid, clo, K, id, ℓx, ℓy, Δt, clk, fields, cell_densities[1])
    upward_flux, downward_flux = face_advective_center_flux(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, cell_densities[2])

    bᵏ = row_diagonal(i, j, k, grid, Face(), args,
                      inverse_spacing * (conductance_above + conductance_below) * active_face,
                      inverse_volume * (upward_flux - downward_flux_below) * active_face, inverse_densities)
    next_upper_numerator = upper_term(operator, -conductance_above * inverse_spacing * active_face, downward_flux * inverse_volume * active_face)
    next_diffusion_state = isnothing(clo) ? nothing : conductance_above
    next_advection_state = scheme isa AIVA ? (upward_flux, downward_flux) : nothing
    next_state = (next_upper_numerator, next_diffusion_state, next_advection_state, inverse_densities, next_density_cursor)
    return bᵏ, inverse_densities, inverse_spacing, inverse_volume, next_state
end

@inline function init_density_weighted_column(i, j, grid, Nz, ::Face, args)
    clo, K, id, ℓx, ℓy, _, Δt, clk, fields, operator, w, ρ = args
    scheme = operator.scheme
    initial_cursor = initial_density_cursor(operator, clo, ρ, i, j, 0, grid)

    if has_bottom_face_stress(grid)
        bottom_diffusion_density = isnothing(clo) ? one(grid) : densityᶜᶜᶜ(i, j, 0, grid, weighting_density(operator.density, ρ))
        bottom_advection_density = scheme isa AIVA ? densityᶜᶜᶜ(i, j, 0, grid, ρ) : one(grid)
        conductance_below = face_diffusive_conductance(i, j, 0, grid, clo, K, id, ℓx, ℓy, Δt, clk, fields, bottom_diffusion_density)
        _, downward_flux_below = face_advective_center_flux(i, j, 0, grid, scheme, w, Δt, ℓx, ℓy, bottom_advection_density)
    else
        conductance_below = zero(grid)
        downward_flux_below = zero(grid)
    end

    active_face = !peripheral_node(i, j, 1, grid, ℓx, ℓy, Face())
    b¹, _, _, _, state = face_level_step(i, j, 1, grid, args, conductance_below, downward_flux_below, initial_cursor, active_face)
    if Nz == 1
        top_inverse_densities, _, _ = step_density_pair(face_density_end, operator, clo, ρ, state[5], i, j, 1, grid)
        cᴺ = upper_entry(operator, state[1], top_inverse_densities)
    else
        cᴺ = zero(grid)
    end
    return b¹, cᴺ, state
end

@inline function advance_density_weighted_column(i, j, k, grid, ::Face, args, state)
    clo, _, _, ℓx, ℓy, _, _, _, _, operator = args
    scheme = operator.scheme
    upper_numerator, diffusion_state, advection_state, previous_inverse_densities, density_cursor = state

    conductance_below = isnothing(clo) ? zero(grid) : diffusion_state
    upward_flux_below = scheme isa AIVA ? advection_state[1] : zero(grid)
    downward_flux_below = scheme isa AIVA ? advection_state[2] : zero(grid)

    active_face = is_inner_face(operator, i, j, k, grid, ℓx, ℓy)
    bᵏ, inverse_densities, inverse_spacing, inverse_volume, next_state =
        face_level_step(i, j, k, grid, args, conductance_below, downward_flux_below, density_cursor, active_face)
    cᵏ⁻¹ = upper_entry(operator, upper_numerator, inverse_densities)
    aᵏ⁻¹ = row_entry(operator, -conductance_below * inverse_spacing * active_face,
                     -upward_flux_below * inverse_volume * active_face, previous_inverse_densities)
    return cᵏ⁻¹, bᵏ, aᵏ⁻¹, next_state
end

@inline function finish_density_weighted_column(i, j, Nz, grid, ::Face, args, state)
    clo, _, _, _, _, _, _, _, _, operator, _, ρ = args
    cᴺ⁻¹, bᴺ, aᴺ⁻¹, next_state = advance_density_weighted_column(i, j, Nz, grid, Face(), args, state)
    top_inverse_densities, _, _ = step_density_pair(face_density_end, operator, clo, ρ, next_state[5], i, j, Nz, grid)
    cᴺ = upper_entry(operator, next_state[1], top_inverse_densities)
    return cᴺ⁻¹, bᴺ, aᴺ⁻¹, cᴺ
end

#####
##### Shared right-hand-side readers and Thomas elimination helpers
#####

@inline read_rhs(i, j, k, grid, rhs::AbstractArray{<:Any, 3}, ::Center, top_upper, p, args) = @inbounds rhs[i, j, k]
@inline read_rhs(i, j, k, grid, rhs::AbstractArray{<:Any, 3}, ::Face, ::Nothing, p, args) = @inbounds rhs[i, j, k]

@inline function read_rhs(i, j, k, grid, rhs::AbstractArray{<:Any, 3}, ::Face, top_upper, p, args)
    return @inbounds rhs[i, j, k] - masked_multiply(top_upper, rhs[i, j, k + 1])
end

@inline read_rhs(i, j, k, grid, rhs::AbstractArray{<:Any, 1}, ℓz, top_upper, p, args) = @inbounds rhs[k]
@inline read_rhs(i, j, k, grid, rhs, ℓz, top_upper, p, args) = get_coefficient(i, j, k, grid, rhs, p, ZDirection(), args...)

@inline rhs_value(ϕ, rhs) = isnothing(rhs) ? ϕ : rhs
@inline first_rhs(ϕ, rhs) = isnothing(rhs) ? first(ϕ) : first(rhs)
@inline tail_rhs(rhs) = isnothing(rhs) ? nothing : Base.tail(rhs)

@inline function update_pivot!(i, j, k, t, cᵏ⁻¹, bᵏ, aᵏ⁻¹, β⁻)
    tᵏ = convert(eltype(t), cᵏ⁻¹ / β⁻)
    @inbounds t[i, j, k] = tᵏ
    return bᵏ - masked_multiply(aᵏ⁻¹, tᵏ)
end

@inline function solve_first_level!(i, j, Nz, grid, ϕ, rhs, ℓz, cᴺ, p, args, β)
    source = rhs_value(ϕ, rhs)
    f¹ = Nz == 1 ? read_rhs(i, j, 1, grid, source, ℓz, cᴺ, p, args) :
                   read_rhs(i, j, 1, grid, source, ℓz, nothing, p, args)
    ϕ⁻ = convert(eltype(ϕ), f¹ / β)
    @inbounds ϕ[i, j, 1] = ϕ⁻
    return ϕ⁻
end

@inline solve_first_level!(i, j, Nz, grid, ::Tuple{}, rhs, ℓz, cᴺ, p, args, β) = ()

@inline function solve_first_level!(i, j, Nz, grid, ϕ::Tuple, rhs, ℓz, cᴺ, p, args, β)
    ϕ⁻ = solve_first_level!(i, j, Nz, grid, first(ϕ), first_rhs(ϕ, rhs), ℓz, cᴺ, p, args, β)
    return (ϕ⁻, solve_first_level!(i, j, Nz, grid, Base.tail(ϕ), tail_rhs(rhs), ℓz, cᴺ, p, args, β)...)
end

@inline function eliminate_level!(i, j, k, grid, ϕ, rhs, ϕ⁻, ℓz, cᴺ, p, args, aᵏ⁻¹, β)
    fᵏ = read_rhs(i, j, k, grid, rhs_value(ϕ, rhs), ℓz, cᴺ, p, args)
    definitely_diagonally_dominant = abs(β) > 10 * eps(float_eltype(ϕ))
    ϕ★ = (fᵏ - masked_multiply(aᵏ⁻¹, ϕ⁻)) / β
    ϕᵏ = convert(eltype(ϕ), ifelse(definitely_diagonally_dominant, ϕ★, fᵏ))
    @inbounds ϕ[i, j, k] = ϕᵏ
    return ϕᵏ
end

@inline eliminate_level!(i, j, k, grid, ::Tuple{}, rhs, ::Tuple{}, ℓz, cᴺ, p, args, aᵏ⁻¹, β) = ()

@inline function eliminate_level!(i, j, k, grid, ϕ::Tuple, rhs, ϕ⁻::Tuple, ℓz, cᴺ, p, args, aᵏ⁻¹, β)
    ϕᵏ = eliminate_level!(i, j, k, grid, first(ϕ), first_rhs(ϕ, rhs), first(ϕ⁻), ℓz, cᴺ, p, args, aᵏ⁻¹, β)
    return (ϕᵏ, eliminate_level!(i, j, k, grid, Base.tail(ϕ), tail_rhs(rhs), Base.tail(ϕ⁻), ℓz, cᴺ, p, args, aᵏ⁻¹, β)...)
end

@inline function substitute_level!(i, j, k, ϕ, ϕ⁺, tᵏ⁺¹)
    ϕᵏ = @inbounds convert(eltype(ϕ), ϕ[i, j, k] - masked_multiply(tᵏ⁺¹, ϕ⁺))
    @inbounds ϕ[i, j, k] = ϕᵏ
    return ϕᵏ
end

@inline substitute_level!(i, j, k, ::Tuple{}, ::Tuple{}, tᵏ⁺¹) = ()

@inline function substitute_level!(i, j, k, ϕ::Tuple, ϕ⁺::Tuple, tᵏ⁺¹)
    ϕᵏ = substitute_level!(i, j, k, first(ϕ), first(ϕ⁺), tᵏ⁺¹)
    return (ϕᵏ, substitute_level!(i, j, k, Base.tail(ϕ), Base.tail(ϕ⁺), tᵏ⁺¹)...)
end

# How a GPU divides in this sweep, with the scratch in global or in local memory: by a reciprocal, with a corrected quotient. Below a
# numerator of 2⁻¹⁰⁴ (5e-32) the correction is no longer exact, so there a correctly rounded division can have another last digit.
const tridiagonal_division = (; shared_recip = :rcp_2nr_markstein_all)

@kernel function _solve_density_weighted_tridiagonal_z!(ϕ, rhs, t, grid, p, ℓz, args)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    β, cᴺ, state = init_density_weighted_column(i, j, grid, Nz, ℓz, args)
    ϕ⁻ = solve_first_level!(i, j, Nz, grid, ϕ, rhs, ℓz, cᴺ, p, args, β)

    if Nz >= 2
        for k = 2:(Nz - 1)
            cᵏ⁻¹, bᵏ, aᵏ⁻¹, state = advance_density_weighted_column(i, j, k, grid, ℓz, args, state)
            β = update_pivot!(i, j, k, t, cᵏ⁻¹, bᵏ, aᵏ⁻¹, β)
            ϕ⁻ = eliminate_level!(i, j, k, grid, ϕ, rhs, ϕ⁻, ℓz, nothing, p, args, aᵏ⁻¹, β)
        end

        cᴺ⁻¹, bᴺ, aᴺ⁻¹, cᴺ = finish_density_weighted_column(i, j, Nz, grid, ℓz, args, state)
        β = update_pivot!(i, j, Nz, t, cᴺ⁻¹, bᴺ, aᴺ⁻¹, β)
        ϕ⁺ = eliminate_level!(i, j, Nz, grid, ϕ, rhs, ϕ⁻, ℓz, cᴺ, p, args, aᴺ⁻¹, β)

        for k = (Nz - 1):-1:1
            tᵏ⁺¹ = @inbounds t[i, j, k + 1]
            ϕ⁺ = substitute_level!(i, j, k, ϕ, ϕ⁺, tᵏ⁺¹)
        end
    end
end

#####
##### The same rows for the sweep of Oceananigans in local memory
#####

# The systems of a `DensityWeightedImplicitSolver` for `solve_columns_locally!`; `f` is a right-hand side or a tuple of them
struct DensityWeightedColumns{F, P, A}
    f :: F
    p :: P
    args :: A
end

Adapt.@adapt_structure DensityWeightedColumns

Solvers.with_right_hand_side(columns::DensityWeightedColumns, f) = DensityWeightedColumns(f, columns.p, columns.args)

# The arguments are those of Oceananigans' implicit diffusion, with a `DensityWeightedImplicitOperator` as the advection scheme
const lower_diagonal = VerticallyImplicitDiffusionLowerDiagonal()

Solvers.computes_rows_ahead(columns::DensityWeightedColumns) =
    Solvers.computes_rows_ahead(lower_diagonal, VerticallyImplicitDiffusionDiagonal(), VerticallyImplicitDiffusionUpperDiagonal(), columns.args...)

@inline read_all_rhs(i, j, k, grid, f, cᴺ, p, args) = read_rhs(i, j, k, grid, f, args[6], cᴺ, p, args)
@inline read_all_rhs(i, j, k, grid, f::Tuple, cᴺ, p, args) = map(f -> read_all_rhs(i, j, k, grid, f, cᴺ, p, args), f)

@inline function Solvers.first_row(i, j, grid, columns::DensityWeightedColumns)
    args = columns.args
    b¹, _, state = init_density_weighted_column(i, j, grid, size(grid, 3), args[6], args)
    return (b¹, read_all_rhs(i, j, 1, grid, columns.f, nothing, columns.p, args)), state
end

@inline function Solvers.next_rows(i, j, k, grid, columns::DensityWeightedColumns, state, ::Val{N}, at_top) where N
    f = adapt(LoadLevels{N + 1}(i, j, k), columns.f)
    args = load_arguments(i, j, k - 1, lower_diagonal, columns.args, Val(N + 2))
    return density_weighted_rows(i, j, k, load_spacings(i, j, k - 1, grid, Val(N + 2)), f, columns.p, args, state, Val(N), at_top)
end

# `x` as a value of its own. The compiler fuses a sum with the product that it sees next to it. In the loops of the other kernels it doesn't see that a flux
# of the level below is one, in the rows of several levels it would. The choice is gone in the machine code.
@inline rounded(x) = x
@inline rounded(x::AbstractFloat) = ifelse(Base.compilerbarrier(:const, true), x, zero(x))
@inline rounded(x::Tuple) = map(rounded, x)

@inline density_weighted_rows(i, j, k, grid, f, p, args, state, ::Val{0}, at_top) = (), state

@inline function density_weighted_rows(i, j, k, grid, f, p, args, state, ::Val{1}, ::Val{true})
    cᴺ⁻¹, bᴺ, aᴺ⁻¹, cᴺ = finish_density_weighted_column(i, j, k, grid, args[6], args, rounded(state))
    return ((cᴺ⁻¹, bᴺ, aᴺ⁻¹, read_all_rhs(i, j, k, grid, f, cᴺ, p, args)),), nothing
end

@inline function density_weighted_rows(i, j, k, grid, f, p, args, state, ::Val{N}, at_top) where N
    cᵏ⁻¹, bᵏ, aᵏ⁻¹, state = advance_density_weighted_column(i, j, k, grid, args[6], args, rounded(state))
    row = (cᵏ⁻¹, bᵏ, aᵏ⁻¹, read_all_rhs(i, j, k, grid, f, nothing, p, args))
    rows, state = density_weighted_rows(i, j, k + 1, grid, f, p, args, state, Val(N - 1), at_top)
    return (row, rows...), state
end

function Solvers.solve!(ϕ, solver::DensityWeightedImplicitSolver, rhs,
                        clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                        operator::DensityWeightedImplicitOperator, w, ρ,
                        top_bc, bottom_bc, immersed_bc, ϕ_bc, args...)
    grid = solver.grid
    if grid isa ZFlatGrid || !supports_face_sliding(clo)
        return invoke(Solvers.solve!, Tuple{Any, BatchedTridiagonalSolver, Any, Vararg{Any}},
                      ϕ, solver, rhs, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                      operator, w, ρ, top_bc, bottom_bc, immersed_bc, ϕ_bc, args...)
    end

    if ϕ isa Tuple || rhs isa Tuple
        ϕ isa Tuple && rhs isa Tuple && length(ϕ) == length(rhs) ||
            throw(ArgumentError("Solution and right-hand-side arguments must both be tuples of the same length."))
        isempty(ϕ) && return nothing
    end

    # Pass `nothing` for in-place solves so array metadata is not duplicated in GPU parameter space.
    rhs_argument = rhs === ϕ ? nothing : rhs
    solver_arguments = (clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, operator, w, ρ,
                        top_bc, bottom_bc, immersed_bc, ϕ_bc, args...)
    systems = (DensityWeightedColumns(rhs, solver.parameters, solver_arguments),)
    solve_columns_locally!((ϕ,), systems, grid; hints = tridiagonal_division) && return nothing

    launch!(architecture(solver), grid, :xy, _solve_density_weighted_tridiagonal_z!,
            ϕ, rhs_argument, solver.t, grid, solver.parameters, ℓz, solver_arguments)
    return nothing
end
