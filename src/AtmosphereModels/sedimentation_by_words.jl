#####
##### The explicit sedimentation of the condensate content, only at levels where something falls
#####
##### Where a word for each line and face says how fast something falls (`FastestFalls`), a warp goes up its line of columns, loads the
##### words of six levels at once, and visits only levels with a fall. The fluxes through the upper face are those through the lower face of
##### the next level and stay in registers. A level behind one that wasn't visited has nothing falling through its lower face. Each flux and
##### each sum is the same function of the same values as in `sedimentation_tendency`, in the same order.

using Oceananigans.Advection: visit_set_levels
using Oceananigans.Grids: AbstractUnderlyingGrid
using Oceananigans.Operators: V⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶠ
using Oceananigans.Utils: BOUND_BITS, LARGEST_CODE, KernelParameters, highest_level, launch!, levels_with_any, lowest_level_has,
                           nonzero_bounds_of_levels, nonzero_codes, number_of_levels, one_level_up

# Whether `loaded_sedimentation_face_fluxes` knows the scheme that transports a condensate
loads_whole_face(advection) = false
function loaded_sedimentation_face_fluxes end

# Held off: with `false`, listing `F232` in the environment variable `AEOLUS_INFRA_ENABLE` changes nothing. With `true` it turns the visits on,
# and whoever makes a `FastestFalls` gives it words for six levels above the uppermost cell, with the level last in memory: a warp takes six
# of them as fast in both orders, and the kernels that write or ask them level by level are faster with that one
goes_up_by_words() = false
goes_up_by_words(grid) = goes_up_by_words() && switched_on("F232") && grid isa AbstractUnderlyingGrid
visits_falling_levels(grid, falls, condensates, speeds, FT) = false
visits_falling_levels(grid, falls::FastestFalls{M}, condensates, speeds, FT) where M =
    goes_up_by_words(grid) && allow_sparse_branches(FT) && number_of_levels(falls.words) >= size(grid, 3) + BOUND_BITS &&
    all(c -> loads_whole_face(c.advection) && any(w -> w === c.velocity, speeds[1:M]), condensates)

function launch_falling_levels!(G, model, falls::FastestFalls{M}, condensates, speeds, wᵗ, args...) where M
    grid, parts = model.grid, 2      # (halves of the columns are twice as many groups)
    launch!(grid.architecture, grid, KernelParameters((size(grid)[1:2]..., parts), (0, 0, 0)), _visit_falling_levels!,
            G, grid, Val(parts), falls, condensates, condensate_speed_numbers(falls, condensates, speeds), speeds[1:M], wᵗ, args...;
            workgroup = Val((32, 4)), maxregs = 64)
    return nothing
end

@kernel function _visit_falling_levels!(G, grid, ::Val{parts}, falls::FastestFalls{M}, condensates, numbers, speeds, wᵗ,
                                        formulation, dynamics, constants, microphysics, microphysical_fields,
                                        specific_prognostic_moisture, temperature) where {parts, M}
    i, j, part = @index(Global, NTuple)
    args = (grid, condensates, numbers, speeds, wᵗ, formulation, dynamics, constants, microphysics, microphysical_fields,
            specific_prognostic_moisture, temperature)
    k₀ = (part - 1) * cld(size(grid, 3), parts)                       # this part begins above this level
    levels = min(cld(size(grid, 3), parts), size(grid, 3) - k₀)
    below = highest_level(nonzero_codes(fastest_fall(falls, i, j, k₀ + 1), Val(M)), Val(M))
    F = lowest_fluxes(condensates, numbers, below, i, j, k₀ + 1, grid, speeds, wᵗ)
    for first_level in 0:BOUND_BITS:(levels - 1)
        k₁ = k₀ + first_level
        above = nonzero_bounds_of_levels(ntuple(l -> (@inline; fastest_fall(falls, i, j, k₁ + l + 1)), Val(BOUND_BITS)), Val(M))
        falling = above | one_level_up(above, Val(M)) | below
        below = highest_level(above, Val(M))
        visited = levels_with_any(falling, Val(M)) & (LARGEST_CODE >> max(BOUND_BITS - (levels - first_level), 0))
        F = visit_set_levels((k, F⁻) -> (@inline; visit_falling_level!(G, i, j, k, falling >> (k - k₁ - 1), F⁻, args...)), F, visited, k₁)
    end
end

# `falling` begins at this level (`lowest_level_has`): what falls through one of its two faces
@inline function visit_falling_level!(G, i, j, k, falling, F⁻, grid, condensates, numbers, speeds, wᵗ, formulation, dynamics, constants, args...)
    ρ, ρᵈ = total_density(dynamics), continuity_density(dynamics)
    wᵗ⁻, wᵗ⁺ = @inbounds wᵗ[i, j, k], wᵗ[i, j, k + 1]
    wˢ⁻, wˢ⁺ = speeds_at_face(i, j, k, falling, speeds), speeds_at_face(i, j, k + 1, falling, speeds)
    G⁰, ρᵈ⁰ = @inbounds G[i, j, k], ρᵈ[i, j, k]
    content_arguments = (grid, formulation, dynamics, constants, args...)
    c⁰ = condensate_content(i, j, k, content_arguments...)
    h⁻ = ifelse(k == 1, c⁰.h, condensate_enthalpy(i, j, k - 1, content_arguments...))
    h⁺ = ifelse(k == size(grid, 3), c⁰.h, condensate_enthalpy(i, j, k + 1, content_arguments...))
    Φ⁻ = lower_content_flux(condensates, numbers, F⁻, wˢ⁻, wᵗ⁻, h⁻, c⁰, grid)
    F⁺, Φ⁺ = upper_fluxes(condensates, numbers, falling, i, j, k + 1, grid, wˢ⁺, wᵗ⁺, c⁰, h⁺)
    tendency = -(ρᵈ⁰ / densityᶜᶜᶜ(i, j, k, grid, ρ) * V⁻¹ᶜᶜᶜ(i, j, k, grid) *
                 (densityᶜᶜᶠ(i, j, k + 1, grid, ρ) * Φ⁺ - densityᶜᶜᶠ(i, j, k, grid, ρ) * Φ⁻))
    falls_here = reduce(|, map(w -> w != 0, (wˢ⁻..., wˢ⁺...)))
    @inbounds G[i, j, k] = ifelse(falls_here, G⁰ + tendency, G⁰)
    return F⁺
end

@inline speeds_at_face(i, j, k, falling, speeds::NTuple{M, Any}) where M =
    map((w, n) -> (@inline; lowest_level_has(falling, n) ? @inbounds(w[i, j, k]) : zero(eltype(w))), speeds, ntuple(Val, Val(M)))

# The fluxes `(F(wᵗ + wˢ), F(wᵗ))` of one condensate through a face
@inline face_fluxes(i, j, k, grid, condensate, wˢ, wᵗ) =
    loaded_sedimentation_face_fluxes(i, j, k, grid, condensate.advection, wˢ, wᵗ, condensate.specific_humidity, Δz⁻¹ᶜᶜᶠ(i, j, k, grid))

@inline lowest_fluxes(::Tuple{}, args...) = ()
@inline function lowest_fluxes(condensates::Tuple, numbers::Tuple{Val{n}, Vararg}, falling, i, j, k, grid, speeds, wᵗ) where n
    F = lowest_level_has(falling, Val(n)) ? face_fluxes(i, j, k, grid, first(condensates), @inbounds(speeds[n][i, j, k]), @inbounds(wᵗ[i, j, k])) :
                                       (zero(grid), zero(grid))
    return (F, lowest_fluxes(Base.tail(condensates), Base.tail(numbers), falling, i, j, k, grid, speeds, wᵗ)...)
end

# The content that the fluxes from the level below carry. (Without a flux nothing is added, where `sedimentation_tendency` adds 0 x content)
@inline lower_content_flux(::Tuple{}, args...) = zero(last(args))
@inline function lower_content_flux(condensates::Tuple, numbers::Tuple{Val{n}, Vararg}, F, wˢ, wᵗ, h⁻, c⁰, grid) where n
    rest = lower_content_flux(Base.tail(condensates), Base.tail(numbers), Base.tail(F), wˢ, wᵗ, h⁻, c⁰, grid)
    all(iszero, first(F)) && return rest
    f = first(condensates).liquid_fraction[]
    h⁰ = liquid_fraction_content(f, c⁰.h)
    return content_flux(first(F), @inbounds(wˢ[n]), wᵗ, f, c⁰, h⁰, liquid_fraction_content(f, h⁻), h⁰) + rest
end

# The fluxes through the upper face, for the level above, and the content that they carry
@inline upper_fluxes(::Tuple{}, numbers, falling, i, j, k, grid, args...) = (), zero(grid)
@inline function upper_fluxes(condensates::Tuple, numbers::Tuple{Val{n}, Vararg}, falling, i, j, k, grid, wˢ, wᵗ, c⁰, h⁺) where n
    Fs, rest = upper_fluxes(Base.tail(condensates), Base.tail(numbers), falling, i, j, k, grid, wˢ, wᵗ, c⁰, h⁺)
    lowest_level_has(falling, Val(n)) || return ((zero(grid), zero(grid)), Fs...), rest
    F = face_fluxes(i, j, k, grid, first(condensates), @inbounds(wˢ[n]), wᵗ)
    all(iszero, F) && return (F, Fs...), rest
    f = first(condensates).liquid_fraction[]
    h⁰ = liquid_fraction_content(f, c⁰.h)
    return (F, Fs...), content_flux(F, @inbounds(wˢ[n]), wᵗ, f, c⁰, h⁰, h⁰, liquid_fraction_content(f, h⁺)) + rest
end

# As `condensate_content_flux`, from velocities that are loaded already
@inline function content_flux(F, wˢ, wᵗ, f, c⁰, h, h_below, h_above)
    χ = liquid_fraction_content(f, c⁰.χ)
    return delivered_content(wᵗ + wˢ, χ, c⁰.∂φ∂h, h, h_below, h_above) * F[1] - delivered_content(wᵗ, χ, c⁰.∂φ∂h, h, h_below, h_above) * F[2]
end
