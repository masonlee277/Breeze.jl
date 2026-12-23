#####
##### Several fields per column thread for `BatchedTridiagonalSolver` systems
#####
##### The per-stage implicit steps solve several fields, each with its own coefficient arguments, with
##### one column thread sweeping all of them (`solve_tridiagonal_columns_in_place!`): the Thomas
##### recurrence makes level k depend on level k ∓ 1, so a column sweep's run time is the length of
##### that dependency chain, and interleaving several independent chains hides it.
#####
##### TODO: move upstream as an option of `BatchedTridiagonalSolver` that solves a tuple of fields per
##### thread, each with its own coefficient arguments and `t` scratch, with the arguments they have in
##### common passed once.
#####

using Oceananigans.Architectures: architecture as architecture_of
using Oceananigans.Grids: Center, Face, ZDirection, ZFlatGrid
using Oceananigans.Solvers: Solvers, BatchedTridiagonalSolver, LoadLevels, float_eltype, get_coefficient, load_levels, load_spacings, masked_multiply,
                            solve_columns_locally!

using Breeze.AtmosphereModels:
    DensityWeightedColumns,
    DensityWeightedImplicitOperator,
    DensityWeightedImplicitSolver,
    supports_face_sliding,
    init_density_weighted_column,
    advance_density_weighted_column,
    finish_density_weighted_column,
    first_rhs,
    tail_rhs,
    update_pivot!,
    solve_first_level!,
    eliminate_level!

@inline function is_face_sliding_column(args::Tuple)
    return length(args) >= 16 && args[10] isa DensityWeightedImplicitOperator && supports_face_sliding(args[1])
end

@inline all_face_sliding_columns(::Tuple{}, arguments, shared, ::Tuple{}) = true

@inline function all_face_sliding_columns(ϕ::Tuple, arguments, shared, specific::Tuple)
    return is_face_sliding_column(arguments(shared, first(specific), first(ϕ))) &&
           all_face_sliding_columns(Base.tail(ϕ), arguments, shared, Base.tail(specific))
end

# Lazy right-hand side `u⁰ + Δt * G` evaluated on the fly during a vertical tridiagonal solve,
# fusing the explicit RK3 scalar substep into the implicit solve without writing `u` to memory first.
struct RK3RHS{U, G, T}
    u⁰ :: U
    G :: G
    Δt :: T
end

Adapt.adapt_structure(to, rhs::RK3RHS) = RK3RHS(adapt(to, rhs.u⁰), adapt(to, rhs.G), adapt(to, rhs.Δt))

@regional RK3RHS

@inline function Solvers.get_coefficient(i, j, k, grid, rhs::RK3RHS, p, direction, args...)
    return @inbounds convert(eltype(rhs.u⁰), rhs.u⁰[i, j, k] + rhs.Δt * rhs.G[i, j, k])
end

# The systems of `solve_tridiagonal_columns_in_place!` for Oceananigans' sweep in local memory
struct ColumnBatch{U, F, P, R, S, C}
    ϕ :: U
    f :: F
    p :: P
    arguments :: R
    shared :: S
    specific :: C
end

Adapt.@adapt_structure ColumnBatch

@inline Solvers.tuple_of_systems(batch::ColumnBatch) =
    map((ϕ, f, specific) -> DensityWeightedColumns(f, batch.p, batch.arguments(batch.shared, specific, ϕ)), batch.ϕ, batch.f, batch.specific)

# All that the rows of the batch read, and what they have in common once. At faces in x or y they read neighbors, too
@inline function Solvers.load_rows(i, j, k, grid, batch::ColumnBatch, ::Val{N}) where N
    load(x, ℓx, ℓy) = load_levels(i, j, k - 2, x, ℓx, ℓy, Val(N + 3))
    columns = batch.specific
    (; closure_fields, density) = batch.shared
    closure_fields = load(closure_fields, any_face(map(column -> column.ℓx, columns)...), any_face(map(column -> column.ℓy, columns)...))
    shared = merge(batch.shared, (; closure_fields, density = load(density, Center(), Center())))
    specific = map(column -> merge(column, (; w = load(column.w, column.ℓx, column.ℓy))), columns)
    f = adapt(LoadLevels{N + 1}(i, j, k), batch.f)
    return load_spacings(i, j, k - 2, grid, Val(N + 3)), ColumnBatch(batch.ϕ, f, batch.p, batch.arguments, shared, specific)
end

@inline any_face(::Center) = Center()
@inline any_face(::Face, others...) = Face()
@inline any_face(::Center, others...) = any_face(others...)

# Solve the z-direction tridiagonal systems of `solver` for the tuple of fields `ϕ` in one kernel
# sweeping all of them per column thread; `rhs[n]` (defaulting to `ϕ[n]`) is the right-hand side
# on entry and `ϕ[n]` is the solution on return. The coefficient arguments of system `n` are
# `arguments(shared, specific[n], ϕ[n])`: `shared` is passed to the kernel once so its argument
# size does not grow with every field.
function solve_tridiagonal_columns_in_place!(ϕ::Tuple, solver::BatchedTridiagonalSolver, scratch::Tuple,
                                             arguments::F, shared, specific::Tuple, rhs::Tuple = ϕ) where F
    length(rhs) == length(ϕ) ||
        throw(ArgumentError("Solution and right-hand-side tuples must have the same length."))
    isempty(ϕ) && return nothing

    grid = solver.grid
    arch = architecture_of(grid)
    t = ntuple(n -> scratch[n], length(ϕ))
    rhs_argument = rhs === ϕ ? nothing : rhs

    if solver isa DensityWeightedImplicitSolver &&
       !(grid isa ZFlatGrid) &&
       all_face_sliding_columns(ϕ, arguments, shared, specific)
        solve_columns_locally!(ϕ, ColumnBatch(ϕ, rhs, solver.parameters, arguments, shared, specific), grid) && return nothing
        launch!(arch, grid, :xy, _solve_density_weighted_columns_in_place_z!,
                ϕ, rhs_argument, t, grid, solver.parameters, arguments, shared, specific)
    else
        launch!(arch, grid, :xy, _solve_tridiagonal_columns_in_place_z!, ϕ, rhs_argument, t,
                solver.a, solver.b, solver.c, grid, solver.parameters, arguments, shared, specific,
                ZDirection())
    end
    return nothing
end

#####
##### Face-sliding sweep for tuples of `DensityWeightedImplicitOperator` columns
#####

@kernel function _solve_density_weighted_columns_in_place_z!(ϕ, rhs, t, grid, p, arguments, shared, specific)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    pivots, states = init_density_weighted_columns!(i, j, grid, Nz, ϕ, rhs, p, arguments, shared, specific)

    if Nz >= 2
        for k = 2:(Nz - 1)
            pivots, states = advance_density_weighted_columns!(i, j, k, grid, ϕ, rhs, t, p, arguments, shared, specific,
                                                               pivots, states)
        end

        solutions = finish_density_weighted_columns!(i, j, Nz, grid, ϕ, rhs, t, p, arguments, shared, specific,
                                                     pivots, states)

        for k = (Nz - 1):-1:1
            solutions = substitute_rows!(i, j, k, ϕ, t, solutions)
        end
    end
end

@inline init_density_weighted_columns!(i, j, grid, Nz, ::Tuple{}, rhs, p, arguments, shared, ::Tuple{}) = (), ()

@inline function init_density_weighted_columns!(i, j, grid, Nz, ϕ::Tuple, rhs, p, arguments, shared, specific::Tuple)
    ϕ₁ = first(ϕ)
    args = arguments(shared, first(specific), ϕ₁)
    ℓz = args[6]
    β¹, cᴺ, state = init_density_weighted_column(i, j, grid, Nz, ℓz, args)
    ϕ⁻ = solve_first_level!(i, j, Nz, grid, ϕ₁, first_rhs(ϕ, rhs), ℓz, cᴺ, p, args, β¹)
    rest_pivots, rest_states = init_density_weighted_columns!(i, j, grid, Nz, Base.tail(ϕ), tail_rhs(rhs), p,
                                                              arguments, shared, Base.tail(specific))
    return ((β¹, ϕ⁻), rest_pivots...), (state, rest_states...)
end

@inline advance_density_weighted_columns!(i, j, k, grid, ::Tuple{}, rhs, ::Tuple{}, p, arguments, shared, ::Tuple{}, ::Tuple{}, ::Tuple{}) = (), ()

@inline function advance_density_weighted_columns!(i, j, k, grid, ϕ::Tuple, rhs, t::Tuple, p, arguments, shared, specific::Tuple,
                                                   pivots::Tuple, states::Tuple)
    ϕ₁ = first(ϕ)
    β⁻, ϕ⁻ = first(pivots)
    args = arguments(shared, first(specific), ϕ₁)
    ℓz = args[6]
    cᵏ⁻¹, bᵏ, aᵏ⁻¹, next_state = advance_density_weighted_column(i, j, k, grid, ℓz, args, first(states))
    βᵏ = update_pivot!(i, j, k, first(t), cᵏ⁻¹, bᵏ, aᵏ⁻¹, β⁻)
    ϕᵏ = eliminate_level!(i, j, k, grid, ϕ₁, first_rhs(ϕ, rhs), ϕ⁻, ℓz, nothing, p, args, aᵏ⁻¹, βᵏ)
    rest_pivots, rest_states = advance_density_weighted_columns!(i, j, k, grid, Base.tail(ϕ), tail_rhs(rhs), Base.tail(t), p,
                                                                 arguments, shared, Base.tail(specific),
                                                                 Base.tail(pivots), Base.tail(states))
    return ((βᵏ, ϕᵏ), rest_pivots...), (next_state, rest_states...)
end

@inline finish_density_weighted_columns!(i, j, Nz, grid, ::Tuple{}, rhs, ::Tuple{}, p, arguments, shared, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()

@inline function finish_density_weighted_columns!(i, j, Nz, grid, ϕ::Tuple, rhs, t::Tuple, p, arguments, shared, specific::Tuple,
                                                  pivots::Tuple, states::Tuple)
    ϕ₁ = first(ϕ)
    β⁻, ϕ⁻ = first(pivots)
    args = arguments(shared, first(specific), ϕ₁)
    ℓz = args[6]
    cᴺ⁻¹, bᴺ, aᴺ⁻¹, cᴺ = finish_density_weighted_column(i, j, Nz, grid, ℓz, args, first(states))
    βᴺ = update_pivot!(i, j, Nz, first(t), cᴺ⁻¹, bᴺ, aᴺ⁻¹, β⁻)
    ϕᴺ = eliminate_level!(i, j, Nz, grid, ϕ₁, first_rhs(ϕ, rhs), ϕ⁻, ℓz, cᴺ, p, args, aᴺ⁻¹, βᴺ)
    return (ϕᴺ, finish_density_weighted_columns!(i, j, Nz, grid, Base.tail(ϕ), tail_rhs(rhs), Base.tail(t), p,
                                                 arguments, shared, Base.tail(specific),
                                                 Base.tail(pivots), Base.tail(states))...)
end

#####
##### Generic sweep for arbitrary `BatchedTridiagonalSolver` systems
#####

@kernel function _solve_tridiagonal_columns_in_place_z!(ϕ, rhs, t, sa, sb, sc, grid, p, arguments, shared, specific, direction)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    # (βᵏ, ϕ⁻) of each field: the pivot and the solution of the level just solved
    pivots = first_rows!(i, j, ϕ, rhs, sb, grid, p, arguments, shared, specific, direction)

    if Nz >= 2
        for k = 2:Nz
            rows = load_rows(i, j, k, ϕ, rhs, sa, sb, sc, grid, p, arguments, shared, specific, direction)
            pivots = eliminate_rows!(i, j, k, ϕ, t, pivots, rows)
        end

        solutions = last_solutions(pivots)
        for k = Nz-1:-1:1
            solutions = substitute_rows!(i, j, k, ϕ, t, solutions)
        end
    end
end

# Row 1 of each system; the diagonal is evaluated before `ϕ[i, j, 1]` is overwritten.
@inline first_rows!(i, j, ::Tuple{}, rhs, sb, grid, p, arguments, shared, ::Tuple{}, direction) = ()

@inline function first_rows!(i, j, ϕ::Tuple, rhs, sb, grid, p, arguments, shared, specific::Tuple, direction)
    ϕ₁ = first(ϕ)
    args = arguments(shared, first(specific), ϕ₁)
    β¹ = get_coefficient(i, j, 1, grid, sb, p, direction, args...)
    f¹ = get_coefficient(i, j, 1, grid, first_rhs(ϕ, rhs), p, direction, args...)
    ϕ⁻ = convert(eltype(ϕ₁), f¹ / β¹)
    @inbounds ϕ₁[i, j, 1] = ϕ⁻
    return ((β¹, ϕ⁻), first_rows!(i, j, Base.tail(ϕ), tail_rhs(rhs), sb, grid, p, arguments, shared, Base.tail(specific), direction)...)
end

# (cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ) of row k of each system: every load of the level, before any of its stores.
@inline load_rows(i, j, k, ::Tuple{}, rhs, sa, sb, sc, grid, p, arguments, shared, ::Tuple{}, direction) = ()

@inline function load_rows(i, j, k, ϕ::Tuple, rhs, sa, sb, sc, grid, p, arguments, shared, specific::Tuple, direction)
    ϕ₁ = first(ϕ)
    args = arguments(shared, first(specific), ϕ₁)
    cᵏ⁻¹ = get_coefficient(i, j, k-1, grid, sc, p, direction, args...)
    bᵏ   = get_coefficient(i, j, k,   grid, sb, p, direction, args...)
    aᵏ⁻¹ = get_coefficient(i, j, k-1, grid, sa, p, direction, args...)
    fᵏ   = get_coefficient(i, j, k,   grid, first_rhs(ϕ, rhs), p, direction, args...)
    return ((cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ),
            load_rows(i, j, k, Base.tail(ϕ), tail_rhs(rhs), sa, sb, sc, grid, p, arguments, shared, Base.tail(specific), direction)...)
end

# Forward elimination of row k of each system, as in `_solve_tridiagonal_in_place_z!`.
@inline eliminate_rows!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()

@inline function eliminate_rows!(i, j, k, ϕ::Tuple, t::Tuple, pivots::Tuple, rows::Tuple)
    ϕ₁ = first(ϕ)
    t₁ = first(t)
    βᵏ⁻¹, ϕ⁻ = first(pivots)
    cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ = first(rows)
    tᵏ = convert(eltype(t₁), cᵏ⁻¹ / βᵏ⁻¹)
    βᵏ = bᵏ - masked_multiply(aᵏ⁻¹, tᵏ)
    # As in Oceananigans: elide the update where the system is not diagonally dominant.
    definitely_diagonally_dominant = abs(βᵏ) > 10 * eps(float_eltype(ϕ₁))
    ϕ★ = (fᵏ - masked_multiply(aᵏ⁻¹, ϕ⁻)) / βᵏ
    ϕᵏ = convert(eltype(ϕ₁), ifelse(definitely_diagonally_dominant, ϕ★, fᵏ))
    @inbounds t₁[i, j, k] = tᵏ
    @inbounds ϕ₁[i, j, k] = ϕᵏ
    return ((βᵏ, ϕᵏ), eliminate_rows!(i, j, k, Base.tail(ϕ), Base.tail(t), Base.tail(pivots), Base.tail(rows))...)
end

@inline last_solutions(::Tuple{}) = ()
@inline last_solutions(pivots::Tuple) = (last(first(pivots)), last_solutions(Base.tail(pivots))...)

# Back substitution of row k of each system, carrying the solution of row k + 1.
@inline substitute_rows!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()

@inline function substitute_rows!(i, j, k, ϕ::Tuple, t::Tuple, solutions::Tuple)
    ϕ₁ = first(ϕ)
    t₁ = first(t)
    ϕᵏ = @inbounds convert(eltype(ϕ₁), ϕ₁[i, j, k] - masked_multiply(t₁[i, j, k+1], first(solutions)))
    @inbounds ϕ₁[i, j, k] = ϕᵏ
    return (ϕᵏ, substitute_rows!(i, j, k, Base.tail(ϕ), Base.tail(t), Base.tail(solutions))...)
end
