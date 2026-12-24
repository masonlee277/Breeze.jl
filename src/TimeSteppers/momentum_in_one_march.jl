#####
##### The implicit solve of the momenta, and the velocities, in one march up the columns
#####
##### `march_columns!` finishes each level of the momenta on its way up, so it divides it by the density at once: these are the velocities
##### that `update_state!` would compute from the solution. It solves without implicit vertical advection, which is zero in most columns,
##### and a column in which it may not be solves its whole systems again. For that the right-hand sides have to last, so the end of the
##### stage stores the momenta in fields that the next stage fills before it reads them.
#####

using Adapt: Adapt
using Oceananigans.Advection: AdaptiveImplicitVerticalAdvection, Centered, exceeds_explicit_limit
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: Bounded, Periodic, XYRegularRG, topology
using Oceananigans.Operators: Δz⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶠ
using Oceananigans.Solvers: AsksOnceAColumn, can_march_columns, march_columns!, marches_columns
using Oceananigans.TimeSteppers: time_discretization
using Oceananigans.Utils: reciprocal_is_exact
using Breeze.AtmosphereModels: CheckedDensity, DensityWeightedColumns, DensityWeightedImplicitOperator, DensityWeightedImplicitSolver, boundary_condition_args,
                               face_densities, prepare_cow_write!
using Breeze.CompressibleEquations: ColumnBatch, builds_scalar_tendencies_before_loop, ends_in_one_launch, field_data,
                                    implicit_step_arguments, implicit_step_column

# (the end of the stage reads none of them)
borrowed_momentum(substepper) = (ρu = substepper.density_potential_temperature_predictor,
                                 ρv = substepper.scaled_thermodynamic_tendency,
                                 ρw = substepper.slow_vertical_momentum_tendency)

# Whether a scheme takes the vertical velocity beside a momentum as the average of two values
averages_two_velocities(scheme) = hasproperty(scheme, :advecting_velocity_scheme) && averages_two_velocities(scheme.advecting_velocity_scheme)
averages_two_velocities(::Centered{1}) = true

# The two values are at the same face in cells beside each other, or for ρw at the two faces of a cell. So this asks for the largest of
# those that a row at face `k` could average, with the smallest spacing that it could belong to, and a margin for how the average is rounded
@inline function advection_of_momentum_may_be_implicit(i, j, k, grid, w, discretization)
    wᵐᵃˣ = @inbounds max(abs(w[i, j, k]), abs(w[i-1, j, k]), abs(w[i, j-1, k]))
    Δz⁻¹ = max(Δz⁻¹ᶜᶜᶠ(i, j, k, grid), Δz⁻¹ᶜᶜᶜ(i, j, k-1, grid), Δz⁻¹ᶜᶜᶜ(i, j, k, grid))
    return exceeds_explicit_limit(wᵐᵃˣ, Δz⁻¹ * (1 + 8eps(Δz⁻¹)), discretization)
end

# The rows with `AsksOnceAColumn` divide by the density of a cell, or by the mean of two, without asking for its range. So the question does
@inline is_checked(i, j, k, ::Nothing) = true
@inline is_checked(i, j, k, density) = @inbounds reciprocal_is_exact(density[i, j, k])
@inline march_differs(i, j, k, grid, w, discretization, density) =
    advection_of_momentum_may_be_implicit(i, j, k, grid, w, discretization) | !(is_checked(i, j, k - 1, density) & is_checked(i, j, k, density))

# The same systems without implicit advection. With a `density` (`F216`), all of them get it from here, so that a kernel sees that it is the same
# one, and their rows have no masks: the march notices a zero entry whose sign matters. The tenth argument is the advection, see
# `implicit_step_arguments`
struct WithoutImplicitAdvection{D} <: Function
    density :: D
end

Adapt.@adapt_structure WithoutImplicitAdvection

@inline (without::WithoutImplicitAdvection)(columns::DensityWeightedColumns) =
    with_operator(columns, DensityWeightedImplicitOperator(AsksOnceAColumn(), CheckedDensity(without.density)))
@inline (::WithoutImplicitAdvection{Nothing})(columns::DensityWeightedColumns) =
    with_operator(columns, DensityWeightedImplicitOperator(nothing, columns.args[10].density))
@inline with_operator(columns, operator) = DensityWeightedColumns(columns.f, columns.p, Base.setindex(columns.args, operator, 10))

# The solutions, the systems, and the arrays for the ratios and the velocities
function march_of_momentum(model, Δt)
    substepper, solver = model.timestepper.substepper, model.timestepper.implicit_solver
    w, ρᵈ = advecting_state(model)
    scheme = implicit_step_scheme(model.advection.momentum, continuity_density(model.dynamics))
    columns = map(field -> implicit_step_column(field, nothing, scheme, (; w)), values(model.momentum))
    closure, closure_fields = implicit_step_closures(model.closure, model.closure_fields)
    shared = (; closure, closure_fields, Δt, model.clock, model_fields = fields(model), density = ρᵈ)
    momentum, right_hand_sides, quotients = map(names -> map(field_data, values(names)), (model.momentum, borrowed_momentum(substepper), model.velocities))
    systems = ColumnBatch(momentum, right_hand_sides, solver.parameters, implicit_step_arguments, shared, columns)
    return momentum, systems, (; ratios = implicit_step_scratch(substepper, solver)[1:3], quotients)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether the stages of a step solve for the momenta and compute the velocities with [`march_columns!`](@ref). Not where a halo is filled with
anything but a copy, or somebody could read the momenta before their solve: with walls at the sides, open or time-dependent boundaries, boundary
conditions with an implicit part, several regions or ranks, terrain, immersed boundaries, callbacks inside of a stage, or tendencies that are
computed between the substeps and the solve. Listing `F192` in the environment variable `AEOLUS_INFRA_DISABLE` turns it off.
"""
marches_momentum(model, callbacks) =
    marches_columns(architecture(model.grid), model.grid) && is_autonomous_step(model, callbacks) && momentum_can_march(model)

function momentum_can_march(model)
    (; grid, timestepper) = model
    grid isa XYRegularRG && topology(grid) === (Periodic, Periodic, Bounded) &&
        timestepper.implicit_solver isa DensityWeightedImplicitSolver && builds_scalar_tendencies_before_loop(timestepper) &&
        ends_in_one_launch(timestepper.substepper, model) && !AtmosphereModels.needs_post_loop_velocities(model.closure) &&
        !any(field -> needs_implicit_solver(field.boundary_conditions), prognostic_fields(model)) || return false
    (; scheme) = implicit_step_scheme(model.advection.momentum, continuity_density(model.dynamics))
    scheme isa AdaptiveImplicitVerticalAdvection && averages_two_velocities(vertical_scheme(scheme)) || return false
    momentum, systems, arrays = march_of_momentum(model, zero(eltype(grid)))
    return can_march_columns(momentum, systems, grid; arrays...)
end

function march_momentum!(model, Δt)
    density = continuity_density(model.dynamics)
    # The velocities read the density of the cells beside them, and their own memory may still be shared with the velocity that advects
    fill_halo_regions!(density, boundary_condition_args(model)...)
    prepare_cow_write!(model.velocities.w)

    momentum, systems, arrays = march_of_momentum(model, Δt)
    (; advection, w) = first(systems.specific)
    shared_density = OceananigansUtils.switched_on("F216") ? advection.density : nothing
    march_columns!(momentum, systems, model.grid; arrays..., divisors = face_densities, arguments = (density,),
                   simpler = WithoutImplicitAdvection(shared_density), differs = march_differs,
                   question = (w, time_discretization(vertical_scheme(advection.scheme)), shared_density))
    return nothing
end
