using ..Thermodynamics: Thermodynamics, mixture_gas_constant

using Oceananigans: Face, UpdateStateCallsite, TendencyCallsite, instantiated_location
using Oceananigans.Advection: is_periodic_horizontally, AbstractUpwindBiasedAdvectionScheme, BoundsPreservingWENO, FluxFormAdvection, WENO, batched_tracer_flux_divergence!, compute_bounds_preserving_limiters!, forget_lines!, tracer_lines,
                              momentum_weno_flux_divergence!, update_adaptive_timestep!, update_advection!,
                              use_async_horizontal_weno, use_streaming_vertical_weno
using Oceananigans.Architectures: ReactantState, architecture, child_architecture
using Oceananigans.Fields: forget_halo_regions!
using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!, fill_halo_regions!,
                                       compute_x_bcs!, compute_y_bcs!, compute_z_bcs!,
                                       update_boundary_conditions!, _compute_z_bcs!, NotFluxBC,
                                       BoundaryCondition, Flux
using Oceananigans.Fields: Field
using Oceananigans.Grids: halo_size, topology, wraps_around_itself, horizontally_extended_interior_kernel_parameters,
                          TwoSided, Connected
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Models: boundary_condition_args
using Oceananigans.OutputReaders: update_field_time_series!, extract_field_time_series
using Oceananigans.TimeSteppers: TimeSteppers, Clock, fields_were_written!, left_something, may_write_fields, remembers_fields
using Oceananigans.TurbulenceClosures: AbstractScalarDiffusivity, VerticalFormulation,
                                       compute_closure_fields!, ScalarDiffusivity,
                                       AnisotropicMinimumDissipation, SmagorinskyLilly
using Oceananigans.Units: Time
using Oceananigans.Utils: Accuracy, @accuracy, getregion, join_backends, joins_launches, kernel_backend, launch!, launch_together!, leave_out_empty_lines, with_accuracy, switched_off, switched_on, KernelParameters, VerticallyImplicitTimeDiscretization, SPOIL_UNREAD
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ

# Advance any `FieldTimeSeries` embedded in boundary conditions or forcings so that
# halo fill and tendency computation see the current time slice. Mirrors
# `Oceananigans.Models.update_model_field_time_series!(::OceananigansModels, ::Clock)`
# (`Models.jl:150`); `AtmosphereModel` is not in the `OceananigansModels` Union, so
# without this extension calls fall through to the no-op `::AbstractModel` fallback.
function Oceananigans.Models.update_model_field_time_series!(model::AtmosphereModel, clock::Clock)
    time = Time(clock.time)
    possible_fts = (fields(model), model.forcing)
    time_series_tuple = extract_field_time_series(possible_fts)
    for fts in time_series_tuple
        update_field_time_series!(fts, time)
    end
    return nothing
end

# `update_state!` is idempotent: it can be called any number of times and always
# leaves the model in the same consistent state (refreshed halos, diagnostics, and
# tendencies) for the prognostic fields it is given. It deliberately does *not* advance
# the operator-split microphysics update (`microphysics_model_update!`), which mutates
# prognostic fields by a full `Δt` and so must run exactly once per step — the
# time-steppers invoke it directly. (The tendency-interface microphysics still runs
# every RK stage as part of `compute_tendencies!`.)
#
# Whoever calls it may have written into a field before, so nothing that a scheme remembers about the fields is relied on.
function TimeSteppers.update_state!(model::AtmosphereModel, callbacks=[]; compute_tendencies=true)
    fields_were_written!(model)
    return update_atmosphere_state!(update_radiation!, model, callbacks; compute_tendencies)
end

# `update_state!` after a step's first stage, which has already checked the radiation schedule
update_state_between_radiation_solves!(model, callbacks=[]; compute_tendencies=true, left_to_stage=(), behind_z=(), spare_tracers=nothing, linearization=nothing) =
    update_atmosphere_state!(update_radiation_between_solves!, model, callbacks; compute_tendencies, left_to_stage, behind_z, spare_tracers, linearization)

function compute_closure_fields_and_halos!(model, left_to_stage = ())
    if !(model.closure isa AbstractArray && isnothing(model.closure_fields))
        if :unread_halos in left_to_stage
            compute_closure_fields!(closure_fields_between_stages(model.closure_fields, model.closure, model), model.closure, model; parameters = :xyz)
            spoils_halos(left_to_stage) && foreach(field -> forget_halo_regions!((field,); only_rim = true), fields_without_halos(model.closure_fields, model.closure))
        else
            @apply_regionally compute_horizontally_extended_closure_fields!(model)
        end
        fill_halo_regions!(model.closure_fields; only_local_halos=true)
    end
    return nothing
end

# What a scheme remembers about the microphysical fields from one stage to the next, it forgets here. It has to lie among them:
# what a time stepper or an advection scheme remembered would stay, so whoever adds such a thing also adds it to these two lines
function TimeSteppers.fields_were_written!(model::AtmosphereModel)
    left_something(last_step_of(model.timestepper)) &&
        throw(ArgumentError("The last time step left fields to the next one that depend on what has been written since. Call " *
                            "Oceananigans.TimeSteppers.complete_fields!(model) before writing into a field inside of only_steps_write_fields."))
    return foreach(fields_were_written!, values(model.microphysical_fields))
end

# The `Oceananigans.TimeSteppers.LastStep` of a time stepper that has one
last_step_of(timestepper) = nothing
TimeSteppers.remembers_fields(model::AtmosphereModel) = any(remembers_fields, values(model.microphysical_fields))

function run_callbacks!(callbacks, Callsite, model)
    for callback in callbacks
        callback.callsite isa Callsite || continue
        try
            callback(model)
        finally      # a callback that ends with an error may have written, too
            may_write_fields(callback) && fields_were_written!(model)
        end
    end
    return nothing
end

# `left_to_stage` names what the stage of a time stepper that follows doesn't need, or computes itself: `:tracer_density`, so that the
# tracers keep the specific values that `update_state!` works with, `:dry_mass_fraction`, and `:unread_halos`, which keep old
# numbers until the end of the step, or NaN if `:spoiled_halos` is there, too. `behind_z` are launches of that stage which
# go behind the tendency of the vertical momentum, in one launch with it if the compiler can prove that this changes nothing.
# `spare_tracers` are fields like the tracers whose memory nobody needs any more. If there are some, the launch that converts the tracers to
# specific values also computes the densities there that they are converted back to, and in the end both exchange their memory.
# `linearization`: fields of the time stepper that the diagnosis fills, too, because it has just solved for the temperature (`linearize_diagnosed_state!`).
function update_atmosphere_state!(update_radiation_fluxes!, model, callbacks;
                                  compute_tendencies, left_to_stage = (), behind_z = (), spare_tracers = nothing, linearization = nothing)
    fix_negative_moisture!(model)  # fix negative moisture from advection
    Oceananigans.Models.update_model_field_time_series!(model, model.clock)

    # Fuse total-density diagnosis with auxiliary thermodynamics, diagnostic microphysics,
    # and (when enabled) pressure before halo fills, batching `total_density` into the
    # auxiliary halo fill; then convert all tracers symmetrically over parent arrays.
    converted = converts_tracers_with_diagnosis(model)
    computes_densities = isempty(callbacks) && computes_tracer_densities(model, spare_tracers)
    compute_auxiliary_thermodynamic_variables!(model; compute_total_density = true, convert_tracers = converted,
                                               spare_tracers = computes_densities ? spare_tracers : nothing, linearization)
    converted || tracer_density_to_specific!(model; fill_follows = true)

    fill_prognostic_halo_regions!(model, boundary_condition_args(model)...; left_to_stage)
    # Momentum is a prognostic field, filled just above, and so is the continuity density
    # unless it is a reference profile (anelastic dynamics).
    fill_density = !continuity_density_is_prognostic(model.dynamics)
    compute_auxiliary_variables!(model; fill_momentum = false, fill_density, compute_thermodynamics = false, left_to_stage)
    update_boundary_conditions!(prognostic_fields(model), model)
    update_radiation_fluxes!(model.radiation, model)
    compute_forcings!(model)

    run_callbacks!(callbacks, UpdateStateCallsite, model)

    # Refresh per-scheme advection state — the adaptive-implicit split time step and any
    # bounds-preserving limiter — before the tendencies that consume it.
    @apply_regionally update_advection!(model.advection, model)

    # The lines without a tracer are found from its mass fraction. A callback may have changed its density since, which the microphysics reads
    # if it leaves out lines (`F164`)
    if switched_on("F164") && any(callback -> callback.callsite isa UpdateStateCallsite, callbacks)
        foreach(scheme -> forget_lines!(tracer_lines(scheme)), values(model.advection))
    end

    compute_tendencies && compute_tendencies!(model, callbacks; behind_z)

    if computes_densities
        take_tracer_densities!(model, spare_tracers)
    elseif :tracer_density ∉ left_to_stage
        tracer_specific_to_density!(model) # convert specific tracer distribution to tracer density
    end

    return nothing
end

#####
##### Compute forcing-specific quantities (e.g., horizontal averages for subsidence)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute forcing-specific quantities needed before tendency calculation.
For example, [`SubsidenceForcing`](@ref Breeze.Forcings.SubsidenceForcing)
requires horizontal averages of the fields being advected.
"""
function compute_forcings!(model)
    for forcing in model.forcing
        compute_forcing!(forcing)
    end
    return nothing
end

# Closures whose post-loop implicit solve or `step_closure_prognostics!` reads `model.velocities`
# require a fresh velocity and halo update at the end of the acoustic loop.
is_constant_diffusivity(::Union{Number, Nothing}) = true
is_constant_diffusivity(nt::NamedTuple) = all(is_constant_diffusivity, values(nt))
is_constant_diffusivity(_) = false

needs_post_loop_velocities(::Nothing) = false
needs_post_loop_velocities(closures::Tuple) = any(needs_post_loop_velocities, closures)
needs_post_loop_velocities(::AnisotropicMinimumDissipation) = false
needs_post_loop_velocities(::SmagorinskyLilly) = false
needs_post_loop_velocities(closure::ScalarDiffusivity) = !is_constant_diffusivity(closure.ν) || !is_constant_diffusivity(closure.κ)
needs_post_loop_velocities(closure) = true

# Tracer↔specific conversion uses the TOTAL air density (mass fractions qˣ = ρˣ/ρ), keeping the
# thermodynamics in mass fractions. For anelastic, `total_density === continuity_density`.
# Both conversions run symmetrically over full parent arrays in one fused kernel across all tracers,
# preserving density units in tracer halos (`c[0] == c[Nx]`) without rescaling unfilled corners.
# With `fill_follows`, the caller fills the halos of the tracers next, so they needn't be converted.
function tracer_density_to_specific!(model::AtmosphereModel; fill_follows = false)
    isempty(model.tracers) && return nothing
    @apply_regionally launch_tracer_density_to_specific!(model.grid, values(model.tracers), total_density(model.dynamics), fill_follows)
    return nothing
end

# Whether the cells of the interior are converted in the launch that has just computed the total density there. All halos of the
# tracers are filled behind it, corners included, if the grid is periodic in both horizontal directions. In between, the halos of
# the diagnosed fields are filled, and a condition on their boundaries that is a function may read the tracers.
# Listing `F188` in the environment variable `AEOLUS_INFRA_ENABLE` turns it on.
function converts_tracers_with_diagnosis(model)
    (isempty(model.tracers) || !switched_on("F188")) && return false
    grid = model.grid
    architecture(grid) === child_architecture(architecture(grid)) && is_periodic_horizontally(grid) || return false
    return all(has_plain_boundaries, (auxiliary_halo_fields(model, Val(true))..., prognostic_fields(model)...))
end

# (filling halos doesn't compute a flux)
has_plain_boundaries(field) = all(isnothing(bc) || bc isa BoundaryCondition{<:Flux} || bc.condition isa Union{Nothing, Number}
                                  for bc in sides(field.boundary_conditions))
sides(bcs) = (bcs.west, bcs.east, bcs.south, bcs.north, bcs.bottom, bcs.top)

# Whether the diagnosis also converts the tracers back, in the memory of `spare_tracers`, so that both exchange it. (A callback may change
# the specific tracers. Then they have to be converted later.)
computes_tracer_densities(model, ::Nothing) = false
computes_tracer_densities(model, spare_tracers) =
    converts_tracers_with_diagnosis(model) && all(map(have_two_memories, values(model.tracers), spare_tracers))

# The densities have been computed in `densities`, but for the halos. There they are the products of what both halos hold, as in
# `tracer_specific_to_density!`.
function take_tracer_densities!(model, densities)
    grid = model.grid
    (Nx, Ny, Nz), (Hx, Hy, Hz) = size(grid), halo_size(grid)
    I, J, K = (1-Hx:0, Nx+1:Nx+Hx), (1-Hy:0, Ny+1:Ny+Hy), (1-Hz:0, Nz+1:Nz+Hz)
    halos = (map(k -> KernelParameters(1-Hx:Nx+Hx, 1-Hy:Ny+Hy, k), K)...,
             map(j -> KernelParameters(1-Hx:Nx+Hx, j, 1:Nz), J)...,
             map(i -> KernelParameters(i, 1:Ny, 1:Nz), I)...)
    launch!(grid.architecture, grid, halos, _tracer_densities!, densities, values(model.tracers), total_density(model.dynamics))
    foreach(exchange_memory!, values(model.tracers), densities)
    return nothing
end

function tracer_specific_to_density!(model::AtmosphereModel)
    isempty(model.tracers) && return nothing
    @apply_regionally launch_tracer_specific_to_density!(model.grid, values(model.tracers), total_density(model.dynamics))
    return nothing
end

# Diagnose the total air density ρ = ρᵈ + Σρˣ. No-op unless the dynamics carries a distinct
# total-density field (CompressibleDynamics overrides this); anelastic aliases continuity_density.
compute_total_density!(model) = nothing

# Breeze's advection container is keyed by prognostic name rather than Oceananigans'
# `(momentum, tracers...)`, so pair each scheme with the specific field it reconstructs,
# refresh adaptive timesteps, and update bounds-preserving limiters in sparsity-coherent
# velocity-grouped batches followed by one batched bottom/top halo fill.
function Oceananigans.Advection.update_advection!(advection::NamedTuple{names}, model::AtmosphereModel) where names
    fields = reconstructed_fields(model, advection)
    update_each_adaptive_timestep!(values(advection), model)
    return update_grouped_bounds_preserving_limiters!(map(Val, names), values(advection), values(fields), model)
end

@inline update_each_adaptive_timestep!(::Tuple{}, model) = nothing
@inline function update_each_adaptive_timestep!(schemes::Tuple, model)
    update_adaptive_timestep!(first(schemes), model)
    return update_each_adaptive_timestep!(Base.tail(schemes), model)
end

@inline scalar_velocity_group_key(microphysics, val_name::Val, ::Nothing) = Val(:none)
@inline scalar_velocity_group_key(microphysics, val_name::Val, Uᵖ) = sedimentation_velocity_key(microphysics, val_name)

@inline select_same_key(::Val{K}, ::Tuple{}) where K = ((), ())
@inline function select_same_key(k::Val{K}, items::Tuple) where K
    head = first(items)
    same, rest = select_same_key(k, Base.tail(items))
    if head[1] === k
        return ((head, same...), rest)
    else
        return (same, (head, rest...))
    end
end

@inline group_by_key(::Tuple{}) = ()
@inline function group_by_key(items::Tuple)
    k = first(items)[1]
    same, rest = select_same_key(k, items)
    return (same, group_by_key(rest)...)
end

# Split grouped tuples into groups of length ≥ min_shared and one flat tuple of smaller groups.
@inline partition_shared_groups(::Val{M}, ::Tuple{}) where M = ((), ())
@inline function partition_shared_groups(min_shared::Val{M}, groups::Tuple) where M
    g = first(groups)
    shared, small = partition_shared_groups(min_shared, Base.tail(groups))
    if length(g) >= M
        return ((g, shared...), small)
    else
        return (shared, (g..., small...))
    end
end

@inline vertical_limiter_scheme(scheme) = scheme
@inline vertical_limiter_scheme(scheme::FluxFormAdvection) = scheme.z

@inline collect_limiter_items(::Tuple{}, ::Tuple{}, ::Tuple{}, model) = ()

@inline function collect_limiter_items(names::Tuple, schemes::Tuple, fields::Tuple, model)
    val_name = first(names)
    scheme = vertical_limiter_scheme(first(schemes))
    field = first(fields)
    rest = collect_limiter_items(Base.tail(names), Base.tail(schemes), Base.tail(fields), model)
    if scheme isa BoundsPreservingWENO && !isnothing(field)
        Uᵖ = microphysical_velocities(model.microphysics, model.microphysical_fields, val_name)
        key = scalar_velocity_group_key(model.microphysics, val_name, Uᵖ)
        return ((key, scheme, field), rest...)
    else
        return rest
    end
end

@inline launch_limiter_group!(::Tuple{}, grid, ::Val) = ()

@inline function launch_limiter_group!(items::Tuple, grid, batch_size::Val)
    return compute_bounds_preserving_limiters!(map(item -> item[2], items), grid, map(item -> item[3], items); batch_size)
end

@inline launch_limiter_groups!(::Tuple{}, grid, ::Val) = ()

@inline function launch_limiter_groups!(groups::Tuple, grid, batch_size::Val)
    limiters = launch_limiter_group!(first(groups), grid, batch_size)
    return (limiters..., launch_limiter_groups!(Base.tail(groups), grid, batch_size)...)
end

function update_grouped_bounds_preserving_limiters!(names::Tuple, schemes::Tuple, fields::Tuple, model)
    items = collect_limiter_items(names, schemes, fields, model)
    isempty(items) && return nothing
    # Group non-sedimenting dense scalars (`:none`), shared-velocity condensate (`:ρqⁱ`), and
    # remaining sparse hydrometeors separately so clear-air warps exit `constant_stencil` together.
    shared_groups, small_items = partition_shared_groups(Val(2), group_by_key(items))
    shared_limiters = launch_limiter_groups!(shared_groups, model.grid, Val(2))
    small_limiters  = launch_limiter_group!(small_items, model.grid, Val(2))
    fill_bottom_and_top_halo!((shared_limiters..., small_limiters...))
    return nothing
end

# The specific field each scheme reconstructs, keyed like `advection`. `momentum` limits
# nothing; the rest name a scalar Breeze advects as a mass fraction.
@inline function reconstructed_fields(model, advection::NamedTuple{names}) where names
    everything = merge((; momentum = nothing), specific_closure_scalar_fields(model))
    return NamedTuple{names}(everything)
end

# The specific field of each closure scalar, in the order of `closure_scalar_names`. The tracers
# are specific only between `tracer_density_to_specific!` and `tracer_specific_to_density!`.
@inline function specific_closure_scalar_fields(model)
    θ = NamedTuple{(thermodynamic_density_name(model.formulation),)}((specific_thermodynamic_field(model.formulation),))
    q = NamedTuple{(moisture_prognostic_name(model.microphysics),)}((specific_prognostic_moisture(model),))
    micro = NamedTuple{prognostic_field_names(model.microphysics)}(
        map(name -> model.microphysical_fields[specific_field_name(name)],
            prognostic_field_names(model.microphysics)))
    return merge(θ, q, micro, model.tracers)
end

function launch_tracer_density_to_specific!(grid, tracers::Tuple, density, fill_follows)
    x, y, z = axes(first(tracers).data)      # with halos
    # In a domain that wraps around itself, a halo fill behind this launch copies whole columns into the halos in x and y
    in_columns = fill_follows && wraps_around_itself(grid) && !switched_off("F155")
    params = in_columns ? KernelParameters(1:size(grid, 1), 1:size(grid, 2), z) : KernelParameters(x, y, z)
    launch!(grid.architecture, grid, params, _tracer_density_to_specific!, tracers, density)
    return nothing
end

function launch_tracer_specific_to_density!(grid, tracers::Tuple, density)
    params = KernelParameters(axes(first(tracers).data)...)      # with halos
    launch!(grid.architecture, grid, params, _tracer_specific_to_density!, tracers, density)
    return nothing
end

@inline convert_tracers_to_specific!(i, j, k, ρ, ::Tuple{}) = nothing

@inline function convert_tracers_to_specific!(i, j, k, ρ, tracers::Tuple)
    c = first(tracers)
    @inbounds c[i, j, k] = ifelse(ρ == 0, zero(eltype(c)), c[i, j, k] / ρ)
    return convert_tracers_to_specific!(i, j, k, ρ, Base.tail(tracers))
end

@inline convert_tracers_to_density!(i, j, k, ρ, ::Tuple{}) = nothing

@inline function convert_tracers_to_density!(i, j, k, ρ, tracers::Tuple)
    c = first(tracers)
    @inbounds c[i, j, k] *= ρ
    return convert_tracers_to_density!(i, j, k, ρ, Base.tail(tracers))
end

@kernel function _tracer_density_to_specific!(tracers, density)
    i, j, k = @index(Global, NTuple)
    ρ = @inbounds density[i, j, k]
    convert_tracers_to_specific!(i, j, k, ρ, tracers)
end

@inline compute_tracer_densities!(i, j, k, ρ, ::Tuple{}, ::Tuple{}) = nothing

@inline function compute_tracer_densities!(i, j, k, ρ, densities::Tuple, tracers::Tuple)
    @inbounds first(densities)[i, j, k] = first(tracers)[i, j, k] * ρ
    return compute_tracer_densities!(i, j, k, ρ, Base.tail(densities), Base.tail(tracers))
end

@kernel function _tracer_densities!(densities, tracers, density)
    i, j, k = @index(Global, NTuple)
    ρ = @inbounds density[i, j, k]
    compute_tracer_densities!(i, j, k, ρ, densities, tracers)
end

@kernel function _tracer_specific_to_density!(tracers, density)
    i, j, k = @index(Global, NTuple)
    ρ = @inbounds density[i, j, k]
    convert_tracers_to_density!(i, j, k, ρ, tracers)
end

#####
##### Velocity and momentum computation
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute velocities from momentum: `u = ρu / ρ` for each velocity component.

Set `fill_momentum = false` when the caller has just filled the halos of `model.momentum`
with `boundary_condition_args(model)` and has not written momentum since, and likewise
`fill_density = false` for the continuity density. Filling again would recompute identical
halo values (and, on distributed grids, repeat a blocking halo exchange per field).
"""
function compute_velocities!(model::AtmosphereModel; fill_momentum = true, fill_density = true, only_top = false)
    # Ensure halos are filled before velocity computation (not every caller is `update_state!`).
    # Thread clock and model fields so time-dependent boundary conditions
    # (e.g. continuous-callable or FieldTimeSeries Open BCs) on density/momentum
    # dispatch correctly; without them `getbc` falls through to a signature that
    # cannot evaluate the time argument. Note: velocities are still stale here
    # (recomputed just below), so momentum BCs with velocity `field_dependencies`
    # would see last-stage values.
    density = continuity_density(model.dynamics)
    fill_density && fill_halo_regions!(density, boundary_condition_args(model)...)
    fill_momentum && fill_horizontal_velocity_halos!(model.momentum, boundary_condition_args(model)...)

    @apply_regionally launch_compute_velocities!(model, only_top)

    fill_horizontal_velocity_halos!(model.velocities)

    # Where the halo fill interpolates, it leaves velocities that carry a different mass than the momentum
    compute_seam_face_velocities!(model.velocities, model.momentum, density, model.grid)

    return nothing
end

# Per-dim launch size from `Base.length(::Face, ::AbstractTopology, N)`:
# N+1 for Bounded (covers the boundary face), N for Periodic (halo refilled afterwards), N for Flat.
# With `only_top`, only at the top faces: the solve of the momenta has computed the levels below.
function launch_compute_velocities!(model, only_top = false)
    grid = model.grid
    arch = grid.architecture
    Nx, Ny, Nz = size(grid)
    TX, TY, TZ = topology(grid)
    prepare_cow_write!(model.velocities.w)
    launch!(arch, grid, KernelParameters(1:length(Face(), TX(), Nx),
                                         1:length(Face(), TY(), Ny),
                                         (only_top ? Nz + 1 : 1):length(Face(), TZ(), Nz)),
            _compute_velocities!,
            model.velocities.u, model.velocities.v, model.velocities.w,
            model.momentum.ρu,   model.momentum.ρv,   model.momentum.ρw,
            grid, model.dynamics)

    map(mask_immersed_field!, values(model.velocities))

    return nothing
end

# `behind_z`: launches `(workspec, kernel!, arguments...)` that go behind that of the vertical momentum, in one launch with it. They
# may read what it stores in their own cell
function compute_momentum_tendencies!(model::AtmosphereModel, model_fields; behind_z = ())
    Gρu = model.timestepper.Gⁿ.ρu
    Gρv = model.timestepper.Gⁿ.ρv
    Gρw = model.timestepper.Gⁿ.ρw

    momentum_args(velocity) = (
        continuity_density(model.dynamics),
        model.advection.momentum,
        model.velocities,
        explicit_closure(model.closure, velocity),
        model.closure_fields,
        advecting_momentum(model),
        model.coriolis,
        model.clock,
        model_fields)

    dynamics = slow_dynamics(model.timestepper, model.dynamics)
    u_args = tuple(momentum_args(model.velocities.u)..., model.forcing.ρu, dynamics)
    v_args = tuple(momentum_args(model.velocities.v)..., model.forcing.ρv, dynamics)

    # Extra arguments for vertical velocity are required to compute buoyancy
    # (the explicit vertical flux of w is zero at the walls, too, whatever its boundary conditions)
    w_args = tuple(momentum_args(nothing)..., model.forcing.ρw,
                   dynamics,
                   model.formulation,
                   model.temperature,
                   specific_prognostic_moisture(model),
                   model.microphysics,
                   model.microphysical_fields,
                   model.thermodynamic_constants)

    u_parameters, v_parameters = horizontal_momentum_tendency_kernel_parameters(model)
    u_launch = momentum_tendency_launch(model, Gρu, Val(1), model.velocities.u, u_parameters,
                                        compute_x_momentum_tendency!, _complete_x_momentum_tendency!, u_args)
    v_launch = momentum_tendency_launch(model, Gρv, Val(2), model.velocities.v, v_parameters,
                                        compute_y_momentum_tendency!, _complete_y_momentum_tendency!, v_args)
    w_launches = (vertical_momentum_tendency_launches(model, Gρw, w_args)..., behind_z...)

    # The kernels of both horizontal momenta load nearly the same fields. In one launch, a thread loads them once. The vertical one
    # stays with the launches behind it, because there are no registers for all
    groups = switched_off("F169") ? ((u_launch,), (v_launch,), w_launches) : ((u_launch, v_launch), w_launches)
    foreach(launches -> launch_group!(model.grid, launches), groups)

    return nothing
end

launch_group!(grid, ::Tuple{}) = nothing
launch_group!(grid, launches::Tuple{Any}) = launch!(grid.architecture, grid, only(launches)...)
launch_group!(grid, launches::Tuple) = launch_together!(grid.architecture, grid, launches...)

# What `launch!` takes behind `arch` and `grid` to finish the tendency `G` of one momentum component
function momentum_tendency_launch(model, G, direction, velocity, parameters,
                                  fused_kernel!::F, completion_kernel!::CF, args, extra_args...) where {F, CF}
    grid = model.grid
    arch = grid.architecture
    advection = model.advection.momentum

    if parameters === :xyz &&
       advection isa WENO{3} &&
       !(child_architecture(arch) isa ReactantState) &&
       advecting_vertical_velocity(model.dynamics, model.velocities) === model.velocities.w
        vertical_streaming = use_streaming_vertical_weno()
        async_horizontal = use_async_horizontal_weno()
        if vertical_streaming || async_horizontal
            momentum_weno_flux_divergence!(G, grid, advection, direction, advecting_momentum(model), velocity;
                                           vertical_streaming, async_horizontal,
                                           vertical_velocity = model.velocities.w)
            return (:xyz, completion_kernel!, G, grid, args, extra_args...)
        end
    end

    return (parameters, fused_kernel!, G, grid, args, extra_args...)
end

# Kernel parameters for the `Gρu` and `Gρv` launches. Dynamics whose kernels read `Gρu` and `Gρv`
# one face past the interior extend this to return `tendency_kernel_parameters`.
horizontal_momentum_tendency_kernel_parameters(model) = (:xyz, :xyz)

# Dynamics whose tendency kernels reach further than the advection scheme and closure check for
# a large enough halo here, once the dynamics is materialized.
validate_dynamics_halo(dynamics, grid, momentum_advection, closure) = nothing

# Face-located tendencies are also computed at face N + 1 where the right side of a dimension is a
# seam with a neighboring rank (`Connected`). Computing that face locally avoids exchanging it.
# On a periodic dimension face N + 1 is the image of face 1 and is filled as a halo instead,
# which needs no extra halo cell.
extended_tendency_faces(::TwoSided{<:Any, Connected}) = 1
extended_tendency_faces(topo) = 0

tendency_range(::Face, topo, N) = 1:N+extended_tendency_faces(topo)
tendency_range(ℓ, topo, N) = 1:N

# `KernelParameters` for a tendency at `(ℓx, ℓy, Center())` that also cover face N + 1 in each
# horizontal dimension whose right side is a seam between ranks.
function tendency_kernel_parameters(grid, ℓx, ℓy)
    Nx, Ny, Nz = size(grid)
    TX, TY, _ = topology(grid)
    return KernelParameters(tendency_range(ℓx, TX(), Nx),
                            tendency_range(ℓy, TY(), Ny),
                            1:Nz)
end

# The launches that compute the vertical-momentum tendency `Gρw`. Extendable so that dynamics can omit vertical-velocity
# stepping — the anelastic single-column mode overrides this to hold `Gρw ≡ 0` (`w ≡ 0`), since the
# anelastic mass constraint with rigid boundaries forces no resolved vertical velocity in a column.
vertical_momentum_tendency_launches(model::AtmosphereModel, Gρw, w_args) =
    tuple(momentum_tendency_launch(model, Gρw, Val(3), model.velocities.w, :xyz,
                                   compute_z_momentum_tendency!, _complete_z_momentum_tendency!, w_args))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute auxiliary model variables:

- velocities from momentum and density (eg ``u = ρu / ρ``)

- thermodynamic variables from the prognostic thermodynamic state,
    * temperature ``T``, possibly involving saturation adjustment
    * specific thermodynamic variable (``s = ρs / ρ`` or ``θ = ρθ / ρ``)
    * moisture mass fraction ``qᵗ = ρqᵗ / ρ``
"""
function compute_auxiliary_variables!(model; fill_momentum = true, fill_density = true,
                                      compute_thermodynamics = true, left_to_stage = ())
    # Compute velocities from momentum (skip for kinematic dynamics with prescribed velocities)
    compute_velocities!(model; fill_momentum, fill_density, only_top = :velocities in left_to_stage)

    # Dispatch on thermodynamic formulation type
    compute_thermodynamics && compute_auxiliary_thermodynamic_variables!(model)

    # Dispatch on dynamics type (computes pressure for compressible dynamics)
    compute_auxiliary_dynamics_variables!(model, left_to_stage)

    # Compute diffusivities. Oceananigans has no `compute_closure_fields!` for a bare array of
    # field-less closures (a per-column ensemble of e.g. `VerticalScalarDiffusivity`, for which
    # `closure_fields === nothing`); there is nothing to compute or fill, so skip it. Field-carrying
    # closure arrays (e.g. CATKE) have non-`nothing` closure fields and are handled as usual.
    compute_closure_fields_and_halos!(model, left_to_stage)

    # TODO: should we mask the auxiliary variables? They can also be masked in the kernel

    return nothing
end

# The fields of a `closure` whose halos `fill_halo_regions!` leaves out, because no cell reads them from its neighbors. `nothing` if that isn't known
# to be all: then the closure is computed one cell past the interior, and what it reads there needs halos.
fields_without_halos(closure_fields, closure) = nothing
fields_without_halos(::Nothing, ::Nothing) = ()

# What `compute_closure_fields!` gets between two stages, where nobody but this package looks at the fields: a closure can leave out what only others read
closure_fields_between_stages(closure_fields, closure, model) = closure_fields

# Closure fields are computed one cell past the interior in x and y, from inputs whose halos are
# already filled, so that across a seam between ranks only local halos need filling.
function compute_horizontally_extended_closure_fields!(model)
    parameters = horizontally_extended_interior_kernel_parameters(model.grid)
    compute_closure_fields!(model.closure_fields, model.closure, model; parameters)
    return nothing
end

@inline total_density_halo_fields(dynamics, ::Val{false}) = ()
@inline total_density_halo_fields(dynamics, ::Val{true}) = (total_density(dynamics),)

function compute_auxiliary_thermodynamic_variables!(model::AtmosphereModel; compute_total_density = false, convert_tracers = false,
                                                    spare_tracers = nothing, linearization = nothing)
    diagnose_ρ = (compute_total_density && needs_total_density_diagnosis(model.dynamics)) ? Val(true) : Val(false)
    flush = should_flush_p3_subfloor(model.microphysics) ? Val(true) : Val(false)
    tracers = convert_tracers ? values(model.tracers) : ()
    return run_auxiliary_thermodynamic_variables!(model, diagnose_ρ, flush, tracers, spare_tracers, linearization)
end

function launch_auxiliary_thermodynamic_variables!(arch, grid, temperature, specific_moisture,
                                                   formulation, dynamics, constants, microphysics,
                                                   μ_fields, moisture_density, diagnose_ρ, flush,
                                                   sedimentation_mask, empty_lines, workgroup, tracers = (), densities = nothing,
                                                   solve = nothing, linearization = nothing)
    diagnosis = (temperature, specific_moisture, formulation, dynamics, grid, constants,
                 microphysics, μ_fields, moisture_density, diagnose_ρ, flush, sedimentation_mask, empty_lines, solve, linearization)
    joined = isempty(tracers) ? nothing : backends_of_diagnosis_and_tracers(arch, grid)
    if !isnothing(joined)
        launch!(arch, grid, :xyz, _diagnose_and_convert_tracers!, diagnosis..., tracers, densities; workgroup)
    else
        launch!(arch, grid, :xyz, _compute_auxiliary_thermodynamic_variables!, diagnosis...; workgroup)
        isempty(tracers) || launch!(arch, grid, :xyz, _tracer_density_to_specific!, tracers, total_density(dynamics))
        isnothing(densities) || launch!(arch, grid, :xyz, _tracer_densities!, densities, tracers, total_density(dynamics))
    end
    return nothing
end

# The backend of both launches as one, `nothing` where they can't be joined
backends_of_diagnosis_and_tracers(arch, grid) = join_backends(kernel_backend(arch, grid, _compute_auxiliary_thermodynamic_variables!),
                                                              kernel_backend(arch, grid, _tracer_density_to_specific!))

function run_auxiliary_thermodynamic_variables!(model::AtmosphereModel, diagnose_ρ::Val, flush::Val = Val(false), tracers = (), densities = nothing,
                                                linearization = nothing)
    grid = model.grid
    arch = grid.architecture

    μ_fields = microphysical_model_fields(model.microphysics, model.microphysical_fields)
    sedimentation_mask = sedimentation_active_warps(model.microphysics, model.microphysical_fields)
    reset_warp_mask!(sedimentation_mask)
    empty_lines = lines_without_condensate(model.microphysics, model.microphysical_fields)
    workgroup = isnothing(sedimentation_mask) && isnothing(empty_lines) ? nothing : Val((32, 4))

    @apply_regionally launch_auxiliary_thermodynamic_variables!(arch, grid,
                                                              model.temperature,
                                                              specific_prognostic_moisture(model),
                                                              model.formulation,
                                                              model.dynamics,
                                                              model.thermodynamic_constants,
                                                              model.microphysics,
                                                              μ_fields,
                                                              model.moisture_density,
                                                              diagnose_ρ,
                                                              flush,
                                                              sedimentation_mask,
                                                              empty_lines,
                                                              workgroup,
                                                              tracers,
                                                              densities,
                                                              solves_temperature_once() ? SolvesOnce() : nothing,
                                                              linearization)

    fill_halo_regions!(auxiliary_halo_fields(model, diagnose_ρ), boundary_condition_args(model)...)

    return nothing
end

# The diagnostic and auxiliary fields that this launch has written (including the total density when it is diagnosed here), in one batch
function auxiliary_halo_fields(model, diagnose_ρ)
    μ_fields = microphysical_model_fields(model.microphysics, model.microphysical_fields)
    diagnostic_microphysical_fields = Base.structdiff(μ_fields,
                                                      NamedTuple{prognostic_field_names(model.microphysics)})
    dynamics_fields = computes_pressure_with_thermodynamics(model.microphysics) ?
                      auxiliary_dynamics_halo_fields(model.dynamics) : ()
    return (total_density_halo_fields(model.dynamics, diagnose_ρ)...,
            model.temperature,
            specific_thermodynamic_field(model.formulation),
            dynamics_fields...,
            values(diagnostic_microphysical_fields)...)
end

@inline function diagnose_total_density!(i, j, k, ::Val{false}, dynamics, microphysics, moisture_density, microphysical_fields)
    return @inbounds total_density(dynamics)[i, j, k]
end

@inline function diagnose_total_density!(i, j, k, ::Val{true}, dynamics, microphysics, moisture_density, microphysical_fields)
    ρ = total_density(i, j, k, continuity_density(dynamics), microphysics, moisture_density, microphysical_fields)
    @inbounds total_density(dynamics)[i, j, k] = ρ
    return ρ
end

@inline face_densities(i, j, k, grid, ρ) = (ℑxᶠᵃᵃ(i, j, k, grid, ρ), ℑyᵃᶠᵃ(i, j, k, grid, ρ), ℑzᵃᵃᶠ(i, j, k, grid, ρ))

@kernel function _compute_velocities!(u, v, w, ρu, ρv, ρw, grid, dynamics)
    i, j, k = @index(Global, NTuple)
    ρˣ, ρʸ, ρᶻ = face_densities(i, j, k, grid, continuity_density(dynamics))
    @inbounds u[i, j, k] = ρu[i, j, k] / ρˣ
    @inbounds v[i, j, k] = ρv[i, j, k] / ρʸ
    @inbounds w[i, j, k] = ρw[i, j, k] / ρᶻ
end

# The microphysics asks for the temperature of cells that hold cloud, for the droplets' fall speed, and the diagnosis asks for it again right behind.
# Both solve for it by iterations, so a compiler can't join them. With `SolvesOnce` the diagnosis solves first, and the state knows its temperature.
# It runs only if `F233` is listed in the environment variable `AEOLUS_INFRA_ENABLE`, and `HOLD_OFF_F233=1` turns it off again.
# (Until it has been timed, the value below holds it off as well)
struct SolvesOnce end
const TEMPERATURE_IS_SOLVED_ONCE = Ref(false)
solves_temperature_once() = TEMPERATURE_IS_SOLVED_ONCE[] && switched_on("F233") && !held_off("F233")
@inline solved_state(::Nothing, 𝒰, constants, sensitivity) = 𝒰, nothing
@inline solved_state(::SolvesOnce, 𝒰, constants, sensitivity) = Thermodynamics.with_known_temperature(𝒰, constants, sensitivity)

# Fill the fields of a `linearization` about the state that the diagnosis has solved for. `sensitivity`: θ ∂T/∂θ of its solve. `nothing`: there is none to fill
@inline linearize_diagnosed_state!(::Nothing, i, j, k, grid, formulation, 𝒰, sensitivity, ρ, constants) = nothing
@inline wants_sensitivity(::Nothing) = nothing
@inline wants_sensitivity(linearization) = Val(true)

function held_off(name)
    value = get(ENV, "HOLD_OFF_" * name, "0")
    value in ("0", "1") || throw(ArgumentError("HOLD_OFF_$name is \"$value\". Only 1 (held off) and 0 mean something"))
    return value == "1"
end

# Everything that this launch diagnoses in a cell. Returns the total density
@inline function diagnose_auxiliary_thermodynamic_variables!(i, j, k, temperature, specific_prognostic_moisture, formulation, dynamics, grid,
                                                             constants, microphysics, microphysical_fields, moisture_density, diagnose_ρ,
                                                             flush, sedimentation_mask, empty_lines, solve, linearization)
    diagnosed_fields = leave_out_empty_lines(microphysical_fields, empty_lines, i, j, k)

    ρ = diagnose_total_density!(i, j, k, diagnose_ρ, dynamics, microphysics, moisture_density, microphysical_fields)
    flush_p3_subfloor!(i, j, k, microphysics, microphysical_fields, moisture_density, ρ, flush)
    compute_auxiliary_thermodynamic_variables!(formulation, dynamics, i, j, k, grid)

    @inbounds begin
        ρqᵛᵉ = moisture_density[i, j, k]
        # qᵛᵉ: vapor specific humidity (non-equilibrium) or equilibrium moisture (saturation adjustment)
        qᵛᵉ = ρqᵛᵉ / ρ
        specific_prognostic_moisture[i, j, k] = qᵛᵉ
    end

    # Compute moisture fractions first (needed by diagnose_thermodynamic_state)
    q = grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)

    𝒰₀ = diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, q)

    # Adjust the thermodynamic state if using a microphysics scheme
    # that invokes saturation adjustment
    μ = extract_microphysical_prognostics(i, j, k, microphysics, microphysical_fields)
    𝒰₁, sensitivity = solved_state(solve, maybe_adjust_thermodynamic_state(𝒰₀, microphysics, qᵛᵉ, constants, μ, ρ), constants, wants_sensitivity(linearization))

    update_microphysical_fields!(diagnosed_fields, i, j, k, grid,
                                 microphysics, ρ, 𝒰₁, constants, sedimentation_mask)

    T = Thermodynamics.temperature(𝒰₁, constants)
    @inbounds temperature[i, j, k] = T
    computes_pressure_with_thermodynamics(microphysics) &&
        update_auxiliary_dynamics_variable!(dynamics, i, j, k, ρ, 𝒰₁, T, constants)
    linearize_diagnosed_state!(linearization, i, j, k, grid, formulation, 𝒰₁, sensitivity, ρ, constants)
    return ρ
end

@accuracy approximate @kernel function _compute_auxiliary_thermodynamic_variables!(temperature,
                                                             specific_prognostic_moisture,
                                                             formulation,
                                                             dynamics,
                                                             grid,
                                                             constants,
                                                             microphysics,
                                                             microphysical_fields,
                                                             moisture_density,
                                                             diagnose_ρ,
                                                             flush,
                                                             sedimentation_mask,
                                                             empty_lines,
                                                             solve, linearization)
    i, j, k = @index(Global, NTuple)
    diagnose_auxiliary_thermodynamic_variables!(i, j, k, temperature, specific_prognostic_moisture, formulation, dynamics, grid,
                                                constants, microphysics, microphysical_fields, moisture_density, diagnose_ρ,
                                                flush, sedimentation_mask, empty_lines, solve, linearization)
end

# With the total density in a register, the tracers are divided by it, and multiplied with it again for `densities` if there are some
@kernel function _diagnose_and_convert_tracers!(temperature, specific_prognostic_moisture, formulation, dynamics, grid, constants, microphysics,
                                                microphysical_fields, moisture_density, diagnose_ρ, flush, sedimentation_mask, empty_lines, solve, linearization,
                                                tracers, densities)
    i, j, k = @index(Global, NTuple)
    ρ = with_accuracy(diagnose_auxiliary_thermodynamic_variables!, Accuracy{:approximate}(), i, j, k, temperature, specific_prognostic_moisture,
                      formulation, dynamics, grid, constants, microphysics, microphysical_fields, moisture_density, diagnose_ρ, flush,
                      sedimentation_mask, empty_lines, solve, linearization)
    convert_tracers_to_specific!(i, j, k, ρ, tracers)
    isnothing(densities) || compute_tracer_densities!(i, j, k, ρ, densities, tracers)
end

Utils.kernel_backend(arch, grid, ::typeof(_diagnose_and_convert_tracers!)) = first(backends_of_diagnosis_and_tracers(arch, grid))

function compute_tendencies!(model::AtmosphereModel, callbacks=[]; behind_z=())
    # The closure's sources are the last that a scalar's tendency gets, so they come behind the callbacks if there are any
    sources, called = adds_sources_with_tendencies(model), any(callback -> callback.callsite isa TendencyCallsite, callbacks)
    @apply_regionally launch_compute_tendencies!(model, sources && !called, behind_z)

    run_callbacks!(callbacks, TendencyCallsite, model)

    sources && called && compute_closure_tendencies!(model)
    return nothing
end

# The tendency kernels, launched region by region; the callbacks run once on the whole model.
# `sources_with_heat`: whether the closure's sources go into the launch of the thermodynamic tendency. `behind_z`: see `compute_momentum_tendencies!`
function launch_compute_tendencies!(model, sources_with_heat = false, behind_z = ())
    grid = model.grid
    arch = grid.architecture

    model_fields = fields(model)

    # The sedimentation velocities the scalar kernels below read are established by
    # `update_microphysical_auxiliaries!` in `compute_auxiliary_variables!`, so they are
    # already current for this stage — and, unlike a tendency-time refresh, they stay
    # current after an `update_state!` that skips tendency computation.

    #####
    ##### Momentum tendencies (skip for kinematic dynamics)
    #####

    compute_momentum_tendencies!(model, model_fields; behind_z)

    advecting_velocities = transport_velocities(model)

    #####
    ##### Thermodynamic density tendency (dispatches on thermodynamic formulation type)
    #####

    # The thermodynamic variable may advect with its own velocities, but its condensate
    # sedimentation term pairs with the moisture and tracer tendencies, so it reads theirs.
    # The closure's sources go into its launch if they can. They are added to the scalars' fluxes, which come first then.
    sources = sources_with_heat ?
              closure_source_launches(model.timestepper.Gⁿ, model.closure_fields, model.closure, model, Val(true)) : ()
    isempty(sources) || compute_scalar_tendencies!(model, model_fields, advecting_velocities, compute_scalar_tendency!)
    compute_thermodynamic_tendency!(model, thermodynamic_tendency_arguments(model, model_fields), advecting_velocities.w, sources)

    #####
    ##### Moisture, microphysical and tracer density tendencies, with the microphysical sources
    #####

    # A time stepper may rebuild these after its acoustic loop instead (see
    # `scalar_tendencies_in_update_state`), in which case the build here is skipped.
    isempty(sources) && scalar_tendencies_in_update_state(model.timestepper) &&
        compute_scalar_tendencies!(model, model_fields, advecting_velocities, compute_scalar_tendency!)

    #####
    ##### Dynamics-specific tendencies (e.g., density for compressible dynamics)
    #####

    compute_dynamics_tendency!(model)

    return nothing
end

# Whether `compute_tendencies!` builds the moisture, microphysical and tracer tendencies. A time
# stepper that rebuilds them after its acoustic substep loop returns `false`.
scalar_tendencies_in_update_state(timestepper) = true

# Arguments common to the thermodynamic, moisture, microphysical and tracer density tendencies,
# given the advecting velocities (contravariant for terrain-following grids).
scalar_tendency_arguments(model, model_fields, advecting_velocities, closure = model.closure) = (
    model.dynamics,
    model.formulation,
    model.thermodynamic_constants,
    specific_prognostic_moisture(model),
    advecting_velocities,
    model.microphysics,
    model.microphysical_fields,
    closure,
    model.closure_fields,
    model.clock,
    model_fields)

thermodynamic_tendency_arguments(model, model_fields) =
    scalar_tendency_arguments(model, model_fields, thermodynamic_transport_velocities(model),
                              explicit_closure(model.closure, specific_thermodynamic_field(model.formulation)))

# Build the moisture, microphysical and tracer tendencies into `Gⁿ` with `kernel`, then add the
# microphysical sources. The tracers hold their specific values here, as in `update_state!`.
# With `overwrite_empty = Val(true)`, additive post-loop kernels overwrite scalars that have no
# pre-loop source; by default (`Val(false)`) additive kernels strictly accumulate onto `Gⁿ`.
# Pass specific (per-mass) fields for scalar advection: div_ρUc computes ∇·(ρ₀uq),
# so passing density-weighted ρ₀q would double-count ρ₀.
function compute_scalar_tendencies!(model, model_fields, advecting_velocities, kernel::F;
                                    overwrite_empty = Val(false)) where F
    moist_name = moisture_prognostic_name(model.microphysics)
    scalars = specific_scalar_fields(model)
    # Place moisture last (tracer id Val(2)) alongside non-sedimenting tracers (e.g. TKE).
    all_names = (map(Val, keys(scalars))..., Val(moist_name))
    all_fields = (values(scalars)..., specific_prognostic_moisture(model))
    launch_grouped_scalar_tendencies!(all_names, all_fields, kernel, overwrite_empty,
                                      model, model_fields, advecting_velocities)

    #####
    ##### Fused microphysics tendencies (no-op by default; schemes opt in)
    #####

    compute_microphysical_tendencies!(model)

    return nothing
end

has_continuity_correction(dynamics) = false

# Vertically implicit scalar diffusivity still evaluates explicit boundary fluxes at k = 1 and k = Nz + 1
# when a field carries a non-flux vertical boundary condition (e.g. Value or Gradient).
@inline has_zero_explicit_scalar_diffusion(::Nothing, field) = true
@inline has_zero_explicit_scalar_diffusion(::Tuple{}, field) = true

@inline function has_zero_explicit_scalar_diffusion(closures::Tuple, field)
    return has_zero_explicit_scalar_diffusion(first(closures), field) &&
           has_zero_explicit_scalar_diffusion(Base.tail(closures), field)
end

@inline function has_zero_explicit_scalar_diffusion(::AbstractScalarDiffusivity{<:VerticallyImplicitTimeDiscretization, VerticalFormulation}, field::Field)
    isnothing(field.boundary_conditions) && return true
    bottom = field.boundary_conditions.bottom
    top = field.boundary_conditions.top
    return (isnothing(bottom) || bottom isa BoundaryCondition{<:Flux}) &&
           (isnothing(top)    || top    isa BoundaryCondition{<:Flux})
end

@inline has_zero_explicit_scalar_diffusion(::AbstractScalarDiffusivity{<:VerticallyImplicitTimeDiscretization, VerticalFormulation}, ::Nothing) = true

@inline has_zero_explicit_scalar_diffusion(closure, field) = false

# The closure for the tendency of `field`: `nothing` if the vertically implicit solver applies all of its fluxes.
# Listing `F114` in the environment variable `AEOLUS_INFRA_DISABLE` when Julia starts keeps the zero fluxes.
leaves_out_zero_fluxes() = true
@inline explicit_closure(closure, field) =
    leaves_out_zero_fluxes() && has_zero_explicit_scalar_diffusion(closure, field) ? nothing : closure

@inline is_purely_vertical_offset(::Nothing) = true
@inline is_purely_vertical_offset(Uᵖ) = Uᵖ.u isa ZeroField && Uᵖ.v isa ZeroField

@inline vertical_offset_field(::Nothing) = nothing
@inline vertical_offset_field(Uᵖ) = Uᵖ.w isa ZeroField ? nothing : Uᵖ.w

# See dynamics_kernel_functions.jl
@kernel function compute_scalar_tendency!(Gc, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gc[i, j, k] = scalar_tendency(i, j, k, grid, args...)
end

# The same tendency, added to what `Gc` already holds (sources built before an acoustic loop).
@kernel function add_scalar_tendency!(Gc, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gc[i, j, k] += scalar_tendency(i, j, k, grid, args...)
end

@inline symbol_of(::Val{name}) where name = name

@inline function is_statically_batchable_scalar(kernel, model, val_name::Val{name}, field) where name
    (kernel === compute_scalar_tendency! || kernel === add_scalar_tendency!) || return false
    has_continuity_correction(model.dynamics) && return false
    model.forcing[name] isa Returns{<:Number} || return false
    model.advection[name] isa AbstractUpwindBiasedAdvectionScheme || return false
    has_zero_explicit_scalar_diffusion(model.closure, field) || return false
    Uᵖ = microphysical_velocities(model.microphysics, model.microphysical_fields, val_name)
    return is_purely_vertical_offset(Uᵖ)
end

@inline function is_purely_advective_scalar(kernel, model, val_name::Val{name}, field) where name
    is_statically_batchable_scalar(kernel, model, val_name, field) || return false
    return iszero(model.forcing[name].value)
end

@inline advective_accumulate(::typeof(compute_scalar_tendency!), overwrite_empty, model, val_name) = Val(false)
@inline advective_accumulate(::typeof(add_scalar_tendency!), overwrite_empty, model, val_name) =
    scalar_accumulate(overwrite_empty, model, val_name)

@inline all_zero_forcing(::Tuple{}, model) = true

@inline function all_zero_forcing(items::Tuple, model)
    return iszero(getproperty(model.forcing, symbol_of(first(items)[2])).value) &&
           all_zero_forcing(Base.tail(items), model)
end

@inline all_same_item_key(::Val, ::Tuple{}) = true

@inline function all_same_item_key(k::Val, items::Tuple)
    return first(items)[1] === k && all_same_item_key(k, Base.tail(items))
end

@inline all_identical_values(v, ::Tuple{}) = true
@inline all_identical_values(v, t::Tuple) = first(t) === v && all_identical_values(v, Base.tail(t))

@noinline function launch_full_scalar_tendency!(val_name::Val{name}, id, field, kernel, overwrite_empty, model,
                                                @nospecialize(model_fields), advecting_velocities) where name
    grid = model.grid
    common_args = scalar_tendency_arguments(model, model_fields, advecting_velocities)
    scalar_args = (field, id, val_name, model.forcing[name], model.advection[name], common_args...)
    accumulate = scalar_accumulate(overwrite_empty, model, val_name)
    launch_scalar_tendency!(kernel, grid.architecture, grid, val_name,
                            getproperty(model.timestepper.Gⁿ, name), scalar_args, accumulate)
    return nothing
end

@noinline function launch_single_scalar_tendency!(val_name::Val{name}, id, field, kernel, overwrite_empty, model,
                                                  @nospecialize(model_fields), advecting_velocities) where name
    if is_purely_advective_scalar(kernel, model, val_name, field)
        wˢ = vertical_offset_field(microphysical_velocities(model.microphysics, model.microphysical_fields, val_name))
        accumulate = advective_accumulate(kernel, overwrite_empty, model, val_name)
        batched_tracer_flux_divergence!((getproperty(model.timestepper.Gⁿ, name),), model.grid,
                                        (model.advection[name],), advecting_velocities, (field,);
                                        density = total_density(model.dynamics),
                                        vertical_velocity_offset = wˢ,
                                        sign = Val(-1), accumulate)
    else
        launch_full_scalar_tendency!(val_name, id, field, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    end
    return nothing
end

@inline launch_fallback_items!(::Tuple{}, kernel, overwrite_empty, model, model_fields, advecting_velocities) = nothing

@inline function launch_fallback_items!(items::Tuple, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    item = first(items)
    launch_single_scalar_tendency!(item[2], item[3], item[4], kernel, overwrite_empty, model, model_fields, advecting_velocities)
    return launch_fallback_items!(Base.tail(items), kernel, overwrite_empty, model, model_fields, advecting_velocities)
end

@noinline launch_advective_batch!(::Tuple{}, ::Val, ::Val, kernel, overwrite_empty, model, model_fields, advecting_velocities) = nothing

@noinline function launch_advective_batch!(items::Tuple, batch_size::Val, accumulate::Val, kernel, overwrite_empty, model,
                                           @nospecialize(model_fields), advecting_velocities)
    if !all_zero_forcing(items, model)
        return launch_fallback_items!(items, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    end
    Gs = map(item -> getproperty(model.timestepper.Gⁿ, symbol_of(item[2])), items)
    schemes = map(item -> getproperty(model.advection, symbol_of(item[2])), items)
    cs = map(item -> item[4], items)
    ws = map(item -> vertical_offset_field(microphysical_velocities(model.microphysics, model.microphysical_fields, item[2])), items)
    density = total_density(model.dynamics)
    if all_same_item_key(first(items)[1], Base.tail(items)) && all_identical_values(first(ws), Base.tail(ws))
        batched_tracer_flux_divergence!(Gs, model.grid, schemes, advecting_velocities, cs;
                                        density, vertical_velocity_offset = first(ws),
                                        sign = Val(-1), accumulate, batch_size)
    else
        batched_tracer_flux_divergence!(Gs, model.grid, schemes, advecting_velocities, cs;
                                        density, vertical_velocity_offset = ws,
                                        sign = Val(-1), accumulate, batch_size)
    end
    return nothing
end

@inline launch_advective_groups!(::Tuple{}, ::Val, ::Val, kernel, overwrite_empty, model, model_fields, advecting_velocities) = nothing

@inline function launch_advective_groups!(groups::Tuple, batch_size::Val, accumulate::Val, kernel, overwrite_empty, model,
                                          model_fields, advecting_velocities)
    launch_advective_batch!(first(groups), batch_size, accumulate, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    return launch_advective_groups!(Base.tail(groups), batch_size, accumulate, kernel, overwrite_empty, model,
                                    model_fields, advecting_velocities)
end

@inline launch_advective_partition!(::Tuple{}, ::Val, kernel, overwrite_empty, model, model_fields, advecting_velocities) = nothing

function launch_advective_partition!(batchable::Tuple, accumulate::Val, kernel, overwrite_empty, model,
                                     @nospecialize(model_fields), advecting_velocities)
    # Keep shared-velocity groups of size ≥ 3 (e.g. P3 ice `(ρqⁱ, ρqᶠ, ρbᶠ, ρqʷⁱ)` sharing `wⁱ`)
    # as shared-w batches (up to K = 4), and pack remaining scalars in distinct-w batches of K = 3.
    shared_groups, remaining = partition_shared_groups(Val(3), group_by_key(batchable))
    launch_advective_groups!(shared_groups, Val(4), accumulate, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    launch_advective_batch!(remaining, Val(3), accumulate, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    return nothing
end

# Partition scalars at compile time into `(overwrite_batchable, accumulate_batchable, full)` while
# preserving the trailing moisture tracer id `Val(2)` for any non-batchable scalar falling back to
# `scalar_tendency`.
@inline partition_scalar_items(::Tuple{}, ::Tuple{}, ::Val, kernel, overwrite_empty, model) = ((), (), ())

@inline function partition_scalar_items(names::Tuple{Any}, fields::Tuple{Any}, ::Val, kernel, overwrite_empty, model)
    return classify_scalar_item(first(names), Val(2), first(fields), (), (), (), kernel, overwrite_empty, model)
end

@inline function partition_scalar_items(names::Tuple{Any, Any, Vararg}, fields::Tuple{Any, Any, Vararg},
                                        ::Val{id}, kernel, overwrite_empty, model) where id
    overwrite_batchable, accumulate_batchable, full =
        partition_scalar_items(Base.tail(names), Base.tail(fields), Val(id + 1), kernel, overwrite_empty, model)
    return classify_scalar_item(first(names), Val(id), first(fields),
                                overwrite_batchable, accumulate_batchable, full, kernel, overwrite_empty, model)
end

@inline function classify_scalar_item(val_name::Val, id::Val, field, overwrite_batchable, accumulate_batchable, full,
                                      kernel, overwrite_empty, model)
    if is_statically_batchable_scalar(kernel, model, val_name, field)
        Uᵖ = microphysical_velocities(model.microphysics, model.microphysical_fields, val_name)
        key = scalar_velocity_group_key(model.microphysics, val_name, Uᵖ)
        item = (key, val_name, id, field)
        if advective_accumulate(kernel, overwrite_empty, model, val_name) === Val(false)
            return ((item, overwrite_batchable...), accumulate_batchable, full)
        else
            return (overwrite_batchable, (item, accumulate_batchable...), full)
        end
    else
        return (overwrite_batchable, accumulate_batchable, ((val_name, id, field), full...))
    end
end

@inline launch_full_scalar_items!(::Tuple{}, kernel, overwrite_empty, model, model_fields, advecting_velocities) = nothing

@inline function launch_full_scalar_items!(items::Tuple, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    item = first(items)
    launch_full_scalar_tendency!(item[1], item[2], item[3], kernel, overwrite_empty, model, model_fields, advecting_velocities)
    return launch_full_scalar_items!(Base.tail(items), kernel, overwrite_empty, model, model_fields, advecting_velocities)
end

function launch_grouped_scalar_tendencies!(all_names::Tuple, all_fields::Tuple, kernel, overwrite_empty, model,
                                           @nospecialize(model_fields), advecting_velocities)
    overwrite_batchable, accumulate_batchable, full =
        partition_scalar_items(all_names, all_fields, Val(3), kernel, overwrite_empty, model)
    launch_advective_partition!(overwrite_batchable, Val(false), kernel, overwrite_empty, model, model_fields, advecting_velocities)
    launch_advective_partition!(accumulate_batchable, Val(true), kernel, overwrite_empty, model, model_fields, advecting_velocities)
    launch_full_scalar_items!(full, kernel, overwrite_empty, model, model_fields, advecting_velocities)
    return nothing
end

# The specific (per-mass) fields of the microphysical prognostics and the tracers, keyed by
# their prognostic (density) names. The tracers are specific only inside `update_state!` and
# the time steppers' post-loop scalar tendency build (`tracer_density_to_specific!`).
function specific_scalar_fields(model)
    density_names = prognostic_field_names(model.microphysics)
    specific_names = map(specific_field_name, density_names)
    specific_fields = map(name -> model.microphysical_fields[name], specific_names)
    microphysical_scalars = NamedTuple{density_names}(specific_fields)
    return merge(microphysical_scalars, model.tracers)
end

@inline write_tendency!(G, i, j, k, value, ::Val{false}) = (@inbounds G[i, j, k] = value; nothing)
@inline write_tendency!(G, i, j, k, value, ::Val{true})  = (@inbounds G[i, j, k] += value; nothing)

@inline has_flux_bc(::Nothing) = false

@inline function has_flux_bc(bcs::FieldBoundaryConditions)
    return !(bcs.west isa NotFluxBC && bcs.east isa NotFluxBC &&
             bcs.south isa NotFluxBC && bcs.north isa NotFluxBC &&
             bcs.bottom isa NotFluxBC && bcs.top isa NotFluxBC)
end

# Scalar names written by `compute_closure_tendencies!`; closures extending this must honor `overwrite`.
@inline closure_tendency_names(closure) = ()

# Whether `compute_closure_tendencies!` may read the tracers
closure_tendencies_read_tracers(closure) = !isempty(closure_tendency_names(closure))
closure_tendencies_read_tracers(closures::Tuple) = any(closure_tendencies_read_tracers, closures)

@inline closure_tendency_count(closure, name) = Int(name ∈ closure_tendency_names(closure))
@inline closure_tendency_count(::Tuple{}, name) = 0

@inline function closure_tendency_count(closures::Tuple, name)
    return closure_tendency_count(first(closures), name) + closure_tendency_count(Base.tail(closures), name)
end

@inline function preloop_scalar_sources(model, ::Val{name}) where name
    flux = has_flux_bc(prognostic_fields(model)[name].boundary_conditions)
    closures = closure_tendency_count(model.closure, name)
    return (; has_source = flux || closures > 0, needs_zeroing = flux || closures > 1, closure_overwrites = !flux && closures == 1)
end

@inline scalar_accumulate(::Val{false}, model, name) = Val(true)
@inline scalar_accumulate(::Val{true}, model, name) = Val(preloop_scalar_sources(model, name).has_source)

# Build one scalar's tendency `Gc` with `kernel`, a kernel function writing `Gc` alone or a
# `SplitScalarTendencies` (below). `name` is the scalar's name as a `Val`, and `accumulate` is
# `Val(true)` to add to `Gc` or `Val(false)` to overwrite it.
launch_scalar_tendency!(kernel, arch, grid, name, Gc, args, accumulate = Val(true)) = launch!(arch, grid, :xyz, kernel, Gc, grid, args)

function launch_scalar_tendency!(::typeof(add_scalar_tendency!), arch, grid, name, Gc, args, accumulate::Val{A} = Val(true)) where A
    kernel = A ? add_scalar_tendency! : compute_scalar_tendency!
    return launch!(arch, grid, :xyz, kernel, Gc, grid, args)
end

# Adds or assigns the non-advective part of each scalar's tendency to `Gⁿ` and assigns the advective
# part to `advective_tendencies[name]`, each evaluated once. A scalar with no entry there gets the
# non-advective part alone: whoever builds with the split evaluates its advective part later.
struct SplitScalarTendencies{C}
    advective_tendencies :: C
end

advective_tendency_storage(split::SplitScalarTendencies, ::Val{name}) where name = get(split.advective_tendencies, name, nothing)

function launch_scalar_tendency!(split::SplitScalarTendencies, arch, grid, name, Gc, args, accumulate = Val(true))
    return launch_split_scalar_tendency!(advective_tendency_storage(split, name), arch, grid, Gc, args, accumulate)
end

function launch_split_scalar_tendency!(C, arch, grid, Gc, args, accumulate = Val(true))
    return launch!(arch, grid, :xyz, compute_split_scalar_tendency!, Gc, C, grid, args, accumulate)
end

function launch_split_scalar_tendency!(::Nothing, arch, grid, Gc, args, accumulate = Val(true))
    return launch!(arch, grid, :xyz, compute_nonadvective_scalar_tendency!, Gc, grid, args, accumulate)
end

@kernel function compute_split_scalar_tendency!(Gc, C, grid, args, accumulate)
    i, j, k = @index(Global, NTuple)
    @inbounds C[i, j, k] = scalar_advective_tendency(i, j, k, grid, args...)
    write_tendency!(Gc, i, j, k, nonadvective_scalar_tendency(i, j, k, grid, args...), accumulate)
end

@kernel function compute_nonadvective_scalar_tendency!(Gc, grid, args, accumulate)
    i, j, k = @index(Global, NTuple)
    write_tendency!(Gc, i, j, k, nonadvective_scalar_tendency(i, j, k, grid, args...), accumulate)
end

# Note: compute_static_energy_tendency! and compute_potential_temperature_tendency!
# are now defined in their respective formulation submodules

@kernel function compute_x_momentum_tendency!(Gρu, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρu[i, j, k] = x_momentum_tendency(i, j, k, grid, args...)
end

@kernel function compute_y_momentum_tendency!(Gρv, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρv[i, j, k] = y_momentum_tendency(i, j, k, grid, args...)
end

@kernel function compute_z_momentum_tendency!(Gρw, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρw[i, j, k] = z_momentum_tendency(i, j, k, grid, args...)
end

@kernel function _complete_x_momentum_tendency!(Gρu, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρu[i, j, k] = x_momentum_tendency(i, j, k, grid, args..., Gρu[i, j, k])
end

@kernel function _complete_y_momentum_tendency!(Gρv, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρv[i, j, k] = y_momentum_tendency(i, j, k, grid, args..., Gρv[i, j, k])
end

@kernel function _complete_z_momentum_tendency!(Gρw, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρw[i, j, k] = z_momentum_tendency(i, j, k, grid, args..., Gρw[i, j, k])
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply boundary conditions by adding flux divergences to the right-hand-side.
"""
TimeSteppers.compute_flux_bc_tendencies!(model::AtmosphereModel) =
    @apply_regionally launch_compute_flux_bc_tendencies!(model)

function launch_compute_flux_bc_tendencies!(model)
    arch  = model.architecture

    # Compute boundary flux contributions
    prognostic_model_fields = prognostic_fields(model)
    args = (arch, boundary_condition_args(model)...)
    # The tendencies are looked up by position, unrolled with `ntuple` over a `Val` so that each
    # lookup is inferred; the launches then `map` over the two tuples of fields together, because a
    # closure that looks up the fields by position is compiled for a run-time position.
    N = Val(length(prognostic_model_fields))
    Gⁿ = model.timestepper.Gⁿ
    tendencies = ntuple(q -> Gⁿ[q], N)
    fields = values(prognostic_model_fields)

    # TODO: should we call tracer_density_to_specific!(model) here?
    map((G, u) -> compute_x_bcs!(G, u, args...), tendencies, fields)
    map((G, u) -> compute_y_bcs!(G, u, args...), tendencies, fields)
    map((G, u) -> compute_tendency_range_z_bcs!(G, u, model, args...), tendencies, fields)

    return nothing
end

# `compute_z_bcs!` covers the interior columns 1:N. Dynamics that compute horizontal momentum
# tendencies at face N + 1 on a rank whose right side is a seam (`horizontal_momentum_tendency_kernel_parameters`)
# need the bottom and top fluxes of that face too, so the flux boundary conditions cover the same range.
function compute_tendency_range_z_bcs!(Gc, c, model, arch, args...)
    bcs = c.boundary_conditions
    if isnothing(Gc) || (bcs.bottom isa NotFluxBC && bcs.top isa NotFluxBC) ||
       horizontal_momentum_tendency_kernel_parameters(model) == (:xyz, :xyz)
        return compute_z_bcs!(Gc, c, arch, args...)
    end

    grid = model.grid
    Nx, Ny, _ = size(grid)
    TX, TY, _ = topology(grid)
    loc = instantiated_location(Gc)
    horizontal = KernelParameters(tendency_range(loc[1], TX(), Nx), tendency_range(loc[2], TY(), Ny))
    launch!(arch, grid, horizontal, _compute_z_bcs!, Gc, loc, grid, c, bcs.bottom, bcs.top, Tuple(args))
    return nothing
end

#####
##### Closure tendencies
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add a turbulence closure's own tendencies — the local sources of a prognostic the closure carries,
such as the shear and buoyancy production of turbulent kinetic energy — to the model's tendencies
`Gⁿ`. The time steppers call this at the start of every stage, after `compute_flux_bc_tendencies!`.
A no-op for closures that carry no prognostic.
"""
function compute_closure_tendencies!(model; overwrite = Val(false))
    return compute_closure_tendencies!(model.timestepper.Gⁿ, model.closure_fields, model.closure, model, overwrite)
end

# The launches, `(workspec, kernel!, arguments...)`, that add the sources of a closure to the tendencies, if it has told them
closure_source_launches(Gⁿ, closure_fields, closure, model, accumulate) = ()

# Whether the sources of the closure can be added in `compute_tendencies!` with the same sums as at the start of the next stage:
# nothing else is added to these scalars in between, and the closure doesn't read the tracers, which hold specific values there.
# The scalars, and the microphysics with them, come before the thermodynamic tendency then, so the microphysics has to leave that alone.
# It follows from the model alone, so that all who ask agree.
function sources_can_follow_fluxes(model)
    names = closure_tendency_names(model.closure)
    return !isempty(names) && scalar_tendencies_in_update_state(model.timestepper) && !closure_tendencies_read_tracers(model.closure) &&
           leaves_thermodynamic_tendency_alone(model.microphysics) &&
           !any(name -> has_flux_bc(getregion(prognostic_fields(model)[name].boundary_conditions, 1)), names)
end

# Then they can be, if launches can be joined at all: in the launch of the thermodynamic tendency they cost less.
# Listing `F165` in the environment variable `AEOLUS_INFRA_ENABLE` when Julia starts does it. It is a choice, because it moves the
# sources to the state that the other tendencies are computed from: if something changes the state between two time steps, `set!` for
# example, the next stage adds the sources of the state before that, and not of the new one.
# (Only host code asks, so it's a value: a method that `__init__` replaces throws away the host code that was built with it.)
const SOURCES_GO_WITH_HEAT = Ref(false)
sources_go_with_heat() = SOURCES_GO_WITH_HEAT[]
adds_sources_with_tendencies(model) =
    sources_go_with_heat() && joins_launches(model.grid.architecture) && sources_can_follow_fluxes(model)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

[`compute_closure_tendencies!`](@ref) at the start of a stage, unless `compute_tendencies!` has added the sources already.
"""
compute_closure_tendencies_of_stage!(model; overwrite = Val(false)) =
    adds_sources_with_tendencies(model) ? nothing : compute_closure_tendencies!(model; overwrite)

compute_closure_tendencies!(Gⁿ, closure_fields, closure, model, overwrite) = compute_closure_tendencies!(Gⁿ, closure_fields, closure, model)
compute_closure_tendencies!(Gⁿ, closure_fields, closure, model) = nothing

compute_closure_tendencies!(Gⁿ, ::Tuple{}, ::Tuple{}, model, overwrite = Val(false)) = nothing

function compute_closure_tendencies!(Gⁿ, closure_fields::Tuple{F, Vararg}, closures::Tuple{C, Vararg}, model, overwrite = Val(false)) where {F, C}
    compute_closure_tendencies!(Gⁿ, first(closure_fields), first(closures), model, overwrite)
    compute_closure_tendencies!(Gⁿ, Base.tail(closure_fields), Base.tail(closures), model, overwrite)
    return nothing
end

function compute_closure_tendencies!(Gⁿ, closure_fields::Tuple, closures::Tuple, model, overwrite = Val(false))
    throw(ArgumentError("The numbers of closures and closure fields must match."))
end
