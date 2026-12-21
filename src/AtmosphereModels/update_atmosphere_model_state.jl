using ..Thermodynamics: Thermodynamics, mixture_gas_constant

using Oceananigans: Face, UpdateStateCallsite, TendencyCallsite, instantiated_location
using Oceananigans.Advection: AbstractUpwindBiasedAdvectionScheme, update_advection!,
                              paired_tracer_flux_divergence, advection_workgroup
using Oceananigans.BoundaryConditions: fill_halo_regions!, compute_x_bcs!, compute_y_bcs!, compute_z_bcs!,
                                       update_boundary_conditions!, _compute_z_bcs!, NotFluxBC,
                                       BoundaryCondition, Flux
using Oceananigans.Fields: Field
using Oceananigans.Grids: topology, horizontally_extended_interior_kernel_parameters,
                          TwoSided, Connected
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Models: boundary_condition_args
using Oceananigans.OutputReaders: update_field_time_series!, extract_field_time_series
using Oceananigans.TimeSteppers: TimeSteppers, Clock, time_discretization
using Oceananigans.TurbulenceClosures: AbstractScalarDiffusivity, VerticalFormulation,
                                       compute_closure_fields!, ScalarDiffusivity,
                                       AnisotropicMinimumDissipation, SmagorinskyLilly
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!, KernelParameters, ExplicitTimeDiscretization,
                          VerticallyImplicitTimeDiscretization, AdaptiveVerticallyImplicitDiscretization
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
TimeSteppers.update_state!(model::AtmosphereModel, callbacks=[]; compute_tendencies=true) =
    update_atmosphere_state!(update_radiation!, model, callbacks; compute_tendencies)

# `update_state!` after a step's first stage, which has already checked the radiation schedule
update_state_between_radiation_solves!(model, callbacks=[]; compute_tendencies=true) =
    update_atmosphere_state!(update_radiation_between_solves!, model, callbacks; compute_tendencies)

function update_atmosphere_state!(update_radiation_fluxes!, model, callbacks; compute_tendencies)
    fix_negative_moisture!(model)  # fix negative moisture from advection
    Oceananigans.Models.update_model_field_time_series!(model, model.clock)

    # Fuse total-density diagnosis with auxiliary thermodynamics, diagnostic microphysics,
    # and (when enabled) pressure before halo fills, batching `total_density` into the
    # auxiliary halo fill; then convert all tracers symmetrically over parent arrays.
    compute_auxiliary_thermodynamic_variables!(model; compute_total_density = true)
    tracer_density_to_specific!(model)

    fill_prognostic_halo_regions!(model, boundary_condition_args(model)...)
    # Momentum is a prognostic field, filled just above, and so is the continuity density
    # unless it is a reference profile (anelastic dynamics).
    fill_density = !continuity_density_is_prognostic(model.dynamics)
    compute_auxiliary_variables!(model; fill_momentum = false, fill_density, compute_thermodynamics = false)
    update_boundary_conditions!(prognostic_fields(model), model)
    update_radiation_fluxes!(model.radiation, model)
    compute_forcings!(model)

    for callback in callbacks
        callback.callsite isa UpdateStateCallsite && callback(model)
    end

    # Refresh per-scheme advection state — the adaptive-implicit split time step and any
    # bounds-preserving limiter — before the tendencies that consume it.
    @apply_regionally update_advection!(model.advection, model)

    compute_tendencies && compute_tendencies!(model, callbacks)

    tracer_specific_to_density!(model) # convert specific tracer distribution to tracer density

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
function tracer_density_to_specific!(model::AtmosphereModel)
    isempty(model.tracers) && return nothing
    @apply_regionally launch_tracer_density_to_specific!(model.grid, values(model.tracers), total_density(model.dynamics))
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
# `(momentum, tracers...)`, so pair each scheme with the specific field it reconstructs.
function Oceananigans.Advection.update_advection!(advection::NamedTuple, model::AtmosphereModel)
    fields = reconstructed_fields(model, advection)
    return update_each_advection!(values(advection), values(fields), model)
end

@inline update_each_advection!(::Tuple{}, ::Tuple{}, model) = nothing

@inline function update_each_advection!(schemes::Tuple, fields::Tuple, model)
    Oceananigans.Advection.update_advection!(first(schemes), model, first(fields))
    return update_each_advection!(Base.tail(schemes), Base.tail(fields), model)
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

function launch_tracer_density_to_specific!(grid, tracers::Tuple, density)
    tracer_parents = map(parent, tracers)
    params = KernelParameters(size(first(tracer_parents)), (0, 0, 0))
    launch!(grid.architecture, grid, params, _tracer_density_to_specific!, tracer_parents, parent(density))
    return nothing
end

function launch_tracer_specific_to_density!(grid, tracers::Tuple, density)
    tracer_parents = map(parent, tracers)
    params = KernelParameters(size(first(tracer_parents)), (0, 0, 0))
    launch!(grid.architecture, grid, params, _tracer_specific_to_density!, tracer_parents, parent(density))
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
    ρ = @inbounds density[min(i, size(density, 1)), min(j, size(density, 2)), min(k, size(density, 3))]
    convert_tracers_to_specific!(i, j, k, ρ, tracers)
end

@kernel function _tracer_specific_to_density!(tracers, density)
    i, j, k = @index(Global, NTuple)
    ρ = @inbounds density[min(i, size(density, 1)), min(j, size(density, 2)), min(k, size(density, 3))]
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
function compute_velocities!(model::AtmosphereModel; fill_momentum = true, fill_density = true)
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

    @apply_regionally launch_compute_velocities!(model)

    fill_horizontal_velocity_halos!(model.velocities)

    # Where the halo fill interpolates, it leaves velocities that carry a different mass than the momentum
    compute_seam_face_velocities!(model.velocities, model.momentum, density, model.grid)

    return nothing
end

# Per-dim launch size from `Base.length(::Face, ::AbstractTopology, N)`:
# N+1 for Bounded (covers the boundary face), N for Periodic (halo refilled afterwards), N for Flat.
function launch_compute_velocities!(model)
    grid = model.grid
    arch = grid.architecture
    Nx, Ny, Nz = size(grid)
    TX, TY, TZ = topology(grid)
    launch!(arch, grid, KernelParameters(1:length(Face(), TX(), Nx),
                                         1:length(Face(), TY(), Ny),
                                         1:length(Face(), TZ(), Nz)),
            _compute_velocities!,
            model.velocities.u, model.velocities.v, model.velocities.w,
            model.momentum.ρu,   model.momentum.ρv,   model.momentum.ρw,
            grid, model.dynamics)

    map(mask_immersed_field!, values(model.velocities))

    return nothing
end

function compute_momentum_tendencies!(model::AtmosphereModel, model_fields)
    grid = model.grid
    arch = grid.architecture
    Gρu = model.timestepper.Gⁿ.ρu
    Gρv = model.timestepper.Gⁿ.ρv
    Gρw = model.timestepper.Gⁿ.ρw

    momentum_args = (
        continuity_density(model.dynamics),
        model.advection.momentum,
        model.velocities,
        model.closure,
        model.closure_fields,
        advecting_momentum(model),
        model.coriolis,
        model.clock,
        model_fields)

    dynamics = slow_dynamics(model.timestepper, model.dynamics)
    u_args = tuple(momentum_args..., model.forcing.ρu, dynamics)
    v_args = tuple(momentum_args..., model.forcing.ρv, dynamics)

    # Extra arguments for vertical velocity are required to compute buoyancy
    w_args = tuple(momentum_args..., model.forcing.ρw,
                   dynamics,
                   model.formulation,
                   model.temperature,
                   specific_prognostic_moisture(model),
                   model.microphysics,
                   model.microphysical_fields,
                   model.thermodynamic_constants)

    u_parameters, v_parameters = horizontal_momentum_tendency_kernel_parameters(model)
    launch!(arch, grid, u_parameters, compute_x_momentum_tendency!, Gρu, grid, u_args)
    launch!(arch, grid, v_parameters, compute_y_momentum_tendency!, Gρv, grid, v_args)
    compute_vertical_momentum_tendency!(model, Gρw, w_args)

    return nothing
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

# Compute the vertical-momentum tendency `Gρw`. Extendable so that dynamics can omit vertical-velocity
# stepping — the anelastic single-column mode overrides this to hold `Gρw ≡ 0` (`w ≡ 0`), since the
# anelastic mass constraint with rigid boundaries forces no resolved vertical velocity in a column.
function compute_vertical_momentum_tendency!(model::AtmosphereModel, Gρw, w_args)
    grid = model.grid
    launch!(grid.architecture, grid, :xyz, compute_z_momentum_tendency!, Gρw, grid, w_args)
    return nothing
end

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
                                      compute_thermodynamics = true)
    # Compute velocities from momentum (skip for kinematic dynamics with prescribed velocities)
    compute_velocities!(model; fill_momentum, fill_density)

    # Dispatch on thermodynamic formulation type
    compute_thermodynamics && compute_auxiliary_thermodynamic_variables!(model)

    # Dispatch on dynamics type (computes pressure for compressible dynamics)
    compute_auxiliary_dynamics_variables!(model)

    # Compute diffusivities. Oceananigans has no `compute_closure_fields!` for a bare array of
    # field-less closures (a per-column ensemble of e.g. `VerticalScalarDiffusivity`, for which
    # `closure_fields === nothing`); there is nothing to compute or fill, so skip it. Field-carrying
    # closure arrays (e.g. CATKE) have non-`nothing` closure fields and are handled as usual.
    if !(model.closure isa AbstractArray && isnothing(model.closure_fields))
        # Oceananigans closures launch on `model.grid`, so a multi-region model computes them region by region
        @apply_regionally compute_horizontally_extended_closure_fields!(model)
        fill_halo_regions!(model.closure_fields; only_local_halos=true)
    end

    # TODO: should we mask the auxiliary variables? They can also be masked in the kernel

    return nothing
end

# Closure fields are computed one cell past the interior in x and y, from inputs whose halos are
# already filled, so that across a seam between ranks only local halos need filling.
function compute_horizontally_extended_closure_fields!(model)
    parameters = horizontally_extended_interior_kernel_parameters(model.grid)
    compute_closure_fields!(model.closure_fields, model.closure, model; parameters)
    return nothing
end

@inline total_density_halo_fields(dynamics, ::Val{false}) = ()
@inline total_density_halo_fields(dynamics, ::Val{true}) = (total_density(dynamics),)

function compute_auxiliary_thermodynamic_variables!(model::AtmosphereModel; compute_total_density = false)
    diagnose_ρ = (compute_total_density && needs_total_density_diagnosis(model.dynamics)) ? Val(true) : Val(false)
    return run_auxiliary_thermodynamic_variables!(model, diagnose_ρ)
end

function run_auxiliary_thermodynamic_variables!(model::AtmosphereModel, diagnose_ρ::Val)
    grid = model.grid
    arch = grid.architecture

    @apply_regionally launch!(arch, grid, :xyz,
                              _compute_auxiliary_thermodynamic_variables!,
                              model.temperature,
                              specific_prognostic_moisture(model),
                              model.formulation,
                              model.dynamics,
                              grid,
                              model.thermodynamic_constants,
                              model.microphysics,
                              model.microphysical_fields,
                              model.moisture_density,
                              diagnose_ρ)

    # Batch newly-written diagnostic and auxiliary fields (including total_density when diagnosed here).
    diagnostic_microphysical_fields = Base.structdiff(model.microphysical_fields,
                                                      NamedTuple{prognostic_field_names(model.microphysics)})
    dynamics_fields = computes_pressure_with_thermodynamics(model.microphysics) ?
                      auxiliary_dynamics_halo_fields(model.dynamics) : ()
    auxiliary_fields = (total_density_halo_fields(model.dynamics, diagnose_ρ)...,
                        model.temperature,
                        specific_thermodynamic_field(model.formulation),
                        dynamics_fields...,
                        values(diagnostic_microphysical_fields)...)
    fill_halo_regions!(auxiliary_fields, boundary_condition_args(model)...)

    return nothing
end

@inline function diagnose_total_density!(i, j, k, ::Val{false}, dynamics, microphysics, moisture_density, microphysical_fields)
    return @inbounds total_density(dynamics)[i, j, k]
end

@inline function diagnose_total_density!(i, j, k, ::Val{true}, dynamics, microphysics, moisture_density, microphysical_fields)
    ρ = total_density(i, j, k, continuity_density(dynamics), microphysics, moisture_density, microphysical_fields)
    @inbounds total_density(dynamics)[i, j, k] = ρ
    return ρ
end

@kernel function _compute_velocities!(u, v, w, ρu, ρv, ρw, grid, dynamics)
    i, j, k = @index(Global, NTuple)
    ρ = continuity_density(dynamics)
    @inbounds u[i, j, k] = ρu[i, j, k] / ℑxᶠᵃᵃ(i, j, k, grid, ρ)
    @inbounds v[i, j, k] = ρv[i, j, k] / ℑyᵃᶠᵃ(i, j, k, grid, ρ)
    @inbounds w[i, j, k] = ρw[i, j, k] / ℑzᵃᵃᶠ(i, j, k, grid, ρ)
end

@kernel function _compute_auxiliary_thermodynamic_variables!(temperature,
                                                             specific_prognostic_moisture,
                                                             formulation,
                                                             dynamics,
                                                             grid,
                                                             constants,
                                                             microphysics,
                                                             microphysical_fields,
                                                             moisture_density,
                                                             diagnose_ρ)
    i, j, k = @index(Global, NTuple)

    ρ = diagnose_total_density!(i, j, k, diagnose_ρ, dynamics, microphysics, moisture_density, microphysical_fields)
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
    𝒰₁ = maybe_adjust_thermodynamic_state(𝒰₀, microphysics, qᵛᵉ, constants, μ, ρ)

    update_microphysical_fields!(microphysical_fields, i, j, k, grid,
                                 microphysics, ρ, 𝒰₁, constants)

    T = Thermodynamics.temperature(𝒰₁, constants)
    @inbounds temperature[i, j, k] = T
    computes_pressure_with_thermodynamics(microphysics) &&
        update_auxiliary_dynamics_variable!(dynamics, i, j, k, ρ, 𝒰₁, T, constants)
end

function compute_tendencies!(model::AtmosphereModel, callbacks=[])
    @apply_regionally launch_compute_tendencies!(model)

    for callback in callbacks
        callback.callsite isa TendencyCallsite && callback(model)
    end

    return nothing
end

# The tendency kernels, launched region by region; the callbacks run once on the whole model.
function launch_compute_tendencies!(model)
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

    compute_momentum_tendencies!(model, model_fields)

    advecting_velocities = transport_velocities(model)

    #####
    ##### Thermodynamic density tendency (dispatches on thermodynamic formulation type)
    #####

    # The thermodynamic variable may advect with its own velocities, but its condensate
    # sedimentation term pairs with the moisture and tracer tendencies below, so it reads theirs.
    compute_thermodynamic_tendency!(model,
                                    scalar_tendency_arguments(model, model_fields, thermodynamic_transport_velocities(model)),
                                    advecting_velocities.w)

    #####
    ##### Moisture, microphysical and tracer density tendencies, with the microphysical sources
    #####

    # A time stepper may rebuild these after its acoustic loop instead (see
    # `scalar_tendencies_in_update_state`), in which case the build here is skipped.
    scalar_tendencies_in_update_state(model.timestepper) &&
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
scalar_tendency_arguments(model, model_fields, advecting_velocities) = (
    model.dynamics,
    model.formulation,
    model.thermodynamic_constants,
    specific_prognostic_moisture(model),
    advecting_velocities,
    model.microphysics,
    model.microphysical_fields,
    model.closure,
    model.closure_fields,
    model.clock,
    model_fields)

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
    # Place moisture last (tracer id Val(2)) so it sits adjacent to trailing non-sedimenting tracers (e.g. TKE).
    all_names = (map(Val, keys(scalars))..., Val(moist_name))
    all_fields = (values(scalars)..., specific_prognostic_moisture(model))
    launch_scalar_tendencies!(all_names, all_fields, Val(3), kernel, overwrite_empty,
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
has_zero_explicit_scalar_diffusion(::Nothing, field) = true
has_zero_explicit_scalar_diffusion(closures::Tuple, field) = all(closure -> has_zero_explicit_scalar_diffusion(closure, field), closures)
function has_zero_explicit_scalar_diffusion(::AbstractScalarDiffusivity{<:VerticallyImplicitTimeDiscretization, VerticalFormulation}, field::Field)
    bottom = field.boundary_conditions.bottom
    top = field.boundary_conditions.top
    return (isnothing(bottom) || bottom isa BoundaryCondition{<:Flux}) &&
           (isnothing(top)    || top    isa BoundaryCondition{<:Flux})
end
has_zero_explicit_scalar_diffusion(closure, field) = false

same_vertical_time_discretization(::ExplicitTimeDiscretization, ::ExplicitTimeDiscretization) = true
function same_vertical_time_discretization(td_1::TD, td_2::TD) where {TD <: AdaptiveVerticallyImplicitDiscretization}
    return td_1 === td_2 ||
           (td_1.cfl === td_2.cfl && td_1.Δt isa Ref{<:Base.IEEEFloat} && td_1.Δt[] === td_2.Δt[])
end
same_vertical_time_discretization(td_1, td_2) = false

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

@kernel function _compute_advective_scalar_tendency!(Gc, grid, advection, ρ, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds Gc[i, j, k] = -div_ρUc(i, j, k, grid, advection, ρ, U, c)
end

@kernel function _add_advective_scalar_tendency!(Gc, grid, advection, ρ, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds Gc[i, j, k] -= div_ρUc(i, j, k, grid, advection, ρ, U, c)
end

@kernel function _compute_paired_advective_scalar_tendency!(G₁, G₂, grid, advection_1, advection_2, ρ, U, c₁, c₂)
    i, j, k = @index(Global, NTuple)
    d₁, d₂ = paired_tracer_flux_divergence(i, j, k, grid, advection_1, advection_2, ρ, U, c₁, c₂)
    @inbounds G₁[i, j, k] = -d₁
    @inbounds G₂[i, j, k] = -d₂
end

@kernel function _add_paired_advective_scalar_tendency!(G₁, G₂, grid, advection_1, advection_2, ρ, U, c₁, c₂)
    i, j, k = @index(Global, NTuple)
    d₁, d₂ = paired_tracer_flux_divergence(i, j, k, grid, advection_1, advection_2, ρ, U, c₁, c₂)
    @inbounds G₁[i, j, k] -= d₁
    @inbounds G₂[i, j, k] -= d₂
end

function is_purely_advective_scalar(kernel, model, ::Val{name}, field) where name
    (kernel === compute_scalar_tendency! || kernel === add_scalar_tendency!) || return false
    has_continuity_correction(model.dynamics) && return false
    forcing = model.forcing[name]
    (forcing isa Returns{<:Number} && iszero(forcing.value)) || return false
    return has_zero_explicit_scalar_diffusion(model.closure, field)
end

function can_pair_scalar_tendencies(kernel, overwrite_empty, model, val_name_1::Val{name_1}, field_1,
                                    val_name_2::Val{name_2}, field_2) where {name_1, name_2}
    is_purely_advective_scalar(kernel, model, val_name_1, field_1) || return false
    is_purely_advective_scalar(kernel, model, val_name_2, field_2) || return false
    scalar_accumulate(overwrite_empty, model, val_name_1) === scalar_accumulate(overwrite_empty, model, val_name_2) || return false
    advection_1 = model.advection[name_1]
    advection_2 = model.advection[name_2]
    advection_1 isa AbstractUpwindBiasedAdvectionScheme || return false
    advection_2 isa AbstractUpwindBiasedAdvectionScheme || return false
    same_vertical_time_discretization(time_discretization(advection_1), time_discretization(advection_2)) || return false
    velocity_1 = microphysical_velocities(model.microphysics, model.microphysical_fields, val_name_1)
    velocity_2 = microphysical_velocities(model.microphysics, model.microphysical_fields, val_name_2)
    return velocity_1 === velocity_2
end

@inline effective_advective_kernel(::typeof(compute_scalar_tendency!), ::Val) = compute_scalar_tendency!
@inline effective_advective_kernel(::typeof(add_scalar_tendency!), ::Val{true}) = add_scalar_tendency!
@inline effective_advective_kernel(::typeof(add_scalar_tendency!), ::Val{false}) = compute_scalar_tendency!

@noinline function launch_advective_scalar_tendency!(kernel, grid, Gc, advection, ρ, velocity, field)
    arch = grid.architecture
    advective_kernel = kernel === compute_scalar_tendency! ? _compute_advective_scalar_tendency! : _add_advective_scalar_tendency!
    launch!(arch, grid, :xyz, advective_kernel, Gc, grid, advection, ρ, velocity, field;
            workgroup = advection_workgroup(arch))
    return nothing
end

@noinline function launch_paired_advective_scalar_tendency!(kernel, grid, G₁, G₂, advection_1, advection_2,
                                                           ρ, velocity, field_1, field_2)
    arch = grid.architecture
    paired_kernel = kernel === compute_scalar_tendency! ? _compute_paired_advective_scalar_tendency! : _add_paired_advective_scalar_tendency!
    launch!(arch, grid, :xyz, paired_kernel, G₁, G₂, grid, advection_1, advection_2, ρ, velocity, field_1, field_2;
            workgroup = advection_workgroup(arch))
    return nothing
end

@noinline function _launch_full_scalar_tendency!(val_name::Val{name}, id, field, kernel, accumulate, model,
                                                 model_fields, advecting_velocities) where name
    grid = model.grid
    common_args = scalar_tendency_arguments(model, model_fields, advecting_velocities)
    scalar_args = (field, id, val_name, model.forcing[name], model.advection[name], common_args...)
    launch_scalar_tendency!(kernel, grid.architecture, grid, val_name,
                            getproperty(model.timestepper.Gⁿ, name), scalar_args, accumulate)
    return nothing
end

@noinline function launch_full_scalar_tendency!(@nospecialize(val_name), @nospecialize(id), @nospecialize(field),
                                                @nospecialize(kernel), @nospecialize(accumulate), @nospecialize(model),
                                                @nospecialize(model_fields), @nospecialize(advecting_velocities))
    return _launch_full_scalar_tendency!(val_name, id, field, kernel, accumulate, model, model_fields, advecting_velocities)
end

@noinline function launch_single_scalar_tendency!(val_name::Val{name}, id, field, kernel, overwrite_empty, model,
                                                  @nospecialize(model_fields), advecting_velocities) where name
    accumulate = scalar_accumulate(overwrite_empty, model, val_name)
    if is_purely_advective_scalar(kernel, model, val_name, field)
        velocity = sum_of_velocities(advecting_velocities, microphysical_velocities(model.microphysics, model.microphysical_fields, val_name))
        effective_kernel = effective_advective_kernel(kernel, accumulate)
        launch_advective_scalar_tendency!(effective_kernel, model.grid, getproperty(model.timestepper.Gⁿ, name),
                                          model.advection[name], total_density(model.dynamics), velocity, field)
    else
        launch_full_scalar_tendency!(val_name, id, field, kernel, accumulate, model, model_fields, advecting_velocities)
    end
    return nothing
end

@noinline function launch_paired_scalar_tendency!(kernel, overwrite_empty, model, val_name_1::Val{name_1}, field_1,
                                                  val_name_2::Val{name_2}, field_2, advecting_velocities) where {name_1, name_2}
    accumulate = scalar_accumulate(overwrite_empty, model, val_name_1)
    effective_kernel = effective_advective_kernel(kernel, accumulate)
    velocity = sum_of_velocities(advecting_velocities, microphysical_velocities(model.microphysics, model.microphysical_fields, val_name_1))
    launch_paired_advective_scalar_tendency!(effective_kernel, model.grid,
                                             getproperty(model.timestepper.Gⁿ, name_1),
                                             getproperty(model.timestepper.Gⁿ, name_2),
                                             model.advection[name_1], model.advection[name_2],
                                             total_density(model.dynamics), velocity, field_1, field_2)
    return nothing
end

@noinline launch_scalar_tendencies!(::Tuple{}, ::Tuple{}, ::Val, args...) = nothing

# The trailing element is always the prognostic moisture field, whose tracer id is Val(2).
@noinline function launch_scalar_tendencies!(names::Tuple{Any}, fields::Tuple{Any}, ::Val,
                                             kernel, overwrite_empty, model, @nospecialize(model_fields), advecting_velocities)
    launch_single_scalar_tendency!(first(names), Val(2), first(fields),
                                   kernel, overwrite_empty, model, model_fields, advecting_velocities)
    return nothing
end

@noinline function launch_scalar_tendencies!(names::Tuple, fields::Tuple, ::Val{id},
                                             kernel, overwrite_empty, model, @nospecialize(model_fields), advecting_velocities) where id
    name_1, name_2 = names[1], names[2]
    field_1, field_2 = fields[1], fields[2]
    if can_pair_scalar_tendencies(kernel, overwrite_empty, model, name_1, field_1, name_2, field_2)
        launch_paired_scalar_tendency!(kernel, overwrite_empty, model, name_1, field_1, name_2, field_2, advecting_velocities)
        return launch_scalar_tendencies!(Base.tail(Base.tail(names)), Base.tail(Base.tail(fields)), Val(id + 2),
                                         kernel, overwrite_empty, model, model_fields, advecting_velocities)
    else
        launch_single_scalar_tendency!(name_1, Val(id), field_1,
                                       kernel, overwrite_empty, model, model_fields, advecting_velocities)
        return launch_scalar_tendencies!(Base.tail(names), Base.tail(fields), Val(id + 1),
                                         kernel, overwrite_empty, model, model_fields, advecting_velocities)
    end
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
