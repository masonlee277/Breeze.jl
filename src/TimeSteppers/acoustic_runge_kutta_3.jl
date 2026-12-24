using Dates: AbstractTime
using KernelAbstractions: @kernel, @index

using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Advection: AdaptiveImplicitVerticalAdvection, FluxFormAdvection,
                              adaptive_advection_timestep, update_adaptive_timestep!
using Oceananigans.BoundaryConditions: BoundaryConditions as OceananigansBC,
                                       BoundaryCondition, DefaultBoundaryCondition,
                                       FieldBoundaryConditions, Flux, Gradient, Value, NormalFlow,
                                       Mixed, MixedCondition, XZReducedCondition
using Oceananigans.Fields: AbstractField, ConstantField, Field, ZeroField
using Oceananigans.Forcings: DirectionalMask, LinearTarget, MultipleForcings, Relaxation,
                             onefunction, zerofunction
using Oceananigans.Architectures: ReactantState, child_architecture
using Oceananigans.Grids: AbstractGrid, Center, wraps_around_itself
using Oceananigans.ImmersedBoundaries: MutableGridOfSomeKind
using Oceananigans.MultiRegion: MultiRegionGrids
using Oceananigans.Operators: div_xyᶜᶜᶜ
using Oceananigans.OutputReaders: has_field_time_series
using Oceananigans: UpdateStateCallsite, TendencyCallsite
using Oceananigans.Utils: Utils as OceananigansUtils, GraphCache, execute_captured!, supports_graphs, is_capturing_graph,
                          without_graph_capture, ExplicitTimeDiscretization, IMEXTimeDiscretization,
                          time_difference_in_seconds, seconds_to_nanosecond

using Oceananigans.TimeSteppers:
    AbstractTimeStepper,
    LastStep,
    complete_fields!,
    continues!,
    fields_were_written!,
    finish_step!,
    left_something,
    nothing_is_left!,
    only_steps_touch_fields,
    next_time,
    tick_stage!,
    update_state!,
    compute_flux_bc_tendencies!,
    step_lagrangian_particles!

using Oceananigans.TurbulenceClosures: step_closure_prognostics!, may_read_solution, AnisotropicMinimumDissipation, ScalarDiffusivity
using Oceananigans.TurbulenceClosures.Smagorinskys: Smagorinsky, LillyCoefficient

using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, SlowDynamics, microphysics_model_update!,
                                compute_closure_tendencies_of_stage!, closure_tendencies_read_tracers, refreshes_state_after_update, invalid_time_step,
                                continuity_density, thermodynamic_density

using Breeze.BoundaryConditions: BulkDragFunction, BulkSensibleHeatFluxFunction, BulkVaporFluxFunction,
                                 DefaultGustiness, EnergyFluxBoundaryConditionFunction,
                                 FittedStabilityFunction, NearWallVirtualPotentialTemperature,
                                 PolynomialCoefficient, RichardsonNumberMapping, StabilityFunction,
                                 StaticEnergyFluxBoundaryConditionFunction, TKEGustiness,
                                 ThetaFluxBoundaryConditionFunction

using Breeze.CompressibleEquations:
    CompressibleEquations,
    linearization_for_diagnosis,
    CompressibleDynamics,
    SplitExplicitTimeDiscretization,
    TerrainCompressibleDynamics,
    AcousticSubstepper,
    WickerSkamarock3,
    stage_fractions,
    acoustic_rk3_substep_loop!,
    compute_dry_mass_fraction!,
    starts_in_one_launch,
    vertical_start_launches,
    prepare_acoustic_cache!,
    freeze_linearization_state!,
    seed_time_averaged_velocities!,
    div_xy_ρUθ

# Outer time steppers that drive the acoustic substep loop. Subtypes carry `U⁰`, `Gⁿ`,
# `implicit_solver` and `substepper`.
abstract type AcousticTimeStepper <: AbstractTimeStepper end

"""
$(TYPEDEF)

Wicker–Skamarock third-order Runge–Kutta time stepper
([Wicker and Skamarock (2002)](@cite WickerSkamarock2002)) with linearized
acoustic substepping for fully compressible dynamics. Stage fractions
``β = (1/3, 1/2, 1)``. It is the default for a split-explicit time discretization.
Each stage:

  1. Re-evaluates slow tendencies (advection + Coriolis + closure +
     forcing only — PGF and buoyancy are handled inside the substep
     loop in linearized form).
  2. Runs an inner substep loop that evolves linearized acoustic
     perturbations from the RK stage-entry state, initialized with a
     rewind term so every stage still advances from the outer-step-start
     prognostic state.

The acoustic substep loop is in
[`acoustic_rk3_substep_loop!`](@ref); see
[`AcousticSubstepper`](@ref) for the substepper's storage and
parameters.

Fields
======

- `β₁, β₂, β₃`: Stage fractions (1/3, 1/2, 1).
- `U⁰`: Storage for state at the beginning of the outer time-step.
- `Gⁿ`: Slow-tendency fields, recomputed each stage.
- `implicit_solver`: Optional solver for the vertically-implicit pieces — closure diffusion
  and the adaptive-implicit vertical-advection remainder.
- `substepper`: [`AcousticSubstepper`](@ref) for the linearized acoustic
  substep loop.
- `rounding`: Round-off treatment of the final stage's update, [`RoundToNearest`](@ref)
  or [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding).
- `scalar_tendencies`: when the moisture and tracer tendencies are built,
  `PreLoopScalarTendencies` (between stages, the default) or
  `PostLoopScalarTendencies` (after each stage's own acoustic loop).
- `last_step`: the clock at the end of the last step, an `Oceananigans.TimeSteppers.LastStep`, so that
  what the model remembers about its fields is only believed in a step that goes on from there.
- `graph_cache`: optional `Oceananigans.Utils.GraphCache` for recording and replaying an
  autonomous full RK3 time step on supported serial GPU architectures; `nothing` when disabled
  or unsupported.
"""
struct AcousticRungeKutta3{FT, U0, TG, TI, AS, R, ST, CG, LS} <: AcousticTimeStepper
    β₁ :: FT
    β₂ :: FT
    β₃ :: FT
    U⁰ :: U0
    Gⁿ :: TG
    implicit_solver :: TI
    substepper :: AS
    rounding :: R
    scalar_tendencies :: ST
    graph_cache :: CG
    last_step :: LS
    has_run :: Base.RefValue{Bool}

    function AcousticRungeKutta3(β₁::FT, β₂::FT, β₃::FT, U⁰::U0, Gⁿ::TG, implicit_solver::TI,
                                 substepper::AS, rounding::R, scalar_tendencies::ST,
                                 graph_cache::CG = nothing,
                                 last_step::LS = nothing, has_run = Ref(false)) where {FT, U0, TG, TI, AS, R, ST, CG, LS}
        return new{FT, U0, TG, TI, AS, R, ST, CG, LS}(β₁, β₂, β₃, U⁰, Gⁿ, implicit_solver,
                                                      substepper, rounding, scalar_tendencies, graph_cache, last_step, has_run)
    end
end

# The linearization of a stage, and the factors and scratch of the column solvers
function Utils.smooth_storage(ts::AcousticRungeKutta3)
    (; linearization_potential_temperature, linearization_pressure_coefficient, fixed_composition_sensitivity, density_cache,
       vertical_solver, implicit_advection_solver) = ts.substepper
    return (ts.implicit_solver, linearization_potential_temperature, linearization_pressure_coefficient, fixed_composition_sensitivity,
            density_cache, vertical_solver, implicit_advection_solver)
end

function allocate_acoustic_fields(prognostic_fields, microphysical_names)
    names = keys(prognostic_fields)
    return NamedTuple{names}(map(names) do name
        use_vmm = AtmosphereModels.vmm_sel48_enabled() && (name in microphysical_names)
        AtmosphereModels.with_gpu_field_layout(:default; compressed = use_vmm) do
            similar(prognostic_fields[name])
        end
    end)
end

const CAPTURE_TIME_STEP = Ref(false)

capture_time_step() = CAPTURE_TIME_STEP[]
capture_time_step!(enabled::Bool) = (CAPTURE_TIME_STEP[] = enabled)

function time_step_graph_cache(grid)
    return capture_time_step() && supports_graphs(architecture(grid)) && is_autonomous_grid(grid) ? GraphCache() : nothing
end

AtmosphereModels.stage_abscissae(ts::AcousticRungeKutta3) = (ts.β₁, ts.β₂)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct an `AcousticRungeKutta3` time stepper for fully compressible dynamics.

`Gⁿ` and `U⁰` may be supplied to alias another stepper's tendency storage instead of
allocating fresh fields (used by the native-stepper adiabatic-balance twin).

`rounding` sets the round-off treatment of the step's final update (default:
[`RoundToNearest`](@ref)). Every Wicker–Skamarock stage restarts from ``Uⁿ``, so only the third
stage's rounding reaches ``Uⁿ⁺¹``: with [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding), the recovery of the acoustic
prognostics from their stage-entry values plus the accumulated perturbations, and the update
``u⁰ + Δt G`` of the other scalars, are rounded stochastically in the third stage. The
perturbations themselves, the first two stages, and the vertically-implicit solves stay
round-to-nearest.

`post_loop_scalar_tendencies = true` rebuilds the moisture and tracer tendencies after each
stage's own acoustic loop, with that loop's time-averaged transport velocity, instead of
between stages with the preceding loop's (see `PostLoopScalarTendencies`). The loop's pressure
then takes the moisture tendencies of the stage before, which are kept in a field for each
moisture and condensate density. `moisture_forcing_names` names those densities; `AtmosphereModel`
provides them. With `nothing` every prognostic that the loop does not advance gets a field.
"""
function AcousticRungeKutta3(grid, prognostic_fields;
                             dynamics,
                             implicit_solver::TI = nothing,
                             cache_advecting_state = false,
                             vertical_velocity_cache = nothing,
                             Gⁿ = nothing,
                             U⁰ = nothing,
                             rounding = RoundToNearest(),
                             post_loop_scalar_tendencies = false,
                             moisture_forcing_names = nothing,
                             microphysical_names = ()) where {TI}

    FT = eltype(grid)
    rounding = materialize_rounding(rounding, grid.architecture)
    scalar_tendencies = scalar_tendency_timing(post_loop_scalar_tendencies, grid, prognostic_fields, dynamics,
                                               moisture_forcing_names)

    Gⁿ_fields = isnothing(Gⁿ) ? allocate_acoustic_fields(prognostic_fields, microphysical_names) : Gⁿ
    U⁰_fields = isnothing(U⁰) ? allocate_acoustic_fields(prognostic_fields, microphysical_names) : U⁰

    # Stage fractions come from the outer-scheme interface. Today the only
    # supported subtype is WickerSkamarock3 with canonical (1/3, 1/2, 1).
    β = stage_fractions(WickerSkamarock3())
    β₁ = FT(β[1])
    β₂ = FT(β[2])
    β₃ = FT(β[3])

    substepper = build_acoustic_substepper(grid, dynamics, prognostic_fields; cache_advecting_state, vertical_velocity_cache)
    graph_cache = time_step_graph_cache(grid)

    # A traced clock has no value to compare
    last_step = child_architecture(architecture(grid)) isa ReactantState ? nothing : LastStep()

    return AcousticRungeKutta3(β₁, β₂, β₃, U⁰_fields, Gⁿ_fields, implicit_solver, substepper, rounding,
                               scalar_tendencies, graph_cache, last_step)
end

@regional AcousticRungeKutta3

# The substepper every `AcousticTimeStepper` drives, built from the model's prognostic fields.
build_acoustic_substepper(grid, dynamics, prognostic_fields; cache_advecting_state = false, vertical_velocity_cache = nothing) =
    AcousticSubstepper(grid, dynamics.time_discretization;
                       cache_advecting_state, vertical_velocity_cache,
                       prognostic_momentum = (ρu = prognostic_fields.ρu,
                                              ρv = prognostic_fields.ρv,
                                              ρw = prognostic_fields.ρw))

#####
##### Adaptive-implicit vertical advection split time step
#####

# An `AtmosphereModel` stepped by `AcousticRungeKutta3`; the free parameter is the
# architecture, so `BreezeReactantExt` can specialize on `{<:ReactantState}`.
const CompressibleAcousticModel{Arc} = AtmosphereModel{<:CompressibleDynamics, <:Any, Arc, <:AcousticTimeStepper}

# Stage fractions, and the increment each stage adds to the clock. `ifelse` rather than
# branching: `clock.stage` is traced under Reactant.
@inline stage_fraction(ts, stage) = ifelse(stage == 1, ts.β₁, ifelse(stage == 2, ts.β₂, ts.β₃))
@inline stage_increment(ts, stage) = ifelse(stage == 1, ts.β₁, ifelse(stage == 2, ts.β₂ - ts.β₁, 1 - ts.β₂))
@inline final_stage_increment(ts::AcousticRungeKutta3) = stage_increment(ts, 3)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The adaptive-implicit split time step for the *next* Wicker–Skamarock stage, so the explicit
velocity fraction frozen into `Gⁿ` pairs with the implicit fraction the next stage applies.
Stage 1 of step ``n`` is evaluated before ``Δtₙ`` is known and deliberately uses ``β₁ Δtₙ₋₁``;
the cost is confined to CFL targeting on one stage when ``Δt`` changes (see
`maybe_prepare_first_time_step!` for the cold-start seeding).
"""
@inline function Oceananigans.Advection.adaptive_advection_timestep(timestepper::AcousticRungeKutta3, clock)
    stage = clock.stage
    completed = ifelse(stage == 1, 3, stage - 1)
    Δt = clock.last_stage_Δt / stage_increment(timestepper, completed)
    Δt_stage = stage_fraction(timestepper, stage) * Δt
    Δt_last = stage_fraction(timestepper, stage) * clock.last_Δt
    return ifelse(isfinite(Δt_stage), Δt_stage, Δt_last)
end

# Stages 2 and 3 update from U⁰. The tendencies of stage 1 are built at the end of the
# previous step, when the current state is the coming Uⁿ.
@inline AtmosphereModels.stage_starts_from_initial_state(::AcousticRungeKutta3, clock) = clock.stage > 1
@inline AtmosphereModels.initial_state_fields(timestepper::AcousticRungeKutta3, model) = timestepper.U⁰

#####
##### One stage of the outer scheme
#####

assemble_stage_forcing!(::AcousticRungeKutta3, model, Δt) = nothing
assemble_post_loop_stage_forcing!(::AcousticRungeKutta3, model, Δt) = nothing

# Wicker–Skamarock re-linearizes the fast operator about each stage's entry state. Nothing reads the
# linearization before the acoustic loop initializes its perturbations, whose launch evaluates it.
# Other steppers launch it separately (`refresh_stage_linearization!`).
folds_stage_linearization(ts) = Val(false)
folds_stage_linearization(::AcousticRungeKutta3) = Val(true)

CompressibleEquations.spends_tendencies(::AcousticRungeKutta3) = true
CompressibleEquations.builds_scalar_tendencies_before_loop(ts::AcousticRungeKutta3) = ts.scalar_tendencies isa PreLoopScalarTendencies

# The round-off treatment of the acoustic loop's recovery of the full state, given the stage's.
acoustic_loop_rounding(timestepper, rounding) = rounding

# On `AcousticRungeKutta3`, the base-state implicit vertical advection tendency folds into the
# perturbation-initialization pass instead of launching a separate pass over `Gⁿ.ρθ`.
folded_implicit_advection_base(ts, model, advection) = nothing

function folded_implicit_advection_base(::AcousticRungeKutta3, model, advection::AdaptiveImplicitVerticalAdvection)
    scheme = vertical_scheme(advection)
    td = OceananigansTimeSteppers.time_discretization(scheme)
    w, _ = advecting_state(model)
    return (scheme, td, w)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Run one stage of an acoustically substepped time stepper, over the interval `β * Δt`: complete
the slow tendencies built by `update_state!`, then execute the linearized-acoustic substep loop,
then update remaining scalars. The stage's updates are rounded with the round-off treatment `rounding`.
With `PostLoopScalarTendencies` the scalar tendencies are rebuilt between the loop and the
scalar update, and `callbacks` with a `TendencyCallsite` fire again on them. The tendencies
of the momentum hold something else by then: the stage has used their memory.
"""
function acoustic_rk3_substep!(model::AtmosphereModel, Δt, β, rounding = RoundToNearest(), callbacks = ();
                               no_rewind = Val(false), begun = Val(false), takes_over = Val(false), linearized = false)
    ts = model.timestepper
    substepper = ts.substepper
    U⁰ = stage_start_state(ts, model)

    # Per-stage cache prep. The linearization coefficients are refreshed
    # to the current RK stage-entry state; the substep perturbations are
    # initialized with a rewind term inside the substep loop so the
    # WS-RK3 invariant still starts from Uⁿ.
    linearize = linearized ? Val(:diagnosed) : folds_stage_linearization(ts)
    linearize === Val(false) && @noinline refresh_stage_linearization!(ts, substepper, model)
    @noinline cache_advecting_state!(model)

    # `update_state!` built the slow tendencies (advection + Coriolis + diffusion; PGF and
    # buoyancy are excluded — those are handled inside the substep loop in linearized form
    # about the RK stage-entry state). Add the boundary flux and closure tendencies to them.
    # With `PostLoopScalarTendencies`, `update_state!` built no scalar tendencies: zero them
    # first, so the boundary flux and closure sources are what the post-loop build adds to.
    @noinline prepare_scalar_tendencies!(ts.scalar_tendencies, model)
    @noinline compute_flux_bc_tendencies!(model)
    @noinline compute_closure_tendencies_of_stage!(model; overwrite = Val(ts.scalar_tendencies isa PostLoopScalarTendencies))

    θ_advection = field_advection_scheme(model.advection, thermodynamic_density_name(model.formulation))
    implicit_advection_base = folded_implicit_advection_base(ts, model, θ_advection)

    # Base-state part of the IMEX vertical-advection split's implicit half (separate on steppers
    # that assemble stage forcing from `Gⁿ.ρθ` before the acoustic loop).
    isnothing(implicit_advection_base) && @noinline add_implicit_advection_tendency!(model)

    # Combine the stored stage tendencies and increments into this stage's slow forcing and
    # start state (a no-op for Wicker–Skamarock RK3, whose stages all start from Uⁿ and apply
    # only the latest tendency). With `PostLoopScalarTendencies` the scalars are assembled after
    # the loop, from their post-loop tendencies.
    @noinline assemble_stage_forcing!(ts, model, Δt)

    # Linearized acoustic substep loop: Nτ substeps of size Δτ = Δt/N.
    refresh_velocities_and_halos = !(ts.scalar_tendencies isa PreLoopScalarTendencies) ||
                                   AtmosphereModels.needs_post_loop_velocities(model.closure) ||
                                   any(field -> needs_implicit_solver(field.boundary_conditions), prognostic_fields(model))
    marches = marches_momentum(model, callbacks)
    stage_end_momentum = marches ? borrowed_momentum(substepper) : model.momentum
    acoustic_rk3_substep_loop!(model, substepper, Δt, β, U⁰, θ_advection, acoustic_loop_rounding(ts, rounding); stage_end_momentum,
                               solves_compute_velocities = marches, refresh_velocities_and_halos, no_rewind, implicit_advection_base, linearize, begun,
                               takes_over)

    # With `PostLoopScalarTendencies`, build the scalar tendencies now, with the transport
    # velocity this loop just averaged, and assemble the scalars' stage forcing from them
    # (see acoustic_substep_helpers.jl).
    @noinline compute_post_loop_scalar_tendencies!(ts.scalar_tendencies, model, Δt, callbacks)

    # Update remaining scalars (tracers) using WS-RK3, their implicit solves included. It runs
    # before the post-loop solves because it ends by moving the condensate content of the mass
    # the tracers' solves sedimented, which then takes the thermodynamic variable's post-loop
    # closure diffusion; that variable's implicit vertical transport was already applied inside
    # the substep loop (see `implicit_sedimentation_step!`).
    @noinline scalar_rk3_substep!(model, β * Δt, rounding)

    # Vertically-implicit solve for the acoustic prognostics (momentum and the thermodynamic
    # variable) over the stage interval β Δt: the implicit remainder of adaptive implicit
    # vertical advection combined with vertically-implicit closure diffusion. A no-op when
    # the timestepper has no implicit solver.
    @noinline implicit_substep!(model, β * Δt, Val(marches))

    return nothing
end

#####
##### Scalar update with time-averaged velocities
#####

function scalar_rk3_substep!(model::AtmosphereModel, Δt_stage, rounding)
    grid = model.grid
    kernel_Δt = kernel_time_step(grid.architecture, grid, Δt_stage)
    return @apply_regionally scalar_substep!(model, Δt_stage, kernel_Δt, rounding)
end

# Round-to-nearest keeps the original kernel, so the default is bitwise unchanged.
launch_rk3_substep!(::RoundToNearest, arch, grid, u, u⁰, G, Δt_stage, key) =
    launch!(arch, grid, :xyz, _rk3_substep!, u, u⁰, G, Δt_stage)

launch_rk3_substep!(rounding, arch, grid, u, u⁰, G, Δt_stage, key) =
    launch!(arch, grid, :xyz, _rounded_rk3_substep!, u, u⁰, G, Δt_stage, rounding, key)

@kernel function _rk3_substep!(u, u⁰, G, Δt_stage)
    i, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] = u⁰[i, j, k] + Δt_stage * G[i, j, k]
end

@kernel function _rounded_rk3_substep!(u, u⁰, G, Δt_stage, rounding, key)
    i, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] = rounded_add(rounding, u⁰[i, j, k], Δt_stage * G[i, j, k], i, j, k, key)
end

#####
##### Time stepping (main entry point)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Seed `clock.last_stage_Δt` before the first step (or for a clock carrying a non-finite value)
with the increment a completed third stage leaves, ``(1 - β₂) Δt`` — what
`adaptive_advection_timestep` inverts at stage 1. `PerturbationAdvection` open boundaries read
the same field.

Also seed the substepper's time-averaged transport velocity before the first tendencies are
built, then freeze the copy that the first stage's implicit remainder splits.
"""
function OceananigansTimeSteppers.maybe_prepare_first_time_step!(model::CompressibleAcousticModel, Δt, callbacks)
    clock = model.clock
    if clock.iteration == 0 || !isfinite(clock.last_stage_Δt)
        clock.last_Δt = Δt
        clock.last_stage_Δt = final_stage_increment(model.timestepper) * Δt
        reconcile_state!(model)

        # Seed the transport velocity *before* the tendencies below: `set!` has already
        # diagnosed `model.velocities` from the initial momentum, and no acoustic loop has run
        # to average over. Without this, stage 1 of step 1 would build its scalar tendencies
        # from the constructor's zeros and transport no tracers vertically.
        seed_time_averaged_velocities!(model.timestepper.substepper, model)
        update_state!(model, callbacks)
        cache_transport_velocity!(model)
    end
    return nothing
end

#####
##### Autonomous full-step graph capture eligibility
#####

is_autonomous_grid(grid) = true
is_autonomous_grid(::MultiRegionGrids) = false
is_autonomous_grid(::MutableGridOfSomeKind) = false

# An array that a condition or a forcing holds must stay in one memory: a recorded step would go on reading the one it was recorded
# with. That of another model may take turns with its start state, and the key of the graph doesn't know it.
is_autonomous_array(::Union{ZeroField, ConstantField}) = true
is_autonomous_array(a::Field) = !changes_memory(a)
is_autonomous_array(a::AbstractArray) = !(a isa AbstractField) && !changes_memory(a)
is_autonomous_array(_) = false

function changes_memory(a)
    is_cow_parent(a) && return true
    p = parent(a)
    return p !== a && changes_memory(p)
end

function has_model_callsite_callback(callbacks)
    return !isempty(callbacks) && any(callback -> callback.callsite isa Union{UpdateStateCallsite, TendencyCallsite}, callbacks)
end

is_autonomous_smagorinsky_coefficient(::Union{Number, LillyCoefficient{<:Number}}) = true
is_autonomous_smagorinsky_coefficient(_) = false

is_autonomous_prandtl(::Number) = true
is_autonomous_prandtl(nt::NamedTuple) = all(is_autonomous_prandtl, values(nt))
is_autonomous_prandtl(_) = false

is_autonomous_closure(closure) = false
is_autonomous_closure(::Nothing) = true
is_autonomous_closure(closures::Tuple) = all(is_autonomous_closure, closures)

function is_autonomous_closure(closure::AnisotropicMinimumDissipation)
    return is_autonomous_diffusivity(closure.Cν) &&
           is_autonomous_diffusivity(closure.Cκ) &&
           (isnothing(closure.Cb) || closure.Cb isa Number)
end

function is_autonomous_closure(closure::Smagorinsky)
    return is_autonomous_smagorinsky_coefficient(closure.coefficient) && is_autonomous_prandtl(closure.Pr)
end

is_autonomous_closure(closure::ScalarDiffusivity) = is_autonomous_diffusivity(closure.ν) && is_autonomous_diffusivity(closure.κ)

is_autonomous_diffusivity(::Union{Nothing, Number}) = true
is_autonomous_diffusivity(nt::NamedTuple) = all(is_autonomous_diffusivity, values(nt))
is_autonomous_diffusivity(diffusivity) = is_autonomous_array(diffusivity)

is_autonomous_microphysics(microphysics) = false
is_autonomous_microphysics(::Nothing) = true

is_autonomous_forcing(forcing) = false
is_autonomous_forcing(::Returns) = true
is_autonomous_forcing(forcing::MultipleForcings) = all(is_autonomous_forcing, forcing.forcings)

function is_autonomous_forcing(r::Relaxation)
    return isnothing(r.transform) && r.rate isa Number &&
           is_autonomous_relaxation_mask(r.mask) && is_autonomous_relaxation_target(r.target)
end

is_autonomous_relaxation_mask(::DirectionalMask) = true
is_autonomous_relaxation_mask(mask) = mask === onefunction || is_autonomous_array(mask)

is_autonomous_relaxation_target(::Union{Number, LinearTarget}) = true
is_autonomous_relaxation_target(target) = target === zerofunction || is_autonomous_array(target)

is_autonomous_field_bcs(field) = true
is_autonomous_field_bcs(field::Field) = is_autonomous_bcs(field.boundary_conditions)

is_autonomous_bcs(::Nothing) = true

function is_autonomous_bcs(bcs::FieldBoundaryConditions)
    return is_autonomous_bc(bcs.west) && is_autonomous_bc(bcs.east) &&
           is_autonomous_bc(bcs.south) && is_autonomous_bc(bcs.north) &&
           is_autonomous_bc(bcs.bottom) && is_autonomous_bc(bcs.top) &&
           is_autonomous_bc(bcs.immersed)
end

is_autonomous_bc(::Nothing) = true
is_autonomous_bc(bc::DefaultBoundaryCondition) = is_autonomous_bc(bc.boundary_condition)
is_autonomous_bc(bc::BoundaryCondition) = is_autonomous_bc_classification(bc.classification) && is_autonomous_bc_condition(bc.condition)
is_autonomous_bc(bc) = false

is_autonomous_bc_classification(::Union{OceananigansBC.Periodic, Gradient, Mixed}) = true
is_autonomous_bc_classification(::Flux{ExplicitTimeDiscretization}) = true
is_autonomous_bc_classification(c::Flux{<:IMEXTimeDiscretization}) = is_autonomous_bc_condition(c.time_discretization.implicit_coefficient)
is_autonomous_bc_classification(::Value{Nothing}) = true
is_autonomous_bc_classification(::NormalFlow{Nothing}) = true
is_autonomous_bc_classification(classification) = false

is_autonomous_wall_state(::Union{Nothing, Number}) = true
is_autonomous_wall_state(state) = is_autonomous_array(state)

is_autonomous_gustiness(::Union{Number, DefaultGustiness, TKEGustiness{<:Number}}) = true
is_autonomous_gustiness(_) = false

is_autonomous_stability_function(::Nothing) = true
is_autonomous_stability_function(::StabilityFunction{<:Number}) = true

function is_autonomous_stability_function(stability_function::FittedStabilityFunction)
    return stability_function.scalar_roughness_length isa Number &&
           stability_function.richardson_number_mapping isa RichardsonNumberMapping{<:Number} &&
           stability_function.stability_function isa StabilityFunction{<:Number}
end

is_autonomous_stability_function(_) = false

is_autonomous_bulk_coefficient(::Number) = true
is_autonomous_bulk_coefficient(_) = false

function is_autonomous_bulk_coefficient(c::PolynomialCoefficient)
    polynomial_ok = isnothing(c.polynomial) || (c.polynomial isa Tuple && all(x -> x isa Number, c.polynomial))
    virtual_potential_temperature_ok = isnothing(c.virtual_potential_temperature) ||
                                       c.virtual_potential_temperature isa NearWallVirtualPotentialTemperature ||
                                       is_autonomous_array(c.virtual_potential_temperature)
    return polynomial_ok && virtual_potential_temperature_ok &&
           is_autonomous_stability_function(c.stability_function) &&
           c.roughness_length isa Number &&
           c.minimum_wind_speed isa Number &&
           c.moisture_availability isa Number
end

function is_autonomous_bulk_bc(c)
    return isnothing(c.filtered_velocities) &&
           is_autonomous_bulk_coefficient(c.coefficient) &&
           is_autonomous_gustiness(c.gustiness)
end

is_autonomous_bc_condition(::Union{Nothing, Number}) = true
is_autonomous_bc_condition(c::MixedCondition) = is_autonomous_bc_condition(c.coefficient) && is_autonomous_bc_condition(c.inhomogeneity)
is_autonomous_bc_condition(c::XZReducedCondition) = is_autonomous_bc_condition(c.condition)

function is_autonomous_bc_condition(c::BulkDragFunction)
    return is_autonomous_bulk_bc(c) && is_autonomous_wall_state(c.surface_temperature)
end

function is_autonomous_bc_condition(c::BulkSensibleHeatFluxFunction)
    return is_autonomous_bulk_bc(c) && isnothing(c.filtered_scalar) &&
           is_autonomous_wall_state(c.surface_temperature)
end

function is_autonomous_bc_condition(c::BulkVaporFluxFunction)
    return is_autonomous_bulk_bc(c) && isnothing(c.filtered_scalar) &&
           is_autonomous_wall_state(c.surface_temperature) &&
           is_autonomous_wall_state(c.surface_relative_humidity)
end

is_autonomous_bc_condition(c::EnergyFluxBoundaryConditionFunction) = is_autonomous_bc_condition(c.condition)
is_autonomous_bc_condition(c::StaticEnergyFluxBoundaryConditionFunction) = is_autonomous_bc_condition(c.condition)
is_autonomous_bc_condition(c::ThetaFluxBoundaryConditionFunction) = is_autonomous_bc_condition(c.condition)
is_autonomous_bc_condition(condition) = is_autonomous_array(condition)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `true` if `time_step!(model, Δt; callbacks)` has no time- or iteration-dependent
host or device state and can be recorded into a single device graph on `architecture(model.grid)`.
"""
is_autonomous_step(model, callbacks = ()) = false

function is_autonomous_step(model::CompressibleAcousticModel, callbacks = ())
    arch = architecture(model.grid)
    supports_graphs(arch) || return false
    model.timestepper isa AcousticRungeKutta3 || return false
    model.timestepper.rounding isa RoundToNearest || return false
    return runs_only_known_code(model, callbacks)
end

# Whether nothing takes part in a step that a user has written, or that depends on the time
function runs_only_known_code(model, callbacks)
    is_autonomous_grid(model.grid) || return false
    isnothing(model.radiation) || return false
    isnothing(model.particles) || return false
    has_field_time_series(typeof(model)) && return false
    has_model_callsite_callback(callbacks) && return false
    is_autonomous_closure(model.closure) || return false
    is_autonomous_microphysics(model.microphysics) || return false
    all(is_autonomous_forcing, values(model.forcing)) || return false
    all(is_autonomous_field_bcs, values(prognostic_fields(model))) || return false
    all(is_autonomous_field_bcs, values(model.microphysical_fields)) || return false
    all(is_autonomous_field_bcs, values(model.velocities)) || return false
    return true
end

uses_adaptive_timestep(scheme) = false
uses_adaptive_timestep(::AdaptiveImplicitVerticalAdvection) = true
uses_adaptive_timestep(scheme::FluxFormAdvection) = uses_adaptive_timestep(scheme.z)

uses_stage_timestep(microphysics) = false

advance_clock_time(time::TT, timestep) where TT = convert(TT, time + timestep)
advance_clock_time(time::AbstractTime, timestep) = time + seconds_to_nanosecond(timestep)

clock_snapshot(clock) = (clock.time, clock.last_Δt, clock.last_stage_Δt, clock.iteration, clock.stage)

function restore_clock!(clock, snapshot)
    clock.time, clock.last_Δt, clock.last_stage_Δt, clock.iteration, clock.stage = snapshot
    return nothing
end

@inline function update_all_adaptive_timesteps!(schemes::Tuple, model)
    update_adaptive_timestep!(first(schemes), model)
    return update_all_adaptive_timesteps!(Base.tail(schemes), model)
end

@inline update_all_adaptive_timesteps!(::Tuple{}, model) = nothing

@inline is_cow_parent(arr) =
    isdefined(OceananigansUtils, :CoWPointerSwapArray) && arr isa getfield(OceananigansUtils, :CoWPointerSwapArray)

# The prognostic fields that take turns with their start state: one bit for each, which says whether it lies in its first memory
@inline cow_parity_bits(::Tuple{}, U, U⁰, bit::UInt64) = zero(UInt64)

@inline function cow_parity_bits(names::Tuple, U, U⁰, bit::UInt64)
    name = first(names)
    p = shares_memory(U[name], U⁰[name]) && AtmosphereModels.cow_parent_parity(parent(U[name]))
    return (p ? bit : zero(UInt64)) | cow_parity_bits(Base.tail(names), U, U⁰, bit << 1)
end

function cow_parity(model)
    U = prognostic_fields(model)
    return cow_parity_bits(keys(U), U, model.timestepper.U⁰, one(UInt64))
end

# These share their memory with a copy until they are computed anew, once in each stage: the vertical velocity that carries the
# tracers (`cache_transport_velocity!`), and that of the state and its dry density (`cache_advecting_state!`)
function fields_and_copies(model)
    substepper = model.timestepper.substepper
    return ((substepper.time_averaged_velocities.w, substepper.time_averaged_vertical_velocity_cache),
            (model.velocities.w, substepper.vertical_velocity_cache),
            (continuity_density(model.dynamics), substepper.density_cache))
end

shares_memory(field, copy) = is_cow_parent(parent(field)) && !isnothing(copy) && is_cow_parent(parent(copy))

function snapshot_cow_slots(model)
    U, U⁰ = prognostic_fields(model), model.timestepper.U⁰
    pairs = (fields_and_copies(model)..., map(name -> (U[name], U⁰[name]), keys(U))...)
    parents = map(pair -> shares_memory(pair...) ? map(parent, pair) : (), pairs)
    all(isempty, parents) && return nothing
    isdefined(OceananigansUtils, :snapshot_cow_slots) || return nothing
    return getfield(OceananigansUtils, :snapshot_cow_slots)(parents)
end

restore_cow_slots!(model, ::Nothing) = nothing

function restore_cow_slots!(model, snapshot)
    isdefined(OceananigansUtils, :restore_cow_slots!) && getfield(OceananigansUtils, :restore_cow_slots!)(snapshot)
    return nothing
end

# What a step does to the memories of the fields, without the step: for one that is replayed
function advance_cow_slots!(model)
    U, U⁰ = prognostic_fields(model), model.timestepper.U⁰
    foreach_name(keys(U)) do name
        field, start_state = U[unval(name)], U⁰[unval(name)]
        shares_memory(field, start_state) && copy_parent!(start_state, field)
    end

    (w̄, w̄_copy), (w, w_copy), (ρᵈ, ρᵈ_copy) = fields_and_copies(model)
    for _ in 1:3      # stages
        shares_memory(w, w_copy) && copy_parent!(w_copy, w)
        shares_memory(ρᵈ, ρᵈ_copy) && copy_parent!(ρᵈ_copy, ρᵈ)
        foreach(prepare_cow_write!, (w̄, w, ρᵈ))
        shares_memory(w̄, w̄_copy) && copy_parent!(w̄_copy, w̄)
    end

    foreach_name(name -> prepare_cow_write!(U[unval(name)]), keys(U))

    # (as `AtmosphereModels.take_tracer_densities!` does at the end of the step)
    densities = tracers_of_step_start(model)
    if AtmosphereModels.computes_tracer_densities(model, densities)
        foreach(AtmosphereModels.exchange_memory!, values(model.tracers), densities)
    end
    return nothing
end

function advance_autonomous_host_state!(model, timestep, next_clock_time)
    clock = model.clock
    ts = model.timestepper
    tick_stage!(clock, ts.β₁ * timestep)
    tick_stage!(clock, (ts.β₂ - ts.β₁) * timestep)
    corrected_timestep = time_difference_in_seconds(next_clock_time, clock.time)
    tick_stage!(clock, corrected_timestep, timestep)
    update_all_adaptive_timesteps!(values(model.advection), model)
    advance_cow_slots!(model)
    return nothing
end

function next_step_stage_timestep(ts, clock, timestep, next_clock_time)
    stage_one_time = advance_clock_time(clock.time, ts.β₁ * timestep)
    stage_two_time = advance_clock_time(stage_one_time, (ts.β₂ - ts.β₁) * timestep)
    DT = typeof(clock.last_stage_Δt)
    corrected_timestep = convert(DT, time_difference_in_seconds(next_clock_time, stage_two_time))
    last_timestep = convert(typeof(clock.last_Δt), timestep)
    stage_timestep = ts.β₁ * (corrected_timestep / final_stage_increment(ts))
    return ifelse(isfinite(stage_timestep), stage_timestep, ts.β₁ * last_timestep)
end

function run_captured_step_body!(model, timestep, arch, entry_clock, entry_cow = nothing; between_steps...)
    if is_capturing_graph(arch)
        clock = model.clock
        post_eager_clock = clock_snapshot(clock)
        post_eager_cow = snapshot_cow_slots(model)
        restore_clock!(clock, entry_clock)
        restore_cow_slots!(model, entry_cow)
        update_all_adaptive_timesteps!(values(model.advection), model)
        try
            eager_acoustic_time_step!(model, timestep, (); between_steps...)
        finally
            restore_clock!(clock, post_eager_clock)
            restore_cow_slots!(model, post_eager_cow)
            update_all_adaptive_timesteps!(values(model.advection), model)
        end
    else
        without_graph_capture() do
            eager_acoustic_time_step!(model, timestep, (); between_steps...)
        end
    end
    return nothing
end

function captured_acoustic_time_step!(model, timestep; between_steps...)
    clock = model.clock
    ts = model.timestepper
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)

    entry_clock = clock_snapshot(clock)
    entry_cow = snapshot_cow_slots(model)
    entry_iteration = clock.iteration
    next_clock_time = next_time(clock, timestep)

    if any(uses_adaptive_timestep, values(model.advection)) || uses_stage_timestep(model.microphysics)
        entry_stage_timestep = convert(FT, adaptive_advection_timestep(ts, clock))
        final_stage_timestep = convert(FT, next_step_stage_timestep(ts, clock, timestep, next_clock_time))
    else
        entry_stage_timestep = nothing
        final_stage_timestep = nothing
    end

    parity = (cow_parity(model), map(pair -> shares_memory(pair...) && map(AtmosphereModels.memory_number, pair), fields_and_copies(model)))
    key = (timestep, entry_stage_timestep, final_stage_timestep, parity, model, ts.Gⁿ, values(between_steps))

    execute_captured!(ts.graph_cache, arch, key) do
        run_captured_step_body!(model, timestep, arch, entry_clock, entry_cow; between_steps...)
    end

    if clock.iteration == entry_iteration
        advance_autonomous_host_state!(model, timestep, next_clock_time)
    end

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Step forward `model` one time step `Δt` with Wicker–Skamarock RK3 and
linearized acoustic substepping.
"""
function OceananigansTimeSteppers.time_step!(model::CompressibleAcousticModel, Δt; callbacks = ())

    ts = model.timestepper
    # Before a recorded step is replayed
    goes_on = continues!(ts.last_step, model)
    leaves = leaves_to_next_step(model, callbacks)
    takes_over = goes_on && leaves && left_something(ts.last_step)
    takes_over || complete_fields!(model)
    goes_on || fields_were_written!(model)
    maybe_prepare_first_time_step!(model, Δt, callbacks)

    if !isnothing(ts.graph_cache) && model.clock.stage == 1 && is_autonomous_step(model, callbacks)
        captured_acoustic_time_step!(model, Δt; takes_over, leaves)
    else
        eager_acoustic_time_step!(model, Δt, callbacks; takes_over, leaves)
    end

    finish_step!(ts.last_step, model.clock, leaves)
    return nothing
end

# What a step can leave to the next one, whose first stage then computes it in one launch with its start, as the other stages do. Between the
# steps only `complete_fields!` knows that it is missing. So nobody may read or write fields there without calling it, and the step has to run only
# code that we know. Listing `F227` in the environment variable `AEOLUS_INFRA_ENABLE` turns it on.
const LEFT_TO_NEXT_STEP = (:dry_mass_fraction, :transport_density_tendency)

# Held off: with `false`, listing `F227` changes nothing, until it has been timed beside kernels that are compiled for known numbers (F181)
may_leave_work_to_next_step() = false

function leaves_to_next_step(model, callbacks)
    OceananigansUtils.switched_on("F227") && only_steps_touch_fields(model) || return false
    if !may_leave_work_to_next_step()
        @warn "F227 is listed and changes nothing: Breeze.TimeSteppers.may_leave_work_to_next_step() holds it off" maxlog=1
        return false
    end
    return model.timestepper isa AcousticRungeKutta3 && starts_in_one_launch(model.timestepper.substepper, model) &&
           runs_only_known_code(model, callbacks)
end

AtmosphereModels.last_step_of(timestepper::AcousticRungeKutta3) = timestepper.last_step

function OceananigansTimeSteppers.complete_fields!(model::CompressibleAcousticModel)
    timestepper = model.timestepper
    last_step = AtmosphereModels.last_step_of(timestepper)
    left_something(last_step) || return nothing
    compute_dry_mass_fraction!(model)
    cache_transport_density_tendency!(timestepper.scalar_tendencies, timestepper.substepper, model)
    return nothing_is_left!(last_step)
end

# Whether the next stage computes every tracer from `U⁰` and its tendency before anybody reads it, so that the tracers needn't be turned
# back into densities. In between, only flux boundary conditions, the closure's own tendencies and the coefficients
# of the implicit solves could read them: conditions other than the known ones may, and of those a gustiness that is computed from the
# TKE does. Listing `F129a` in the environment variable `AEOLUS_INFRA_DISABLE` turns it off.
function stage_replaces_tracers(model)
    model.timestepper isa AcousticRungeKutta3 && model.timestepper.scalar_tendencies isa PreLoopScalarTendencies || return false
    child_architecture(architecture(model.grid)) isa ReactantState && return false
    (closure_tendencies_read_tracers(model.closure) || may_read_solution(model.closure)) && return false
    conditions_read_tracers(field) = !is_autonomous_field_bcs(field) || may_contain(TKEGustiness, typeof(sides(field.boundary_conditions)))
    return !any(conditions_read_tracers, values(prognostic_fields(model))) && !OceananigansUtils.switched_off("F129a")
end

# Whether the halos in x and y that no cell reads from its neighbors can wait for the end of the step. In between they hold old numbers. Not with
# callbacks, forcings or boundary conditions that we don't know, nor with a microphysics or a closure that has a part from elsewhere, whose kernels may
# read them, and not beside walls, other ranks and other regions. Listing `F155` in the environment variable `AEOLUS_INFRA_DISABLE` turns it off.
leaves_halos_unread(model, callbacks) =
    !OceananigansUtils.switched_off("F155") && wraps_around_itself(model.grid) && runs_only_known_code(model, callbacks) &&
    !has_foreign_part(typeof(model.microphysics)) && !has_foreign_part(typeof(model.closure)) &&
    !isnothing(AtmosphereModels.fields_without_halos(model.closure_fields, model.closure))

# In the first step that a time stepper takes they hold NaN, so that a run with a kernel that reads them all the same ends at once
function takes_its_first_step!(model)
    (; has_run) = model.timestepper
    is_first, has_run[] = !has_run[], true
    return is_first
end

# Whether something of type `T` has a part that neither Julia, Oceananigans nor this package defines, or of which the type doesn't say what it is
function has_foreign_part(T, seen)
    (T === Union{} || T in seen) && return false
    push!(seen, T)
    T isa Union && return has_foreign_part(T.a, seen) || has_foreign_part(T.b, seen)
    T isa DataType && isconcretetype(T) || return true
    T <: AbstractArray && return has_foreign_part(eltype(T), seen)
    Base.moduleroot(parentmodule(T)) in (Core, Base, Oceananigans, Base.moduleroot(@__MODULE__)) || return true
    return any(part -> has_foreign_part(part, seen), fieldtypes(T)) || any(part -> part isa Type && has_foreign_part(part, seen), T.parameters)
end

@generated has_foreign_part(::Type{T}) where T = has_foreign_part(T, Base.IdSet{Any}())

sides(bcs) = (bcs.west, bcs.east, bcs.south, bcs.north, bcs.bottom, bcs.top, bcs.immersed)

# Whether something of type `T` has a part of type `S`, or may have one because the type of a part isn't known
function may_contain(S, T, seen)
    (T === Union{} || T in seen) && return false
    push!(seen, T)
    T isa Union && return may_contain(S, T.a, seen) || may_contain(S, T.b, seen)
    T <: S && return true
    T <: Union{Number, Symbol, Function, AbstractArray, AbstractGrid} && return false
    return !isconcretetype(T) || any(part -> may_contain(S, part, seen), fieldtypes(T))
end

@generated may_contain(::Type{S}, ::Type{T}) where {S, T} = may_contain(S, T, Base.IdSet{Any}())

# Whether the next stage begins behind the tendency of the vertical momentum (`vertical_start_launches`). Nobody may read or change that
# tendency later: no callback, no flux boundary condition and no source of the closure. Listing `F179` in the environment variable
# `AEOLUS_INFRA_DISABLE` turns it off.
begins_next_stage(model, callbacks) =
    starts_in_one_launch(model.timestepper.substepper, model) && !has_model_callsite_callback(callbacks) &&
    !AtmosphereModels.has_flux_bc(model.momentum.ρw.boundary_conditions) &&
    :ρw ∉ AtmosphereModels.closure_tendency_names(model.closure) && !OceananigansUtils.switched_off("F179")

function eager_acoustic_time_step!(model, Δt, callbacks; takes_over = false, leaves = false)
    ts = model.timestepper
    β₁ = ts.β₁
    β₂ = ts.β₂
    β₃ = ts.β₃

    # Compute the next time a priori to reduce floating point error accumulation; `next_time`
    # also serves a calendar clock, whose `time` cannot take a `Δt` in seconds directly.
    tⁿ⁺¹ = next_time(model.clock, Δt)

    # Snapshot outer-step-start state into U⁰ for use by all stages.
    store_initial_state!(model)

    # Stage 1: U* = Uⁿ + (Δt/3) R(Uⁿ); U⁰ was just snapshotted from the live state (`no_rewind`).
    acoustic_rk3_substep!(model, Δt, β₁, RoundToNearest(), callbacks; no_rewind = Val(true), takes_over = Val(takes_over))

    left_to_stage = ((stage_replaces_tracers(model) ? (:tracer_density,) : ())...,
                     (starts_in_one_launch(ts.substepper, model) ? (:dry_mass_fraction, :transport_density_tendency) : ())...,
                     (marches_momentum(model, callbacks) ? (:velocities,) : ())...,
                     (leaves_halos_unread(model, callbacks) ? (:unread_halos, (takes_its_first_step!(model) ? (:spoiled_halos,) : ())...) : ())...)
    begins = begins_next_stage(model, callbacks)
    behind_z = begins ? vertical_start_launches(ts.substepper, model, stage_start_state(ts, model), Δt) : ()
    # (between two stages nobody writes what the linearization is made of, if only known code runs there)
    linearization = :unread_halos in left_to_stage ? linearization_for_diagnosis(ts.substepper, model) : nothing
    linearized = !isnothing(linearization)

    tick_stage!(model.clock, β₁ * Δt)
    AtmosphereModels.update_atmosphere_state!(AtmosphereModels.update_radiation!, model, callbacks;
                                              compute_tendencies = true, left_to_stage, behind_z, linearization)
    # Freeze the transport velocity the scalar tendencies were just built with; the next
    # stage's acoustic loop overwrites the live field before `scalar_substep!` reads it.
    # (With `PostLoopScalarTendencies` the stage refreezes it after its own loop.)
    cache_transport_velocity!(model, left_to_stage)

    # Stage 2: U** = Uⁿ + (Δt/2) R(U*)
    acoustic_rk3_substep!(model, Δt, β₂, RoundToNearest(), callbacks; begun = Val(begins), linearized)

    tick_stage!(model.clock, (β₂ - β₁) * Δt)
    AtmosphereModels.update_state_between_radiation_solves!(model, callbacks; left_to_stage, behind_z, linearization)
    cache_transport_velocity!(model, left_to_stage)

    # Stage 3: Uⁿ⁺¹ = Uⁿ + Δt R(U**). Every stage restarts from Uⁿ, so only this stage's
    # rounding reaches Uⁿ⁺¹, and only this stage takes the time stepper's round-off treatment.
    acoustic_rk3_substep!(model, Δt, β₃, ts.rounding, callbacks; begun = Val(begins), linearized)

    complete_acoustic_time_step!(model, Δt, tⁿ⁺¹, callbacks, ((marches_momentum(model, callbacks) ? (:velocities,) : ())...,
                                                              (leaves ? LEFT_TO_NEXT_STEP : ())...))

    return nothing
end

# The tracers at the start of a step, which nobody reads after its last stage: `store_initial_state!` takes the next ones
function tracers_of_step_start(model)
    model.timestepper isa AcousticRungeKutta3 && !isempty(model.tracers) || return nothing
    U⁰ = model.timestepper.U⁰
    return map(name -> U⁰[name], keys(model.tracers))
end

# Finish an outer step of an `AcousticTimeStepper` after its last stage: land the clock on
# `tⁿ⁺¹`, step the closure prognostics, rebuild the tendencies stage 1 of the next step uses,
# apply the once-per-step microphysics update, and advect particles. `left_to_stage`: what the last
# stage has computed already, see `update_atmosphere_state!`.
function complete_acoustic_time_step!(model, Δt, tⁿ⁺¹, callbacks, left_to_stage = ())
    corrected_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
    tick_stage!(model.clock, corrected_Δt, Δt)

    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)

    # Kessler reads diagnostics, then rebuilds tendencies after updating its prognostics.
    # Keep the preceding pass when Kessler will return early (the same `invalid_time_step`
    # test it applies), or when a tendency callback is present, so that the callback still runs
    # once per stage.
    # TODO: Kessler's internal update_state! does not forward the time stepper's callbacks, so
    # whatever a tendency callback adds to Gⁿ here is overwritten before stage 1 of the next step.
    # Forwarding the callbacks through microphysics_model_update! would fix this and let the pass
    # always be skipped.
    skip_tendencies = skip_pre_microphysics_tendencies(model.microphysics, Δt, callbacks)
    AtmosphereModels.update_state_between_radiation_solves!(model, callbacks; compute_tendencies = !skip_tendencies, left_to_stage,
                                                            spare_tracers = tracers_of_step_start(model))

    # Apply the operator-split microphysics update exactly once per step, on the post-RK
    # state just refreshed by `update_state!`. A no-op for tendency-interface schemes.
    microphysics_model_update!(model.microphysics, model)

    # After the step's last tendency build, which is the one inside the microphysics update for a
    # scheme that refreshes the state itself (`refreshes_state_after_update`): the transport density
    # tendency is the divergence of the mass flux the moisture tendencies were built with, total
    # density included. These tendencies are consumed by stage 1 of the next step, after
    # `freeze_linearization_state!` has reseeded the live field.
    cache_transport_velocity!(model, left_to_stage)

    # Advect particles once per step, over the full Δt, with the velocity of the state
    # just refreshed to tⁿ⁺¹: Xⁿ⁺¹ = Xⁿ + Δt u(Xⁿ, tⁿ⁺¹) — consistent, but first order,
    # and so lower order than the dycore. A stage-wise update is possible in principle
    # (X obeys dX/dt = u like any prognostic), but would need Xⁿ stored alongside the
    # current position, since every Wicker–Skamarock stage restarts from Uⁿ. Pushing
    # with the stage fractions alone would be wrong: β₁ + β₂ + β₃ = 11/6, not 1.
    step_lagrangian_particles!(model, Δt)

    return nothing
end

skip_pre_microphysics_tendencies(microphysics, Δt, callbacks) =
    refreshes_state_after_update(microphysics) && !invalid_time_step(Δt) &&
    !any(callback -> callback.callsite isa TendencyCallsite, callbacks)

#####
##### Time-averaged velocity for scalar transport (WRF/MPAS dynamics-transport split)
#####
##### Override `transport_velocities` to return the velocity averaged over
##### the previous stage's substep loop. The MAIN consumer is
##### `update_state!`'s `compute_tendencies!` between RK stages, which
##### computes Gⁿ for **moisture, tracers, chemistry, TKE** using
##### `transport_velocities(model)` — those tendencies are then applied by
##### the next stage's `scalar_rk3_substep!` (or the next outer step's stage
##### 1). Like WRF's `rk_scalar_tend` (called with `grid%ru_m, grid%rv_m,
##### grid%ww_m`) and MPAS's `ruAvg`-driven tracer transport, scalars are
##### advected by the acoustic-mean velocity rather than the RK predictor.
##### The stage alignment differs by default, though: WRF builds these tendencies
##### inside the stage, after its own substep loop, while Breeze builds them between
##### stages and so advects with the *preceding* loop's average (issue #1089).
##### `PostLoopScalarTendencies` (`post_loop_scalar_tendencies = true`) restores
##### WRF's alignment; see acoustic_substep_helpers.jl.
#####
##### Theta's slow tendency does NOT consume this — `thermodynamic_transport_velocities`
##### routes it to `model.velocities` (matching WRF's `rk_tendency`; see
##### `slow_thermodynamic_velocities`). Mixing the two paths creates a feedback
##### loop that destabilizes a rest atmosphere at production Δt. Its condensate
##### sedimentation term alone reads the tracers' transport velocity, pairing its
##### content fluxes with the mass fluxes the tracer tendencies apply.
#####
##### The implicit remainder of a scalar update must split the SAME velocity
##### its explicit fraction was scaled by, so `scalar_substep!` reads a frozen
##### copy (`cache_transport_velocity!`) instead of this live field — by then
##### the stage's own acoustic loop has already rebuilt it. At outer-step start
##### `freeze_linearization_state!` seeds the live field with `model.velocities`
##### for whatever reads it before the first loop finalizes, and
##### `maybe_prepare_first_time_step!` seeds it before the very first tendency
##### computation so stage 1 of step 1 splits a physical velocity.
#####

function AtmosphereModels.transport_velocities(model::AtmosphereModel{<:CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing},
                                                                      <:Any, <:Any, <:AcousticTimeStepper})
    sub = model.timestepper.substepper
    return (u = sub.time_averaged_velocities.u,
            v = sub.time_averaged_velocities.v,
            w = sub.time_averaged_velocities.w)
end

function AtmosphereModels.transport_velocities(model::AtmosphereModel{<:TerrainCompressibleDynamics,
                                                                      <:Any, <:Any, <:AcousticTimeStepper})
    sub = model.timestepper.substepper
    return (u = sub.time_averaged_velocities.u,
            v = sub.time_averaged_velocities.v,
            w = sub.time_averaged_velocities.w)
end

# `update_state!` builds the slow tendencies the stages apply: momentum without the pressure-gradient
# force and buoyancy, which the substep loop integrates, and the thermodynamic variable advected by
# the RK predictor velocity rather than the time-averaged transport velocity. It builds the scalar
# tendencies too, unless the stepper rebuilds them after each stage's loop.
AtmosphereModels.slow_dynamics(::AcousticTimeStepper, dynamics) = SlowDynamics(dynamics)
AtmosphereModels.scalar_tendencies_in_update_state(ts::AcousticTimeStepper) =
    scalar_tendencies_in_update_state(ts.scalar_tendencies)
AtmosphereModels.thermodynamic_transport_velocities(model::CompressibleAcousticModel) = slow_thermodynamic_velocities(model)

# The acoustic loop moves the dry density with the momentum perturbation (ρu)′ of its substeps and the
# thermodynamic density with θᴸ (ρu)′, where θᴸ is θ at the entry of the stage. Its transport velocity
# ⟨u⟩ = (ρuᴸ + ⟨(ρu)′⟩) / ℑ(ρᴸ) averages the perturbation over the stage, so the seam budget of the
# loop's fluxes is that of the flux of the mean momentum ⟨u⟩ ℑ(ρᴸ), with ρᴸ = ρᵈ − ρ′ the density the
# stage started from, less that of the flux of the momentum ρuᴸ at the entry of the stage.
# In cloud the loop's flux carries θᴸ + Λᴴ, and the end of the stage takes the content ∇·(Λᴴ M) of
# its flux back off (`remove_moisture_content!`), so the mean flux carries θᴸ alone, like the entry one.
function AtmosphereModels.acoustic_divergences(model::CompressibleAcousticModel)
    substepper = model.timestepper.substepper
    advection = field_advection_scheme(model.advection, thermodynamic_density_name(model.formulation))
    CompressibleEquations.marches(model, substepper, advection, CompressibleEquations.known_start(model, nothing, Val(false))) &&
        throw(ArgumentError("The substeps of this model don't store ρ′. List F166 in the environment variable AEOLUS_INFRA_DISABLE to get these divergences."))
    ρᵈ = continuity_density(model.dynamics)
    ρθ = thermodynamic_density(model.formulation)
    ρᴸ = ρᵈ - substepper.density_perturbation
    mean_ρu = substepper.time_averaged_velocities.u * ρᴸ
    mean_ρv = substepper.time_averaged_velocities.v * ρᴸ
    θᴸ = substepper.linearization_potential_temperature - substepper.fixed_composition_sensitivity
    entry = acoustic_flux_divergences(model.grid, ρθ / ρᵈ, model.momentum.ρu, model.momentum.ρv)
    mean = acoustic_flux_divergences(model.grid, θᴸ, mean_ρu, mean_ρv)
    return (; entry, mean)
end

acoustic_flux_divergences(grid, θ, ρu, ρv) =
    (KernelFunctionOperation{Center, Center, Center}(div_xyᶜᶜᶜ, grid, ρu, ρv),
     KernelFunctionOperation{Center, Center, Center}(div_xy_ρUθ, grid, θ, ρu, ρv))

# The loop's pressure ramps with the moisture tendencies in the tendency storage, or, when they
# are built after the loop, with those the stage before built (see `PostLoopScalarTendencies`).
CompressibleEquations.moisture_forcing(ts::AcousticRungeKutta3, model, name) =
    stage_moisture_forcing(ts.scalar_tendencies, ts, model, name)

stage_moisture_forcing(::PreLoopScalarTendencies, ts, model, name) = ts.Gⁿ[name]
stage_moisture_forcing(timing::PostLoopScalarTendencies, ts::AcousticRungeKutta3, model, name) =
    timing.previous_tendencies[name]

# An adiabatic-balance twin that keeps split-explicit dynamics is stepped by the production
# model's own scheme.
const SplitExplicitCompressibleDynamics = CompressibleDynamics{<:SplitExplicitTimeDiscretization}

AtmosphereModels.adiabatic_twin_timestepper(::AcousticRungeKutta3, ::SplitExplicitCompressibleDynamics) =
    :AcousticRungeKutta3, NamedTuple()

Oceananigans.prognostic_state(timestepper::AcousticTimeStepper) =
    (substepper = Oceananigans.prognostic_state(timestepper.substepper),)

# With `PostLoopScalarTendencies` the first stage after a restart gives its loop the moisture and
# condensate tendencies that the last stage before it built, which nothing can rebuild.
AtmosphereModels.timestepper_prognostic_state(timestepper::AcousticTimeStepper, model) =
    merge(Oceananigans.prognostic_state(timestepper),
          previous_tendency_state(timestepper.scalar_tendencies, timestepper, model))

previous_tendency_state(::PreLoopScalarTendencies, timestepper, model) = NamedTuple()

function previous_tendency_state(::PostLoopScalarTendencies, timestepper, model)
    names = moisture_forcing_names(model.microphysics)
    previous_tendencies = NamedTuple{names}(map(name -> previous_scalar_tendency(timestepper, name), names))
    return (; previous_scalar_tendencies = Oceananigans.prognostic_state(previous_tendencies))
end

# Where the time stepper keeps the tendency of `name` that the stage before built.
previous_scalar_tendency(timestepper::AcousticRungeKutta3, name) = timestepper.scalar_tendencies.previous_tendencies[name]

function Oceananigans.restore_prognostic_state!(restored::AcousticTimeStepper, from)
    Oceananigans.restore_prognostic_state!(restored.substepper, from.substepper)
    hasproperty(from, :previous_scalar_tendencies) &&
        restore_previous_tendencies!(restored.scalar_tendencies, restored, from.previous_scalar_tendencies)
    return restored
end

restore_previous_tendencies!(::PreLoopScalarTendencies, restored, from) = nothing

function restore_previous_tendencies!(::PostLoopScalarTendencies, restored, from)
    for name in keys(from)
        Oceananigans.restore_prognostic_state!(previous_scalar_tendency(restored, name), from[name])
    end
    return nothing
end

Oceananigans.restore_prognostic_state!(timestepper::AcousticTimeStepper, ::Nothing) = timestepper
