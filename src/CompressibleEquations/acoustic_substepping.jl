#####
##### Acoustic substepping for CompressibleDynamics
#####
##### Evolves linearized acoustic perturbations (primes) about the stage-entry state Uᴸ, refreshed each
##### outer stage (Skamarock & Klemp 2008):  ρ′=ρ−ρᴸ, (ρθ)′=ρθ−ρθᴸ, (ρu)′=ρu−ρuᴸ (and v,w).
##### θᴸ=ρθᴸ/ρᴸ and the pressure coefficient Cᴸ=∂p/∂(ρθ) (see `refresh_linearization_basic_state!`) are
##### cached per stage; ρᴸ,ρθᴸ,pᴸ,(ρu/v/w)ᴸ are read live (the loop never mutates them) and are the
##### recovery base.  Linearized equations integrated by the loop:
#####
#####   ∂t ρ′    + ∇·((ρu)′,(ρv)′,(ρw)′)      = Gˢρ
#####   ∂t (ρθ)′ + ∇·(θᴸ·((ρu)′,(ρv)′,(ρw)′)) = Gˢρθ
#####   ∂t (ρu)′ + ∂x pᴸ + ∂x(Cᴸ(ρθ)′)        = Gˢρu     (PGF = gradient of cell-centered Cᴸ(ρθ)′)
#####   ∂t (ρv)′ + ∂y pᴸ + ∂y(Cᴸ(ρθ)′)        = Gˢρv
#####   ∂t (ρw)′ +         ∂z(Cᴸ(ρθ)′) + g·ρ′ = Gˢρw
#####
##### Time discretization: horizontal momentum is forward-Euler, with the frozen ∇pᴸ and the
##### perturbation horizontal PGF applied on every substep. Vertical ((ρw)′,(ρθ)′,ρ′) coupling is off-centered Crank-Nicolson (`forward_weight` ω:
##### 0.5 = centered, >0.5 = dissipative), reducing to a tridiagonal Schur solve for (ρw)′ at z-faces.
##### Each stage then recovers ρ=ρᴸ+ρ′, ρθ=ρθᴸ+(ρθ)′, … and diagnoses velocities.
#####
##### Kernel args ρ′, ρθ′, ρu′, ρv′, ρw′ map to struct fields density_perturbation,
##### density_potential_temperature_perturbation, momentum_perturbation.{u,v,w}; predictors carry ★
##### (ρ′★, ρθ′★). (σ, η are reserved for vertical coordinates, so primes are used throughout.)
##### Public derivation: docs/src/compressible_dynamics.md.
##### Refs: Wicker & Skamarock 2002 (MWR 130, 2088); Klemp et al. 2018 (MWR 146, 1911).
#####

using KernelAbstractions: @kernel, @index

using Oceananigans: Field, CenterField, XFaceField, YFaceField, ZFaceField, architecture, location
using Oceananigans.Models: boundary_condition_args
using Oceananigans.MultiRegion: MultiRegionField, MultiRegionGrids, YinYangGridOfSomeKind
using Oceananigans: fields
using Oceananigans.Advection: AdaptiveImplicitVerticalAdvection, vertical_scheme, implicit_vertical_velocityᶜᶜᶠ, exceeds_explicit_limit, previous_Δz⁻¹ᶜᶜᶠ
using Oceananigans.TimeSteppers: time_discretization
using Oceananigans.ImmersedBoundaries: MutableGridOfSomeKind
using Oceananigans.Grids: ZDirection, rnode, znode, node, Periodic, TwoSided, Closed
using Oceananigans.Solvers: AsksOnceAColumn, BatchedTridiagonalSolver, column_scratch_width, compute_factorization!, factors_of_level!, factors_of_system!, first_pivot!, factors_for_solve,
                            is_identity, mark_columns!, solve!, masked_multiply
using Oceananigans.TurbulenceClosures: vertically_implicit_closures, may_read_solution, VerticallyImplicitDiffusionLowerDiagonal,
                                      VerticallyImplicitDiffusionDiagonal, VerticallyImplicitDiffusionUpperDiagonal
using Oceananigans.Operators: Operators
using Oceananigans.Operators:
    ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, ∂zᶜᶜᶠ,
    ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ, ℑzᵃᵃᶜ,
    δxᶠᵃᵃ, δyᵃᶠᵃ, δzᵃᵃᶠ, δxᶜᵃᵃ, δyᵃᶜᵃ, δzᵃᵃᶜ,
    Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ,
    Ax_qᶠᶜᶜ, Ay_qᶜᶠᶜ,
    Δz⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶠ,
    Δxᶠᶜᶜ,
    Δyᶜᶠᶜ,
    Axᶠᶜᶜ, Ayᶜᶠᶜ, Azᶜᶜᶠ, V⁻¹ᶜᶜᶜ

using Oceananigans.Utils: DifferenceOfArrays, RunningSum, StoredBeside, StoredWhenRead, SumOfArrays, ThisLevel, TwoLevels, latest, replacing, total
using Oceananigans.Utils: launch!, launch_together!, GraphCache, execute_captured!, supports_graphs, switched_off, switched_on, active_data, line_bound,
                          AdaptiveVerticallyImplicitDiscretization
using Oceananigans.BoundaryConditions: fill_halo_regions!, BoundaryCondition, NormalFlow, needs_implicit_solver

using Oceananigans.Architectures: CPU, GPU, ReactantState, child_architecture
using Oceananigans.Grids: AbstractGrid, Flat, Bounded, Center, Face, peripheral_node,
                          topology,
                          minimum_xspacing, minimum_yspacing, minimum_zspacing

using Adapt: Adapt, adapt
using Breeze.AtmosphereModels: DensityWeightedImplicitOperator, implicit_closure_operator_key, same_memory, cow_parent_parity, prepare_cow_write!,
                              FastestFalls, OutflowEnabledVelocity, fastest_fall

#####
##### Section 1 — Substepper struct
#####

"""
$(TYPEDEF)

Storage and parameters for the split-explicit acoustic substepper (scheme described in the module
header). θᴸ=ρθᴸ/ρᴸ and Cᴸ are cached once per stage (recomputing inline per call is much slower on
H100); ρᴸ, ρθᴸ, pᴸ and the stage-entry momenta are read live from `model.dynamics.*` /
`model.momentum.*` (untouched by the loop) and are the recovery base for `_recover_full_state!` — no
snapshot fields. The vertical solve is a (possibly off-centered) Crank-Nicolson tridiagonal Schur system
for (ρw)′.

Fields:
- `substeps`: acoustic substeps N per Δt (`nothing` ⇒ adaptive via `acoustic_cfl`).
- `acoustic_cfl`: target horizontal acoustic Courant number for the adaptive count (default 0.5).
- `minimum_horizontal_spacing`: the grid's smallest horizontal spacing, which the adaptive count
  measures the acoustic Courant number against; computed once, when the substepper is built.
- `forward_weight`: CN off-centering ω (0.5 = centered; default 0.65).
- `damping`, `substep_distribution`: divergence-damping strategy; substep allocation across the outer stages.
- `linearization_potential_temperature` (θᴸ), `linearization_pressure_coefficient` (Cᴸ, the slope
  ∂p/∂(ρθ) of the equation of state at the stage-entry state): per-stage caches, see
  `refresh_linearization_basic_state!`.
- `density_perturbation` (ρ′; with `marches` plausible but old after a step: list `F166` in `AEOLUS_INFRA_DISABLE` to use it), `density_potential_temperature_perturbation` ((ρθ)′),
  `momentum_perturbation` ((ρu/v/w)′ as `.u/.v/.w`): perturbation prognostics advanced in the loop.
- `density_predictor`, `density_potential_temperature_predictor`: explicit predictors before the vertical solve.
- `previous_density_potential_temperature_perturbation`: prior-substep (ρθ)′, for Klemp 2018 damping.
- `time_averaged_velocities`: acoustic-mean velocity for non-acoustic scalar transport (moisture/tracers/
  chemistry/TKE); the slow ρθ tendency uses the current RK predictor velocity instead, not this cache.
- `slow_vertical_momentum_tendency` (Gˢρw, z-faces): advection+Coriolis+closure+forcing (PGF/buoyancy
  excluded — those are in the fast operator).
- `vertical_solver`: factorized `BatchedTridiagonalSolver` of the implicit (ρw)′ update, factored once
  per stage (`factor_vertical_solver!`) so that each substep solves by substitution.
- `vertical_velocity_cache`, `density_cache`: the stage-entry predictor velocity and the dry
  density that weights it, frozen for `implicit_substep!` (see `cache_advecting_state!`); `nothing` without
  adaptive-implicit advection.
- `time_averaged_vertical_velocity_cache`: the acoustic-mean transport velocity the moisture and
  tracer tendencies were built with, frozen for `scalar_substep!` and for the thermodynamic
  tendency's condensate sedimentation term (see `cache_transport_velocity!`).
- `seam_face_velocities`: the time-averaged velocities at the faces between the panels of a Yin-Yang grid,
  kept across the halo fill of `time_averaged_velocities` (see `compute_seam_face_velocities!`); `nothing`
  on other grids.
- `graph_cache`: optional `Oceananigans.Utils.GraphCache` for recording and replaying the
  inner acoustic substep loop on supported serial GPU architectures; `nothing` when disabled or unsupported.
"""
struct AcousticSubstepper{N, FT, D, AD, US, CF, TD, MP, TAV, GT, TS, WC, DC, TWC, IS, SV, CG}
    substeps :: N
    acoustic_cfl :: FT
    minimum_horizontal_spacing :: FT
    forward_weight :: FT
    thermodynamic_tendency_factor :: FT
    vertical_momentum_tendency_factor :: FT
    vertical_pressure_tendency_factor :: FT
    final_stage_vertical_pressure_tendency_factor :: FT
    damping :: D
    substep_distribution :: AD
    sponge :: US
    # Open-boundary relaxation factor α for `ρ′,(ρθ)′` (issue #738).
    open_boundary_relaxation :: FT

    # Linearization basic state θᴸ and Cᴸ, derived per stage from live model fields
    # (`model.dynamics.dry_density`, `model.dynamics.total_density`, the moisture and the
    # formulation's prognostic ρθ field — untouched by the substep loop, so they hold the
    # stage-entry state throughout and serve as the recovery base in `_recover_full_state!`).
    linearization_potential_temperature :: CF     # θᴸ + Λᴴ, what the loop's flux of its pressure carries (see Section 3b)
    linearization_pressure_coefficient :: CF
    fixed_composition_sensitivity :: CF           # Λᴴ, cached with θᴸ and Cᴸ
    transport_density_tendency :: TD              # dry air's share of the divergence of the moisture's transport mass flux
    scaled_thermodynamic_tendency :: TD           # ς (Gρᵡ + Gᵂ), the slow forcing of the loop's pressure, rebuilt at each stage start
    stage_end_moisture_content :: TD              # what the loop's pressure holds at the stage's end besides (ρᵡ)′ and the loop's own flux

    density_perturbation :: CF
    density_potential_temperature_perturbation :: CF
    momentum_perturbation :: MP

    density_predictor :: CF
    density_potential_temperature_predictor :: CF
    previous_density_potential_temperature_perturbation :: CF

    # Acoustic-mean velocity for non-acoustic scalar transport (WRF/MPAS split; see docstring).
    time_averaged_velocities :: TAV

    slow_vertical_momentum_tendency :: GT
    vertical_solver :: TS

    vertical_velocity_cache :: WC                 # stage-entry predictor w, split by momentum and ρθ
    density_cache :: DC                           # stage-entry ρᵈ; `nothing` without adaptive-implicit advection
    time_averaged_vertical_velocity_cache :: TWC  # acoustic-mean w the moisture and tracer tendencies were built with
    implicit_advection_solver :: IS               # factorized solver of the (ρθ)′ implicit-advection system, factored per stage; `nothing` without AIVA
    seam_face_velocities :: SV                    # acoustic-mean u, v at the east and north faces of Yin-Yang panels; `nothing` on other grids
    graph_cache :: CG                             # optional device graph cache for the inner substep loop; `nothing` when disabled/unsupported
end

Adapt.adapt_structure(to, a::AcousticSubstepper) =
    AcousticSubstepper(a.substeps,
                       a.acoustic_cfl,
                       a.minimum_horizontal_spacing,
                       a.forward_weight,
                       a.thermodynamic_tendency_factor,
                       a.vertical_momentum_tendency_factor,
                       a.vertical_pressure_tendency_factor,
                       a.final_stage_vertical_pressure_tendency_factor,
                       adapt(to, a.damping),
                       a.substep_distribution,
                       adapt(to, a.sponge),
                       a.open_boundary_relaxation,
                       adapt(to, a.linearization_potential_temperature),
                       adapt(to, a.linearization_pressure_coefficient),
                       adapt(to, a.fixed_composition_sensitivity),
                       adapt(to, a.transport_density_tendency),
                       adapt(to, a.scaled_thermodynamic_tendency),
                       adapt(to, a.stage_end_moisture_content),
                       adapt(to, a.density_perturbation),
                       adapt(to, a.density_potential_temperature_perturbation),
                       adapt(to, a.momentum_perturbation),
                       adapt(to, a.density_predictor),
                       adapt(to, a.density_potential_temperature_predictor),
                       adapt(to, a.previous_density_potential_temperature_perturbation),
                       adapt(to, a.time_averaged_velocities),
                       adapt(to, a.slow_vertical_momentum_tendency),
                       adapt(to, a.vertical_solver),
                       adapt(to, a.vertical_velocity_cache),
                       adapt(to, a.density_cache),
                       adapt(to, a.time_averaged_vertical_velocity_cache),
                       adapt(to, a.implicit_advection_solver),
                       adapt(to, a.seam_face_velocities),
                       adapt(to, a.graph_cache))

@regional AcousticSubstepper

#####
##### Halo fills of the substep loop
#####

# The substep kernels differentiate and interpolate with the topology-aware operators below, which
# wrap periodic indices and reproduce the default halo images on bounded sides (zero scalar
# gradients; terrain metrics read the grid's own, static halos). Wall-normal momentum perturbations
# are zeroed explicitly, including for prescribed flow. So only distributed connections need
# substep halo exchanges.

fill_substep_halos!(fields, model) = fill_substep_halos!(fields, model.grid)
fill_substep_halos!(fields, grid::AbstractGrid) = fill_architecture_halos!(fields, architecture(grid))
fill_architecture_halos!(fields, ::Union{CPU, GPU}) = nothing
fill_architecture_halos!(fields, arch) = fill_halo_regions!(fields)

# The regions of a multi-region grid are connected through their halos, which the kernels read
# like those of distributed ranks. Horizontal momentum is filled as a pair, `(ρu′, ρv′)`, since a
# Yin-Yang grid rotates it across panels.
fill_substep_halos!(fields, grid::MultiRegionGrids) = fill_halo_regions!(fields)

# Height-coordinate predictors are column-local; terrain grids exchange halos for horizontal slope terms.
@inline fill_predictor_halos!(dynamics, ρθ′★, model) = nothing

# TODO: delete this block once Oceananigans' topology-aware operators dispatch on every `AbstractGrid`
# and include the interpolations (CliMA/Oceananigans.jl#6520), and import `δxTᶠᵃᵃ`, `δyTᵃᶠᵃ`,
# `δxTᶜᵃᵃ`, `δyTᵃᶜᵃ`, `ℑxTᶠᵃᵃ`, `ℑyTᵃᶠᵃ`, `ℑxTᶜᵃᵃ`, `ℑyTᵃᶜᵃ` from Oceananigans.Operators. Oceananigans
# 0.118 defines the differences for underlying grids only, so an immersed grid falls back to the
# halo-reading `δx`, `δy`. These copies dispatch on `AbstractGrid` (so `f` is evaluated on the
# immersed grid itself), and the x-face operators also treat a `Closed` right wall, where the terrain
# correction evaluates them (i = Nx + 1). Convention: `δxTᶠᵃᵃ`, `ℑxTᶠᵃᵃ` take a cell-centered `f`,
# whose difference vanishes and whose image is the wall cell at a `Closed` wall; `δxTᶜᵃᵃ`, `ℑxTᶜᵃᵃ`
# take an x-face `f`, which vanishes at a `Closed` wall.
const AGXP = AbstractGrid{FT, Periodic} where FT
const AGXS = AbstractGrid{FT, TwoSided{L, R}} where {FT, L, R}
const AGYP = AbstractGrid{FT, <:Any, Periodic} where FT
const AGYS = AbstractGrid{FT, <:Any, TwoSided{L, R}} where {FT, L, R}

# Fallbacks (Flat; folded topologies of underlying grids, which Oceananigans treats)
@inline δxTᶠᵃᵃ(i, j, k, grid, f, args...) = Operators.δxTᶠᵃᵃ(i, j, k, grid, f, args...)
@inline δyTᵃᶠᵃ(i, j, k, grid, f, args...) = Operators.δyTᵃᶠᵃ(i, j, k, grid, f, args...)
@inline δxTᶜᵃᵃ(i, j, k, grid, f, args...) = Operators.δxTᶜᵃᵃ(i, j, k, grid, f, args...)
@inline δyTᵃᶜᵃ(i, j, k, grid, f, args...) = Operators.δyTᵃᶜᵃ(i, j, k, grid, f, args...)

@inline ℑxTᶠᵃᵃ(i, j, k, grid, f, args...) = ℑxᶠᵃᵃ(i, j, k, grid, f, args...)
@inline ℑyTᵃᶠᵃ(i, j, k, grid, f, args...) = ℑyᵃᶠᵃ(i, j, k, grid, f, args...)
@inline ℑxTᶜᵃᵃ(i, j, k, grid, f, args...) = ℑxᶜᵃᵃ(i, j, k, grid, f, args...)
@inline ℑyTᵃᶜᵃ(i, j, k, grid, f, args...) = ℑyᵃᶜᵃ(i, j, k, grid, f, args...)

# Periodic: wrap the indices
@inline δxTᶠᵃᵃ(i, j, k, grid::AGXP, f, args...) = f(i, j, k, grid, args...) - f(ifelse(i == 1, grid.Nx, i - 1), j, k, grid, args...)
@inline δyTᵃᶠᵃ(i, j, k, grid::AGYP, f, args...) = f(i, j, k, grid, args...) - f(i, ifelse(j == 1, grid.Ny, j - 1), k, grid, args...)

@inline δxTᶠᵃᵃ(i, j, k, grid::AGXP, c::AbstractArray) = @inbounds c[i, j, k] - c[ifelse(i == 1, grid.Nx, i - 1), j, k]
@inline δyTᵃᶠᵃ(i, j, k, grid::AGYP, c::AbstractArray) = @inbounds c[i, j, k] - c[i, ifelse(j == 1, grid.Ny, j - 1), k]

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXP, f, args...) = f(ifelse(i == grid.Nx, 1, i + 1), j, k, grid, args...) - f(i, j, k, grid, args...)
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYP, f, args...) = f(i, ifelse(j == grid.Ny, 1, j + 1), k, grid, args...) - f(i, j, k, grid, args...)

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXP, u::AbstractArray) = @inbounds u[ifelse(i == grid.Nx, 1, i + 1), j, k] - u[i, j, k]
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYP, v::AbstractArray) = @inbounds v[i, ifelse(j == grid.Ny, 1, j + 1), k] - v[i, j, k]

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXP{FT}, f, args...) where FT = FT(0.5) * (f(ifelse(i == 1, grid.Nx, i - 1), j, k, grid, args...) + f(i, j, k, grid, args...))
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYP{FT}, f, args...) where FT = FT(0.5) * (f(i, ifelse(j == 1, grid.Ny, j - 1), k, grid, args...) + f(i, j, k, grid, args...))

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXP{FT}, c::AbstractArray) where FT = @inbounds FT(0.5) * (c[ifelse(i == 1, grid.Nx, i - 1), j, k] + c[i, j, k])
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYP{FT}, c::AbstractArray) where FT = @inbounds FT(0.5) * (c[i, ifelse(j == 1, grid.Ny, j - 1), k] + c[i, j, k])

@inline ℑxTᶜᵃᵃ(i, j, k, grid::AGXP{FT}, f, args...) where FT = FT(0.5) * (f(i, j, k, grid, args...) + f(ifelse(i == grid.Nx, 1, i + 1), j, k, grid, args...))
@inline ℑyTᵃᶜᵃ(i, j, k, grid::AGYP{FT}, f, args...) where FT = FT(0.5) * (f(i, j, k, grid, args...) + f(i, ifelse(j == grid.Ny, 1, j + 1), k, grid, args...))

@inline ℑxTᶜᵃᵃ(i, j, k, grid::AGXP{FT}, u::AbstractArray) where FT = @inbounds FT(0.5) * (u[i, j, k] + u[ifelse(i == grid.Nx, 1, i + 1), j, k])
@inline ℑyTᵃᶜᵃ(i, j, k, grid::AGYP{FT}, v::AbstractArray) where FT = @inbounds FT(0.5) * (v[i, j, k] + v[i, ifelse(j == grid.Ny, 1, j + 1), k])

# Closed walls: no flux across either wall for a cell-centered `f` (`δ`), whose image across the
# wall is the wall cell (`ℑ`); no penetration for an x-face `f` (`impenetrable_difference`).
@inline δxTᶠᵃᵃ(i, j, k, grid::AGXS{FT, L, R}, f, args...) where {FT, L, R} =
    ifelse(((L === Closed) & (i == 1)) | ((R === Closed) & (i == grid.Nx + 1)), zero(FT), δxᶠᵃᵃ(i, j, k, grid, f, args...))
@inline δyTᵃᶠᵃ(i, j, k, grid::AGYS{FT, L, R}, f, args...) where {FT, L, R} =
    ifelse(((L === Closed) & (j == 1)) | ((R === Closed) & (j == grid.Ny + 1)), zero(FT), δyᵃᶠᵃ(i, j, k, grid, f, args...))

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXS{FT, L, R}, f, args...) where {FT, L, R} =
    FT(0.5) * (f(ifelse((L === Closed) & (i == 1), i, i - 1), j, k, grid, args...) +
               f(ifelse((R === Closed) & (i == grid.Nx + 1), i - 1, i), j, k, grid, args...))
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYS{FT, L, R}, f, args...) where {FT, L, R} =
    FT(0.5) * (f(i, ifelse((L === Closed) & (j == 1), j, j - 1), k, grid, args...) +
               f(i, ifelse((R === Closed) & (j == grid.Ny + 1), j - 1, j), k, grid, args...))

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXS{FT, L, R}, c::AbstractArray) where {FT, L, R} =
    @inbounds FT(0.5) * (c[ifelse((L === Closed) & (i == 1), i, i - 1), j, k] + c[ifelse((R === Closed) & (i == grid.Nx + 1), i - 1, i), j, k])
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYS{FT, L, R}, c::AbstractArray) where {FT, L, R} =
    @inbounds FT(0.5) * (c[i, ifelse((L === Closed) & (j == 1), j, j - 1), k] + c[i, ifelse((R === Closed) & (j == grid.Ny + 1), j - 1, j), k])

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXS{<:Any, L, R}, f, args...) where {L, R} =
    Operators.impenetrable_difference(f(i + 1, j, k, grid, args...), f(i, j, k, grid, args...),
                                      (L === Closed) & (i == 1), (R === Closed) & (i == grid.Nx))
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYS{<:Any, L, R}, f, args...) where {L, R} =
    Operators.impenetrable_difference(f(i, j + 1, k, grid, args...), f(i, j, k, grid, args...),
                                      (L === Closed) & (j == 1), (R === Closed) & (j == grid.Ny))

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXS{<:Any, L, R}, u::AbstractArray) where {L, R} =
    @inbounds Operators.impenetrable_difference(u[i + 1, j, k], u[i, j, k], (L === Closed) & (i == 1), (R === Closed) & (i == grid.Nx))
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYS{<:Any, L, R}, v::AbstractArray) where {L, R} =
    @inbounds Operators.impenetrable_difference(v[i, j + 1, k], v[i, j, k], (L === Closed) & (j == 1), (R === Closed) & (j == grid.Ny))

# Vertical counterparts on a `Bounded` z, which Oceananigans has no convention for: a cell-centered
# `f` has zero-gradient images across the bottom and top faces, the images `fill_halo_regions!`
# makes with the default no-flux conditions of the substep fields, so `δzTᵃᵃᶠ` vanishes on those
# faces and `ℑzTᵃᵃᶠ` returns the boundary cell there. Nothing reads past k = 1 or k = Nz + 1.
# TODO: move to Oceananigans with the block above.
const AGZB = AbstractGrid{FT, <:Any, <:Any, Bounded} where FT

@inline ℑzTᵃᵃᶠ(i, j, k, grid, f, args...) = ℑzᵃᵃᶠ(i, j, k, grid, f, args...)
@inline δzTᵃᵃᶠ(i, j, k, grid, f, args...) = δzᵃᵃᶠ(i, j, k, grid, f, args...)

@inline ℑzTᵃᵃᶠ(i, j, k, grid::AGZB{FT}, f, args...) where FT =
    FT(0.5) * (f(i, j, ifelse(k == 1, k, k - 1), grid, args...) + f(i, j, ifelse(k == grid.Nz + 1, k - 1, k), grid, args...))
@inline ℑzTᵃᵃᶠ(i, j, k, grid::AGZB{FT}, c::AbstractArray) where FT =
    @inbounds FT(0.5) * (c[i, j, ifelse(k == 1, k, k - 1)] + c[i, j, ifelse(k == grid.Nz + 1, k - 1, k)])

@inline δzTᵃᵃᶠ(i, j, k, grid::AGZB, f, args...) =
    f(i, j, ifelse(k == grid.Nz + 1, k - 1, k), grid, args...) - f(i, j, ifelse(k == 1, k, k - 1), grid, args...)
@inline δzTᵃᵃᶠ(i, j, k, grid::AGZB, c::AbstractArray) =
    @inbounds c[i, j, ifelse(k == grid.Nz + 1, k - 1, k)] - c[i, j, ifelse(k == 1, k, k - 1)]

@inline ∂zTᶜᶜᶠ(i, j, k, grid, f, args...) = δzTᵃᵃᶠ(i, j, k, grid, f, args...) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)

#####
##### Section 2 — Constructor
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct an `AcousticSubstepper` with auxiliary BCs for perturbations and transport velocities.
Bounded normal faces default to `nothing`; the loop explicitly zeros lateral momentum perturbations.
Prescribed flow stays in the stage-entry state, with prognostic BCs reapplied after stage recovery.
Inheriting momentum BCs would impose full-state targets on perturbations (issue \\#716) and velocities.
The `prognostic_momentum` kwarg is retained for backwards compatibility but no longer consulted.
"""
function AcousticSubstepper(grid, split_explicit::SplitExplicitTimeDiscretization;
                            prognostic_momentum = nothing, substep_floattype = eltype(grid),
                            cache_advecting_state = false, vertical_velocity_cache = nothing)
    Ns = split_explicit.substeps
    FT = eltype(grid)
    ω = convert(FT, split_explicit.forward_weight)

    acoustic_cfl = convert(FT, split_explicit.acoustic_cfl)
    Δx_min = convert(FT, minimum_horizontal_spacing(grid))
    thermodynamic_tendency_factor = convert(FT, split_explicit.thermodynamic_tendency_factor)
    vertical_momentum_tendency_factor = convert(FT, split_explicit.vertical_momentum_tendency_factor)
    vertical_pressure_tendency_factor = convert(FT, split_explicit.vertical_pressure_tendency_factor)
    final_stage_vertical_pressure_tendency_factor = convert(FT, split_explicit.final_stage_vertical_pressure_tendency_factor)

    # Store the minimum vertical spacing of the implicit vertical damping (`materialize_damping`).
    damping = materialize_damping(grid, split_explicit.damping)
    # Evaluate the ramp into a 1D z-face profile now, so the substep kernels never touch it.
    sponge = materialize_sponge(grid, split_explicit.sponge)
    substep_distribution = split_explicit.substep_distribution
    open_boundary_relaxation = convert(FT, split_explicit.open_boundary_relaxation)

    # `substep_floattype` (default `eltype(grid)`) is the storage type for the acoustic perturbation/predictor/
    # linearization working fields below. Pass a reduced-precision type (e.g. `BFloat16`, where the
    # grid/field types support it) to halve their HBM traffic in the bandwidth-bound substep kernels:
    # kernels read substep_floattype, promote to FT, compute in FT, store substep_floattype. The (ρw)′ solve target, tridiag scratch,
    # primary prognostics, and WENO tendencies stay FT regardless (the solver recurrence and WENO
    # degrade in low precision).

    # Linearization basic state — θᴸ and Cᴸ derived from live model fields once per stage.
    linearization_potential_temperature = CenterField(grid, substep_floattype)
    linearization_pressure_coefficient = CenterField(grid, substep_floattype)
    fixed_composition_sensitivity = CenterField(grid, substep_floattype)
    transport_density_tendency = CenterField(grid)

    # Written by the kernel that starts a stage and read until the stage ends, so that the sensitivities
    # of the pressure to the moisture are evaluated once per stage (see Section 3b). They hold sums of
    # the model's own tendencies and densities, so they stay FT like those.
    scaled_thermodynamic_tendency = CenterField(grid)
    stage_end_moisture_content = CenterField(grid)

    density_perturbation = CenterField(grid, substep_floattype)
    density_potential_temperature_perturbation = CenterField(grid, substep_floattype)

    momentum_perturbation = (u = XFaceField(grid, substep_floattype),
                             v = YFaceField(grid, substep_floattype),
                             w = ZFaceField(grid)) # (ρw)′ stays FT — it is the tridiag solve target

    density_predictor = CenterField(grid, substep_floattype)
    density_potential_temperature_predictor = CenterField(grid, substep_floattype)
    previous_density_potential_temperature_perturbation = CenterField(grid, substep_floattype)

    # Substep-averaged velocities for scalar transport.
    time_averaged_w, time_averaged_vertical_velocity_cache = AtmosphereModels.field_with_copy(ZFaceField(grid))
    isnothing(time_averaged_vertical_velocity_cache) && (time_averaged_vertical_velocity_cache = ZFaceField(grid))
    time_averaged_velocities = (u = XFaceField(grid),
                                v = YFaceField(grid),
                                w = time_averaged_w)

    slow_vertical_momentum_tendency = ZFaceField(grid)

    # Factored once per stage; the substeps solve by substitution. The column solvers are sized by the
    # region they solve on, so one is built per region.
    tier_a_layout = AtmosphereModels.tier_a_field_layout()
    vertical_solver = AtmosphereModels.with_gpu_field_layout(tier_a_layout; compressed = false) do
        construct_regionally(acoustic_vertical_solver, grid)
    end

    cache_advecting_state && isnothing(vertical_velocity_cache) && (vertical_velocity_cache = ZFaceField(grid))
    density_cache = cache_advecting_state ? AtmosphereModels.shareable_field(CenterField(grid)) : nothing
    # The coefficients of the model's implicit solver (`implicit_diffusion_solver`), in a factorized solver of its own
    implicit_advection_solver = if cache_advecting_state
        AtmosphereModels.with_gpu_field_layout(tier_a_layout; compressed = false) do
            construct_regionally(factorized_implicit_solver, grid)
        end
    else
        nothing
    end
    seam_face_velocities = seam_face_velocity_storage(grid)
    graph_cache = acoustic_graph_cache(grid)

    return AcousticSubstepper(Ns, acoustic_cfl, Δx_min, ω, thermodynamic_tendency_factor,
                              vertical_momentum_tendency_factor,
                              vertical_pressure_tendency_factor,
                              final_stage_vertical_pressure_tendency_factor,
                              damping, substep_distribution,
                              sponge, open_boundary_relaxation,
                              linearization_potential_temperature,
                              linearization_pressure_coefficient,
                              fixed_composition_sensitivity,
                              transport_density_tendency,
                              scaled_thermodynamic_tendency,
                              stage_end_moisture_content,
                              density_perturbation,
                              density_potential_temperature_perturbation,
                              momentum_perturbation,
                              density_predictor,
                              density_potential_temperature_predictor,
                              previous_density_potential_temperature_perturbation,
                              time_averaged_velocities,
                              slow_vertical_momentum_tendency,
                              vertical_solver,
                              vertical_velocity_cache,
                              density_cache,
                              time_averaged_vertical_velocity_cache,
                              implicit_advection_solver,
                              seam_face_velocities,
                              graph_cache)
end

const CAPTURE_ACOUSTIC_SUBSTEPS = Ref(false)

capture_acoustic_substeps() = CAPTURE_ACOUSTIC_SUBSTEPS[]
capture_acoustic_substeps!(enabled::Bool) = (CAPTURE_ACOUSTIC_SUBSTEPS[] = enabled)

function parse_capture_env(value, name = "BREEZE_CAPTURE_ACOUSTIC_SUBSTEPS")
    normalized = lowercase(strip(value))
    normalized in ("true", "1", "yes") && return true
    normalized in ("false", "0", "no", "") && return false
    throw(ArgumentError("Invalid $name value $(repr(value)); expected true/false, 1/0, or yes/no"))
end

acoustic_graph_cache(grid) = capture_acoustic_substeps() && supports_graphs(architecture(grid)) ? GraphCache() : nothing
acoustic_graph_cache(::MultiRegionGrids) = nothing
acoustic_graph_cache(::MutableGridOfSomeKind) = nothing

# One layer of faces per panel edge, where the halo fill of the time-averaged velocities is replaced
seam_face_velocity_storage(grid) = nothing
seam_face_velocity_storage(grid::YinYangGridOfSomeKind) = (u = Field{Nothing, Center, Center}(grid),
                                                           v = Field{Center, Nothing, Center}(grid))

# The factorized tridiagonal Schur solver for (ρw)′ on `grid` (a single region).
acoustic_vertical_solver(grid) =
    BatchedTridiagonalSolver(grid;
                             lower_diagonal = AcousticTridiagLower(),
                             diagonal       = AcousticTridiagDiagonal(),
                             upper_diagonal = AcousticTridiagUpper(),
                             tridiagonal_direction = ZDirection(),
                             factorized = true)

#####
##### Section 3 — Stage-entry linearization
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the background quantities used by the substepper as the first
linearization point of an outer step. Subsequent RK stages call
[`prepare_acoustic_cache!`](@ref), which refreshes the same cached
quantities to the stage-entry state.

After this call:
  - `linearization_potential_temperature` = θᴸ = ρθᴸ/ρᴸ derived from `model.dynamics.dry_density` + ρθ
  - `linearization_pressure_coefficient`  = Cᴸ, the slope ∂p/∂(ρθ) of the equation of state at that
                                            state (see `refresh_linearization_basic_state!`)
"""
function freeze_linearization_state!(substepper::AcousticSubstepper, model)
    refresh_linearization_basic_state!(substepper, model)
    seed_time_averaged_velocities!(substepper, model)
    return nothing
end

# Stage 1 has no prior acoustic loop to average over, so the time-averaged transport velocity is
# seeded with the outer-step-start velocities. Also called by `maybe_prepare_first_time_step!`
# before the first tendency computation, so the first stage splits a physical velocity, not zeros.
function seed_time_averaged_velocities!(substepper::AcousticSubstepper, model)
    velocities = outer_step_start_transport_velocities(model)

    # Full parent arrays, halos included. The three staggered components have different array
    # sizes, so each is copied over its own bounds. `map` unrolls over the components, of different
    # types, where a `for` loop would dispatch on each at run time. Each shares memory with its own copy
    # only (`field_with_copy`), so this copies the elements in any case.
    map(values(substepper.time_averaged_velocities), values(velocities)) do average, velocity
        @apply_regionally copyto!(parent(average), active_data(parent(velocity)))
    end

    return nothing
end

outer_step_start_transport_velocities(model) = model.velocities

# Refresh the cached linearization quantities (θᴸ, Cᴸ) from the live model state. Called at
# outer-step start by `freeze_linearization_state!` and at a stage by `prepare_acoustic_cache!`,
# unless the launch that initializes the perturbations refreshes them (`linearize` in
# `initialize_stage_perturbations!`). The base-state fields ρᴸ, ρθᴸ, pᴸ are `model.dynamics.dry_density`,
# the formulation's ρθ field, and `model.dynamics.pressure` — read directly by the substep kernels.
#
# The loop's pressure perturbation is p′ = Cᴸ (ρθ)′, so Cᴸ is the slope ∂p/∂(ρθ), at fixed dry
# density and composition, of the equation of state p = ρ Rᵐ T that the core closes with
# `compressible_density_state`. The kernel differentiates the selected temperature inversion, so
# stopped and non-iterated solves use the slope of the temperature they return. Where the
# microphysics adjusts the partition of the moisture to saturation, the pressure the core
# re-diagnoses is that of the adjusted partition, and Cᴸ is its slope along the loop's own flux
# (`adjusted_partition_response`, Section 3b). Derivation, closed forms and the limits of this
# linearization: docs/src/compressible_dynamics.md.
# TODO: carry ∂p/∂ρᵈ = Cᴸ θ Hᶜ / (cᵖᵐ T − Hᶜ), which the loop omits in cloud, as a ρ′ term of p′
# (cached per stage next to Cᴸ, differentiated through the selected inversion). It enters the
# horizontal pressure gradient and the vertical Schur complement next to Cᴸ θᴸ.
# The pressure gradient and gravity on ρᵈu carry qᵈ = ρᵈ / ρ (`dynamics_mass_fraction*`), so the
# acoustic inertia is ρ and the loop's sound speed is (qᵈ Cᴸ θ)^½ = (γᵉ Rᵐ T)^½.
function refresh_linearization_basic_state!(substepper::AcousticSubstepper, model)
    @apply_regionally launch_linearization_basic_state!(substepper, model)
    fill_linearization_halos!(substepper)
    return nothing
end

# One tuple fill: fields that share a location and halo-filling kernels fill in one launch per side.
fill_linearization_halos!(substepper) =
    fill_halo_regions!((substepper.linearization_potential_temperature,
                        substepper.linearization_pressure_coefficient,
                        substepper.fixed_composition_sensitivity))

function launch_linearization_basic_state!(substepper, model)
    grid = model.grid
    arch = architecture(grid)

    launch!(arch, grid, :xyz, _compute_linearization_basic_state!,
            grid, linearization_coefficients(substepper), moisture_content_state(substepper, model))

    # The horizontal pressure-gradient force in `_explicit_horizontal_step!`
    # uses ∂x(pᴸ) directly. With `ExnerReferenceState` the reference depends
    # only on z so ∂x pᵣ ≡ 0, and ∂x(pᴸ − pᵣ) = ∂x pᴸ; with no reference
    # state pᵣ = 0. In both cases no separate `pressure_perturbation` field
    # is needed for the horizontal direction. Vertical reference subtraction
    # for the slow tendency is handled by `assemble_slow_vertical_momentum_tendency!`.

    return nothing
end

# In condensate-free cells (L = 0), the already-diagnosed `model.temperature` is the exact root
# for every temperature solver, with sensitivity `θ ∂T/∂θ = T / (1 - κ)`. Cloudy, zero-θ, or
# traced cells fall through to `temperature_and_sensitivity`.
@inline function linearization_temperature_and_sensitivity(𝒰, constants, T)
    return temperature_and_sensitivity(𝒰, constants)
end

@inline function linearization_temperature_and_sensitivity(𝒰::LiquidIceDensityState, constants, T)
    q = 𝒰.moisture_mass_fractions
    dry = (q.liquid == 0) & (q.ice == 0) & (𝒰.potential_temperature > 0) & (T > 0)
    if dry isa Bool && dry
        κ = exner_exponent(𝒰.exner_exponent, q, constants)
        γ = 1 / (1 - κ)
        return T, γ * T
    end
    return temperature_and_sensitivity(𝒰, constants)
end

# θᴸ and Cᴸ = ρ Rᵐ (θ ∂T/∂θ) / (ρᵈ θ) per cell, from the same moisture and state the core closes
# the thermodynamics with (`_compute_temperature_and_pressure!`). In saturated cells of a scheme
# that adjusts the partition of its moisture, Cᴸ is the slope of the adjusted pressure along the
# loop's flux instead. The divisors are zero only before `set!`; there they are replaced by one,
# and θ = 0 has zero sensitivity.
@accuracy approximate @kernel function _compute_linearization_basic_state!(grid, coefficients, state)
    i, j, k = @index(Global, NTuple)
    linearize_basic_state!(i, j, k, grid, coefficients, state)
end

linearization_coefficients(substepper) =
    (substepper.linearization_potential_temperature, substepper.linearization_pressure_coefficient)

# Without coefficients, they are up to date.
@inline linearize_basic_state!(i, j, k, grid, ::Nothing, state) = nothing

@inline function linearize_basic_state!(i, j, k, grid, (θᴸ, Cᴸ)::Tuple, state)
    (; formulation, dynamics, microphysics, microphysical_fields, constants, Λᴴ) = state
    @inbounds begin
        ρᵈ  = state.ρᵈ[i, j, k]
        ρ   = state.ρ[i, j, k]
        T₀  = state.temperature[i, j, k]
        qᵛᵉ = state.qᵛᵉ[i, j, k]
    end

    q  = grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)
    𝒰  = compressible_density_state(i, j, k, formulation, dynamics, ρ̂ᵈ, ρ, q)
    θ  = 𝒰.potential_temperature
    θ̂  = ifelse(θ == 0, one(θ), θ)
    T, θ∂T∂θ = linearization_temperature_and_sensitivity(𝒰, constants, T₀)
    C  = pressure_slope(𝒰, θ∂T∂θ, ρ̂ᵈ, ρ, θ̂, constants)
    λᴴ = fixed_composition_sensitivity(formulation, 𝒰, T, constants)

    # Where the scheme adjusts the partition of its moisture and the cell holds cloud, the
    # pressure of the adjusted partition: its slope ζ C at fixed densities, and E more in the
    # dry density than Λᴴ, both along the loop's flux (Section 3b). Elsewhere ζ = 1 and E = 0.
    equilibrium = saturation_adjusted_equilibrium(microphysics)
    σ, E = adjusted_partition_response(equilibrium, formulation, i, j, k, grid, 𝒰, T, ρᵈ, qᵛᵉ,
                                       microphysics, microphysical_fields, constants)
    store_linearization!(i, j, k, θᴸ, Cᴸ, Λᴴ, θ, C, λᴴ, σ, E)
    return nothing
end

@inline pressure_slope(𝒰, θ∂T∂θ, ρ̂ᵈ, ρ, θ̂, constants) =
    ρ * mixture_gas_constant(𝒰.moisture_mass_fractions, constants) * θ∂T∂θ / (ρ̂ᵈ * θ̂)

@inline function store_linearization!(i, j, k, θᴸ, Cᴸ, Λᴴ, θ, C, λᴴ, σ, E)
    ζ = 1 / (1 + C * σ)
    θ⁺ = θ + λᴴ
    θ̂⁺ = ifelse(θ⁺ == 0, one(θ⁺), θ⁺)

    @inbounds begin
        # The loop's flux of its pressure carries θᴸ + Λᴴ per unit of its own mass flux (Section 3b).
        θᴸ[i, j, k] = θ⁺
        Λᴴ[i, j, k] = λᴴ
        Cᴸ[i, j, k] = ζ * C * (1 + E / θ̂⁺)
    end
    return nothing
end

# The diagnosis between two stages solves for the temperature of each cell, from the state that the next stage linearizes about. With these fields
# it stores the linearization as well, and the stage doesn't solve again. Not for a scheme that adjusts the partition of its moisture, nor for one
# that hasn't said that a stage finds the moisture fractions that the diagnosis had (`keeps_diagnosed_moisture_fractions`): `nothing`.
# The bits stay only if both kernels compute alike: with `BREEZE_FASTMATH=true`, which lets only the diagnosis take fast math, they change.
# It runs only if `F234` is listed in the environment variable `AEOLUS_INFRA_ENABLE` and the diagnosis solves once (F233), and `HOLD_OFF_F234=1` turns it
# off again. (Until it has been timed, the value below holds it off as well)
const DIAGNOSIS_LINEARIZES = Ref(false)
function linearization_for_diagnosis(substepper, model)
    known = DIAGNOSIS_LINEARIZES[] && switched_on("F234") && !held_off("F234") && solves_temperature_once() && model.formulation isa LiquidIcePotentialTemperatureFormulation &&
            isnothing(saturation_adjusted_equilibrium(model.microphysics)) && keeps_diagnosed_moisture_fractions(model.microphysics)
    known || return nothing
    return (; θᴸ = substepper.linearization_potential_temperature, Cᴸ = substepper.linearization_pressure_coefficient,
              Λᴴ = substepper.fixed_composition_sensitivity, ρᵈ = model.dynamics.dry_density)
end

@inline function AtmosphereModels.linearize_diagnosed_state!(linearization::NamedTuple, i, j, k, grid, formulation, 𝒰::LiquidIceDensityState,
                                                             θ∂T∂θ, ρ, constants)
    (; θᴸ, Cᴸ, Λᴴ) = linearization
    ρᵈ = @inbounds linearization.ρᵈ[i, j, k]
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)
    q  = 𝒰.moisture_mass_fractions
    θ  = 𝒰.potential_temperature
    θ̂  = ifelse(θ == 0, one(θ), θ)
    T  = temperature(𝒰, constants)
    # (without condensate the closed form is exact, as in `linearization_temperature_and_sensitivity`)
    γ  = 1 / (1 - exner_exponent(𝒰.exner_exponent, q, constants))
    dry = (q.liquid == 0) & (q.ice == 0) & (θ > 0) & (T > 0)
    C  = pressure_slope(𝒰, ifelse(dry, γ * T, θ∂T∂θ), ρ̂ᵈ, ρ, θ̂, constants)
    λᴴ = fixed_composition_sensitivity(formulation, 𝒰, T, constants)
    store_linearization!(i, j, k, θᴸ, Cᴸ, Λᴴ, θ, C, λᴴ, zero(T), zero(T))
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Stage-start cache preparation. Refreshes the cached linearization
quantities (θᴸ, Cᴸ) to the **stage-entry state** ``Uᴸ_\\mathrm{stage}``
(per [Skamarock & Klemp 2008](@cite SkamarockKlemp2008) above eq. 16),
recomputing them from the live `model.dynamics.*`. The rewind-perturbation
initialization (`initialize_stage_perturbations!`) handles
the stage start state by setting ``(ρ)′_\\mathrm{init} = U⁰ − Uᴸ_\\mathrm{stage}`` (zero for stage 1),
where ``U⁰`` is the state the stage starts from (``Uⁿ`` under Wicker–Skamarock RK3).
"""
prepare_acoustic_cache!(substepper::AcousticSubstepper, model) =
    refresh_linearization_basic_state!(substepper, model)

#####
##### Section 3b — The moisture's part of the pressure the loop integrates
#####
##### The equation of state p = (ρᵈ Rᵈ + ρᵛ Rᵛ) T, linearized at the stage-entry state in every
##### prognostic density, is
#####
#####   p′ = Cᴸ ϖ ,    ϖ = (ρθ)′ + W ,    W = − Σₐ Λₐ (ρqₐ)′ + Λᵈ ρᵈ′ ,    Λᵈ = Λᴴ + Σₐ Λₐ rₐ ,
#####
##### with Λₐ the thermodynamic density that a unit of the moisture density ρqₐ holds at fixed
##### pressure, rₐ = ρqₐ / ρᵈ, and Λᴴ = θ Hᶜ / (cᵖᵐ T − Hᶜ) the dependence on the dry density at
##### fixed composition (the sensitivities and the idea of integrating the pressure are those of
##### NumericalEarth/Breeze.jl#1253). The loop integrates ϖ in the field that holds (ρθ)′:
#####
#####   - The loop moves no water. With the moisture moving with the air, the dilution Σₐ Λₐ rₐ of
#####     Λᵈ cancels the compression of the moisture, so the loop's own mass flux changes the
#####     pressure through θᴸ and Λᴴ only: the flux of ϖ carries θᴸ + Λᴴ, which is what
#####     `linearization_potential_temperature` holds. No loop kernel changes.
#####   - The slow path of the moisture enters as one forcing, added to the thermodynamic
#####     tendency: Gᵂ = − Σₐ Λₐ Gˢρqₐ + (Σₐ Λₐ rₐ) Gᵗρᵈ + Λᴴ Gˢρᵈ. The dilution is paired with
#####     Gᵗρᵈ, the dry air's share of the divergence of the mass flux the moisture tendencies
#####     were built with (`compute_transport_density_tendency!`): the two cancel only if they
#####     are built from one flux, and the moisture is advected with the transport velocity, the
#####     average over the preceding loop, not with the stage-entry momentum. A time stepper
#####     that builds the moisture tendencies after the loop gives the loop those of the stage
#####     before, with the divergence of their mass flux (`moisture_forcing`).
#####   - The stage starts from ϖ = (ρθ)′ + W⁰, W⁰ the content of the start state relative to
#####     the stage-entry state, and ends by taking the content off: W⁰, the ramp of Gᵂ, and
#####     − ∇·(Λᴴ M), the content the loop's flux M built. The thermodynamic density is left
#####     with its own tendency and the flux divergence − ∇·(θᴸ M).
#####
##### The Λₐ are evaluated once per stage, at the stage-entry state, by the kernel that adds the
##### content (`_initialize_stage_perturbations!`). The forcing interval the stage ends at is known
##### then, so that kernel also stores the part of the content the end of the stage takes off that
##### does not depend on the loop (`stage_end_moisture_content`), and the forcing it gives the loop
##### in a field of its own (`scaled_thermodynamic_tendency`), which leaves the thermodynamic
##### tendency as it was. The end of the stage then only adds the divergence of Λᴴ M, for which
##### Λᴴ, which the loop's flux needs at neighbors too, is stored. Without moisture every term is
##### exactly zero.
#####
##### Where the microphysics adjusts the partition of its moisture density to saturation
##### (`saturation_adjusted_equilibrium`) and the cell holds cloud, the pressure the core
##### re-diagnoses is that of the adjusted partition, in which warming evaporates condensate
##### (`adjusted_partition_response`). Its slope in ρθ at fixed densities is ζ ≈ 0.4 of the slope
##### C̄ at the held partition, the moisture density keeps the cloud condensate's sensitivity, and
##### the dry density holds E more than Λᴴ: what the vapor it carries along is worth as
##### condensate, and the rest of the dry air's partial pressure, (1 − ζ) Rᵈ T / (ζ C̄), which is
##### about as large as θ. Carried in the flux like Λᴴ, E would jump by that much across a cloud
##### edge, and the flux of the loop's pressure with it. It is folded into the coefficient
##### instead: the loop's own flux compresses the air at fixed θ and mixing ratios, where the
##### adjusted pressure changes by ζ C̄ (θᴸ + Λᴴ + E) ρᵈ′, so
#####
#####   Cᴸ = ζ C̄ (1 + E / (θᴸ + Λᴴ))
#####
##### is its slope along the loop's flux, that of the moist adiabat: 10 to 15% below C̄, the
##### mismatch of NumericalEarth/Breeze.jl#1086. The slow path, which is not a compression at
##### fixed θ, enters in the units of that slope: the start state's perturbation of ρθ plus its
##### content, and the thermodynamic tendency plus Gᵂ, both with E added to Λᴴ in their dry
##### density terms, are scaled by ς = ζ C̄ / Cᴸ = (θᴸ + Λᴴ) / (θᴸ + Λᴴ + E). The end of the stage
##### takes off what that scaling added along with the content.
#####

# Λᴴ = θ Hᶜ / (cᵖᵐ T − Hᶜ): ∂p/∂ρᵈ = Cᴸ Λᴴ at fixed composition and thermodynamic density.
@inline function fixed_composition_sensitivity(::LiquidIcePotentialTemperatureFormulation, 𝒰, T, constants)
    q = 𝒰.moisture_mass_fractions
    Hᶜ = condensate_latent_energy(q, constants)
    H = mixture_heat_capacity(q, constants) * T - Hᶜ
    return 𝒰.potential_temperature * Hᶜ / ifelse(H == 0, one(H), H)
end

@inline fixed_composition_sensitivity(formulation, 𝒰, T, constants) = zero(T)

# The response (σ, E) of the pressure that the core re-diagnoses where the scheme adjusts the
# partition of its moisture density to the phase `equilibrium`: in a cell that holds cloud, the
# vapor density is the saturation one, ρᵛ⁺(T), and the cloud condensate takes up the rest of the
# moisture density, a fraction λ(T) of it as liquid. Elsewhere, and for a scheme that adjusts no
# partition (`equilibrium = nothing`), both are zero.
#
# Derivation, with C̄ and Λᴴ the slopes at the held partition. A change at the held temperature
# puts the moisture into the cloud condensate, so the pressure changes by
# dp₀ = C̄ [d(ρθ) − Λᶜ d(ρqᵉ) + …], Λᶜ = λ Λˡ + (1 − λ) Λⁱ. The temperature then moves by dT, and
# with it the partition: the vapor density by sᵛ dT, sᵛ = dρᵛ⁺/dT, at the cost of the condensate,
# and the liquid by ρᶜ (dλ/dT) dT at the cost of the ice, with ρᶜ the cloud condensate density.
# Hence dp = dp₀ − C̄ S dT with S = (Λᵛ − Λᶜ) sᵛ + (Λˡ − Λⁱ) ρᶜ dλ/dT. The equation of state
# p = (ρᵈ Rᵈ + ρᵛ Rᵛ) T closes it, N dT = dp − Rᵈ T dρᵈ with N = ρ Rᵐ + Rᵛ T sᵛ, so that
#
#   dp = ζ dp₀ + (1 − ζ) Rᵈ T dρᵈ ,        ζ = 1 / (1 + C̄ σ) ,        σ = S / N .
#
# Warming evaporates condensate, which takes up most of the heat: ζ is about 0.4 at 290 K, and a
# unit of dry air adds the rest of its partial pressure. At fixed mixing ratios the dry air also
# carries the vapor along, which the held-temperature change counts as condensate. In units of
# the adjusted slope ζ C̄, the dry density therefore holds, beyond Λᴴ,
#
#   E = (Λᵛ − Λᶜ) ρᵛ / ρᵈ + Rᵈ T σ ,
#
# and the moisture density keeps the sensitivity Λᶜ that `prognostic_moisture_phase_fractions`
# gives it. sᵛ and dλ/dT are centered differences over ± 1/8 K of the saturation vapor density
# and liquid fraction the adjustment itself uses, so they follow the selected saturation vapor
# pressure and phase equilibrium; the truncation is 10⁻⁵ of sᵛ.
@inline adjusted_partition_response(::Nothing, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, constants) = zero(T), zero(T)

@inline function adjusted_partition_response(equilibrium, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, constants)
    q = 𝒰.moisture_mass_fractions
    ρ = 𝒰.density
    T̂ = ifelse(T == 0, one(T), T)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    Rᵐ = mixture_gas_constant(q, constants)

    # The cloud condensate takes the moisture's changes where the vapor takes none, and is the
    # moisture the vapor leaves.
    adjusted = fᵛ == 0
    ρᶜ = ρ * max(0, qᵛᵉ - q.vapor)
    λᶜ = fˡ * λˡ + fⁱ * λⁱ

    δ = convert(typeof(T̂), 1//8)
    ρᵛ₊, λ₊ = equilibrium_partition(T̂ + δ, equilibrium, constants)
    ρᵛ₋, λ₋ = equilibrium_partition(T̂ - δ, equilibrium, constants)
    sᵛ = (ρᵛ₊ - ρᵛ₋) / 2δ
    ∂λ∂T = (λ₊ - λ₋) / 2δ

    S = (λᵛ - λᶜ) * sᵛ + (λˡ - λⁱ) * ρᶜ * ∂λ∂T
    N = ρ * Rᵐ + Rᵛ * T̂ * sᵛ
    σ = S / ifelse(N == 0, one(N), N)
    E = (λᵛ - λᶜ) * ρ * q.vapor / ρ̂ᵈ + Rᵈ * T̂ * σ

    return ifelse(adjusted, σ, zero(σ)), ifelse(adjusted, E, zero(E))
end

# The same, from the cell: the sensitivities and the phases of the moisture are evaluated only
# for a scheme that adjusts a partition.
@inline adjusted_partition_response(::Nothing, formulation, i, j, k, grid, 𝒰, T, ρᵈ, qᵛᵉ,
                                    microphysics, microphysical_fields, constants) = zero(T), zero(T)

@inline function adjusted_partition_response(equilibrium, formulation, i, j, k, grid, 𝒰, T, ρᵈ, qᵛᵉ,
                                             microphysics, microphysical_fields, constants)
    q = 𝒰.moisture_mass_fractions
    fᵛ, fˡ, fⁱ = prognostic_moisture_phase_fractions(i, j, k, grid, microphysics, microphysical_fields, q)
    λᵛ, λˡ, λⁱ = moisture_pressure_sensitivities(formulation, 𝒰, T, ρᵈ, constants)
    return adjusted_partition_response(equilibrium, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, constants)
end

# The saturation vapor density and the liquid fraction of the cloud condensate that the phase
# equilibrium adjusts to at temperature T.
@inline function equilibrium_partition(T, equilibrium, constants)
    surface = equilibrated_surface(equilibrium, T)
    ρᵛ⁺ = saturation_vapor_pressure(T, constants, surface) / (vapor_gas_constant(constants) * T)
    return ρᵛ⁺, surface_liquid_fraction(surface)
end

@inline surface_liquid_fraction(::PlanarLiquidSurface) = true
@inline surface_liquid_fraction(::PlanarIceSurface) = false
@inline surface_liquid_fraction(surface::PlanarMixedPhaseSurface) = surface.liquid_fraction

# The sensitivities (Λᵛ, Λˡ, Λⁱ) of the pressure to the partial densities of vapor, liquid and
# ice at fixed dry and thermodynamic densities, dp = Cᴸ [d(ρθ) − Σₓ Λˣ dρˣ] (from #1253):
# Λˣ = (ρᵈ / ρ) [χˣ − δˣᵛ θ (cᵖᵐ T / H) Rᵛ / Rᵐ], with χˣ the derivative of θˡⁱ at fixed T and p
# along the change of the mass fractions when a unit of phase x is added to a unit of mass.
@inline function moisture_pressure_sensitivities(::LiquidIcePotentialTemperatureFormulation, 𝒰, T, ρᵈ, constants)
    q = 𝒰.moisture_mass_fractions
    θ = 𝒰.potential_temperature
    ρ = 𝒰.density
    κ̂ = 𝒰.exner_exponent

    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    cᵖᵐ = mixture_heat_capacity(q, constants)
    Rᵐ = mixture_gas_constant(q, constants)
    H = cᵖᵐ * T - condensate_latent_energy(q, constants)
    Ĥ = ifelse(H == 0, one(H), H)
    θ̂ = ifelse(θ == 0, one(θ), θ)
    ρ̂ = ifelse(ρ == 0, one(ρ), ρ)
    Π = Ĥ / (ĉᵖ * θ̂)
    lnΠ = PotentialTemperatureFormulations.log_exner(κ̂, Π)

    χᵛ = phase_potential_temperature_content(MoistureMassFractions(1 - q.vapor, - q.liquid, - q.ice), κ̂, q, constants, T, θ, ĉᵖ, Π, lnΠ)
    χˡ = phase_potential_temperature_content(MoistureMassFractions(- q.vapor, 1 - q.liquid, - q.ice), κ̂, q, constants, T, θ, ĉᵖ, Π, lnΠ)
    χⁱ = phase_potential_temperature_content(MoistureMassFractions(- q.vapor, - q.liquid, 1 - q.ice), κ̂, q, constants, T, θ, ĉᵖ, Π, lnΠ)

    density_ratio = ρᵈ / ρ̂
    gas_pressure_content = θ * (cᵖᵐ * T / Ĥ) * vapor_gas_constant(constants) / Rᵐ

    return density_ratio * (χᵛ - gas_pressure_content), density_ratio * χˡ, density_ratio * χⁱ
end

@inline function phase_potential_temperature_content(Δq, κ̂, q, constants, T, θ, ĉᵖ, Π, lnΠ)
    return PotentialTemperatureFormulations.potential_temperature_content(Δq, κ̂, q, constants, T, θ, ĉᵖ, Π, lnΠ)
end

# The liquid fraction of each condensate mass the scheme carries: the phase its sensitivity is
# that of. A scheme declares it per mass with `condensate_liquid_fraction`. The names are passed as
# `Val`s, so that each fraction is known at compile time.
condensate_liquid_fractions(microphysics, names) =
    map(name -> declared_condensate_liquid_fraction(microphysics, name), names)

function declared_condensate_liquid_fraction(microphysics, name::Val)
    fraction = condensate_liquid_fraction(microphysics, name)
    isnothing(fraction) &&
        throw(ArgumentError("The condensate mass $(unval(name)) of $(nameof(typeof(microphysics))) declares no " *
                            "condensate_liquid_fraction, which the acoustic substep loop needs to " *
                            "project its tendency onto the pressure: define " *
                            "AtmosphereModels.condensate_liquid_fraction(microphysics, ::Val{:$(unval(name))})."))
    return fraction
end

# Σ over the condensate masses of their sensitivity times the value of `fields` at (i, j, k). A
# mass with liquid fraction f holds f Λˡ + (1 − f) Λⁱ.
@inline condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, liquid_fractions::Utils.KeptNumbers, fields) =
    condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, liquid_fractions[], fields)

@inline condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, ::Tuple{}, ::Tuple{}) = zero(λˡ)

@inline function condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, liquid_fractions::Tuple, fields::Tuple)
    f = first(liquid_fractions)
    c = @inbounds first(fields)[i, j, k]
    return (f * λˡ + (1 - f) * λⁱ) * c +
           condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, Base.tail(liquid_fractions), Base.tail(fields))
end

# Everything the content of a stage is evaluated from: the stage-entry state the sensitivities are
# evaluated at (`moisture_content_state`), and the start state and the slow tendencies
# (`moisture_content_densities`).
moisture_content_arguments(substepper, model, U⁰) =
    moisture_content_state(substepper, model), moisture_content_densities(substepper, model, U⁰)

# The condensate names are mapped as `Val`s below, so that the calls for each are compiled for it.
function moisture_content_state(substepper, model)
    microphysics = model.microphysics
    condensate_vals = map(Val, condensate_field_names(microphysics))
    return (; formulation = model.formulation, dynamics = model.dynamics, microphysics,
            equilibrium = saturation_adjusted_equilibrium(microphysics),
            microphysical_fields = model.microphysical_fields, constants = model.thermodynamic_constants,
            ρᵈ = model.dynamics.dry_density, ρ = model.dynamics.total_density,
            temperature = model.temperature,
            qᵛᵉ = specific_prognostic_moisture(model), Λᴴ = substepper.fixed_composition_sensitivity,
            liquid_fractions = Utils.KeptNumbers(condensate_liquid_fractions(microphysics, condensate_vals)))
end

function moisture_content_densities(substepper, model, U⁰)
    microphysics = model.microphysics
    Gⁿ = model.timestepper.Gⁿ
    moisture_name = moisture_prognostic_name(microphysics)
    condensate_names = condensate_field_names(microphysics)
    condensate_vals = map(Val, condensate_names)
    timestepper = model.timestepper
    return (; ρᵈ⁰ = U⁰.ρᵈ, Gᵗρᵈ = substepper.transport_density_tendency, Gˢρᵈ = Gⁿ.ρᵈ,
              ρqᵐ⁰ = U⁰[moisture_name], ρqᵐ = model.moisture_density,
              Gρqᵐ = moisture_forcing(timestepper, model, moisture_name),
              ρqᶜ⁰ = values(U⁰[condensate_names]),
              ρqᶜ = values(model.microphysical_fields[condensate_names]),
              Gρqᶜ = map(name -> moisture_forcing(timestepper, model, unval(name)), condensate_vals))
end

# The slow tendency of the moisture or condensate density `name` that the content ramps with over
# a stage: the stage's forcing of that density, which the tendency storage holds when the loop
# starts unless the time stepper builds the scalar tendencies after the loop, and then predicts it.
moisture_forcing(timestepper, model, name) = timestepper.Gⁿ[name]

# The sensitivities at the stage-entry state: λᵐ of the prognostic moisture density, λˡ and λⁱ of the
# condensate phases, the dilution Σₐ λₐ rₐ, what the dry density holds beyond the dilution (the
# cached Λᴴ, plus E where the scheme adjusts the partition of its moisture), and the scale ς of the
# slow path in the units of the loop's coefficient: one, except where the partition is adjusted
# (Section 3b).
@inline function stage_entry_sensitivities(i, j, k, grid, s, ρqᶜ)
    @inbounds begin
        ρᵈ = s.ρᵈ[i, j, k]
        ρ = s.ρ[i, j, k]
        T₀ = s.temperature[i, j, k]
        qᵛᵉ = s.qᵛᵉ[i, j, k]
        λᴴ = s.Λᴴ[i, j, k]
    end

    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)
    𝒰 = compressible_density_state(i, j, k, s.formulation, s.dynamics, ρ̂ᵈ, ρ, q)
    pos = T₀ > 0
    T = (pos isa Bool && pos) ? T₀ : temperature(𝒰, s.constants)
    λᵛ, λˡ, λⁱ = moisture_pressure_sensitivities(s.formulation, 𝒰, T, ρᵈ, s.constants)

    # The moisture density holds the phases a change of it takes: the vapor, unless the scheme
    # diagnoses condensate from it (`prognostic_moisture_phase_fractions`).
    fᵛ, fˡ, fⁱ = prognostic_moisture_phase_fractions(i, j, k, grid, s.microphysics, s.microphysical_fields, q)
    λᵐ = fᵛ * λᵛ + fˡ * λˡ + fⁱ * λⁱ
    Σλr = (λᵐ * ρ * qᵛᵉ + condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, ρqᶜ)) / ρ̂ᵈ

    # Where the partition is adjusted, the dry density holds E more than Λᴴ, and the slow path
    # is scaled to the loop's coefficient, the slope along its own flux.
    _, E = adjusted_partition_response(s.equilibrium, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, s.constants)
    θ⁺ = 𝒰.potential_temperature + λᴴ
    θ⁺ᴱ = θ⁺ + E
    ς = ifelse(θ⁺ᴱ == 0, one(θ⁺), θ⁺ / ifelse(θ⁺ᴱ == 0, one(θ⁺), θ⁺ᴱ))

    return λᵐ, λˡ, λⁱ, Σλr, λᴴ + E, ς
end

# The content of the state with dry density `ρᵈ⁰`, moisture density `ρqᵐ⁰` and condensate masses
# `ρqᶜ⁰` relative to the stage-entry state, at the stage-entry sensitivities: W(U⁰) − W(Yᵢ₋₁).
@inline function relative_moisture_content(i, j, k, grid, s, sensitivities, ρᵈ⁰, ρqᵐ⁰, ρqᶜ⁰, ρqᵐ, ρqᶜ)
    λᵐ, λˡ, λⁱ, Σλr, λᴴᴱ, ς = sensitivities
    @inbounds begin
        Δρᵈ = ρᵈ⁰[i, j, k] - s.ρᵈ[i, j, k]
        W⁰ = - λᵐ * (ρqᵐ⁰[i, j, k] - ρqᵐ[i, j, k]) -
               (condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, ρqᶜ⁰) -
                condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, ρqᶜ)) +
               (Σλr + λᴴᴱ) * Δρᵈ
    end
    return W⁰
end

# Moisture forcing rate Gᵂ and scaling ς when stage-start state matches stage-entry state (W⁰ = 0).
@inline function moisture_tendency_no_rewind(i, j, k, grid, s, d)
    sensitivities = stage_entry_sensitivities(i, j, k, grid, s, d.ρqᶜ)
    λᵐ, λˡ, λⁱ, Σλr, λᴴᴱ, ς = sensitivities
    @inbounds begin
        Gᵂ = - λᵐ * d.Gρqᵐ[i, j, k] - condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, d.Gρqᶜ) +
               Σλr * d.Gᵗρᵈ[i, j, k] + λᴴᴱ * d.Gˢρᵈ[i, j, k]
    end
    return Gᵂ, ς
end

function moisture_tendency_densities_no_rewind(substepper, model)
    microphysics = model.microphysics
    Gⁿ = model.timestepper.Gⁿ
    moisture_name = moisture_prognostic_name(microphysics)
    condensate_names = condensate_field_names(microphysics)
    condensate_vals = map(Val, condensate_names)
    timestepper = model.timestepper
    return (; Gᵗρᵈ = substepper.transport_density_tendency, Gˢρᵈ = Gⁿ.ρᵈ,
              Gρqᵐ = moisture_forcing(timestepper, model, moisture_name),
              ρqᶜ = values(model.microphysical_fields[condensate_names]),
              Gρqᶜ = map(name -> moisture_forcing(timestepper, model, unval(name)), condensate_vals))
end

# The content W⁰ of the start state relative to the stage-entry state, its slow rate Gᵂ, and the
# scale ς of the slow path.
@inline function moisture_content_and_tendency(i, j, k, grid, s, d)
    sensitivities = stage_entry_sensitivities(i, j, k, grid, s, d.ρqᶜ)
    λᵐ, λˡ, λⁱ, Σλr, λᴴᴱ, ς = sensitivities
    W⁰ = relative_moisture_content(i, j, k, grid, s, sensitivities, d.ρᵈ⁰, d.ρqᵐ⁰, d.ρqᶜ⁰, d.ρqᵐ, d.ρqᶜ)

    @inbounds begin
        Gᵂ = - λᵐ * d.Gρqᵐ[i, j, k] - condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, d.Gρqᶜ) +
               Σλr * d.Gᵗρᵈ[i, j, k] + λᴴᴱ * d.Gˢρᵈ[i, j, k]
    end

    return W⁰, Gᵂ, ς
end

# Take the moisture content off the loop's pressure at the end of a stage, which leaves the
# perturbation of the thermodynamic density for `_recover_full_state!`: the part the start of the
# stage evaluated (`stage_end_moisture_content`: the content of the start state and the ramp of its
# slow rate over the stage's forcing interval), and the content `− ∇·(Λᴴ M)` that the loop's own
# mass flux built, with `M` that flux integrated over the stage's substeps of size `Δτ`. `M` is the
# sum the transport velocity is averaged from, so this runs before
# `finalize_time_averaged_velocity!` normalizes it (see Section 10).
function remove_moisture_content!(substepper::AcousticSubstepper, model, U⁰, Δτ)
    grid = model.grid
    fill_integrated_momentum_halos!(substepper, model)
    @apply_regionally launch!(architecture(grid), grid, moisture_content_removal(substepper, model, U⁰, Δτ)...)
    return nothing
end

moisture_content_removal(substepper, model, U⁰, Δτ) =
    (:xyz, _remove_moisture_content!,
     substepper.density_potential_temperature_perturbation,
     substepper.stage_end_moisture_content,
     fast_content_arguments(substepper, model, U⁰)..., Δτ, 1 - substepper.forward_weight)

# `fast_content_divergence` reads the horizontal sums `M` across the east and north faces of a cell,
# and the substeps accumulate them in the interior only: on distributed grids, exchange them first.
function fill_integrated_momentum_halos!(substepper, model)
    M = substepper.time_averaged_velocities
    fill_substep_halos!((M.u, M.v), model)
    return nothing
end

# The arguments of `fast_content_divergence` after the indices, up to the substep size.
function fast_content_arguments(substepper, model, U⁰)
    M = substepper.time_averaged_velocities
    return (model.grid, substepper.fixed_composition_sensitivity, model.dynamics,
            M.u, M.v, M.w, substepper.momentum_perturbation.w, U⁰.ρu, U⁰.ρv, U⁰.ρw, model.momentum)
end

@kernel function _remove_moisture_content!(ϖ, content, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ,
                                           Δτ, ωˢ⁻)
    i, j, k = @index(Global, NTuple)
    ∇_ΛM = fast_content_divergence(i, j, k, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    @inbounds ϖ[i, j, k] -= content[i, j, k] - Δτ * ∇_ΛM
end

# The divergence of Λᴴ times the mass flux the loop has summed to `Σρu′, Σρv′, Σρw′`: less `Δτ`
# times this is the content the loop's own flux has built in its pressure variable.
@inline function fast_content_divergence(i, j, k, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    ∇ʰ_ΛM = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, Λᴴ, Σρu′) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, Λᴴ, Σρv′))
    ∂z_ΛM = ∂zᶜᶜᶜ(i, j, k, grid, fast_content_flux_z, Λᴴ, dynamics, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    return ∇ʰ_ΛM + ∂z_ΛM
end

# Λᴴ times the vertical mass flux the loop integrated: the sum of (ρw)′ over the substeps, less the
# off-centering's share of its change over the stage (Section 10). (ρw)′ is the loop's vertical
# momentum, which is the contravariant one over terrain, so the rewind it started from is the
# difference of `transport_ρw`, as in `_finalize_time_averaged_velocity!`. The top face, which
# the start of a stage does not reach, starts from zero.
@inline function fast_content_flux_z(i, j, k, grid, Λᴴ, dynamics, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    rewind = transport_ρw_rewind(i, j, k, grid, dynamics, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ.ρu, ρ𝐮ᴸ.ρv, ρ𝐮ᴸ.ρw)
    ρw′⁰ = ifelse(k > size(grid, 3), zero(rewind), rewind)
    return @inbounds ℑbzᵃᵃᶠ(i, j, k, grid, Λᴴ) * (Σρw′[i, j, k] - ωˢ⁻ * (ρw′[i, j, k] - ρw′⁰))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the dry air's share, `ρᵈ / ρ`, of the divergence of the mass flux `ρ 𝐮` that the
moisture tendencies were built with, where `velocities` are their transport velocities: the dry
density tendency that the dilution part of the moisture content ramps with (Section 3b). Call
this whenever the moisture tendencies are built, with the velocities they were built with, and
with `ρᵈ` the dry density of the state they were built from: after the acoustic loop has
recovered the stage-end continuity density, that is [`scalar_state_dry_density`](@ref).
"""
function compute_transport_density_tendency!(substepper::AcousticSubstepper, model, velocities,
                                             ρᵈ=model.dynamics.dry_density)
    grid = model.grid
    @apply_regionally launch!(architecture(grid), grid, transport_density_tendency_launch(substepper, model, velocities, ρᵈ)...)
    return nothing
end

transport_density_tendency_launch(substepper, model, velocities, ρᵈ=model.dynamics.dry_density) =
    (:xyz, _compute_transport_density_tendency!, substepper.transport_density_tendency, model.grid,
     ρᵈ, model.dynamics.total_density, velocities.u, velocities.v, velocities.w)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the dry density of the state the scalars hold, `ρ - Σρˣ`: the total density, diagnosed
at stage entry, less the water densities. Between the acoustic loop's recovery of the stage-end
continuity density and the scalars' update, this is the stage-entry dry density, which the
scalar tendencies built then pair with. The stage-end `ρᵈ` would make the dry share of their mass
flux `ρᵈ⁺ / ρᵈ⁻` times too large, so the dilution no longer cancels the compression of moisture
that moves with the air.
"""
scalar_state_dry_density(model) =
    KernelFunctionOperation{Center, Center, Center}(total_less_water_density, model.grid,
                                                    model.dynamics.total_density, model.microphysics,
                                                    model.moisture_density, model.microphysical_fields)

@inline total_less_water_density(i, j, k, grid, ρ, microphysics, moisture_density, microphysical_fields) =
    @inbounds ρ[i, j, k] - total_condensate_density(i, j, k, microphysics, moisture_density, microphysical_fields)

@kernel function _compute_transport_density_tendency!(Gᵗρᵈ, grid, ρᵈ, ρ, u, v, w)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ̂ = ifelse(ρ[i, j, k] == 0, one(eltype(ρ)), ρ[i, j, k])
        ∇_ρu = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, transport_mass_flux_x, ρ, u) +
                                        δyᵃᶜᵃ(i, j, k, grid, transport_mass_flux_y, ρ, v)) +
               ∂zᶜᶜᶜ(i, j, k, grid, transport_mass_flux_z, ρ, w)
        Gᵗρᵈ[i, j, k] = - ρᵈ[i, j, k] / ρ̂ * ∇_ρu
    end
end

@inline transport_mass_flux_x(i, j, k, grid, ρ, u) = @inbounds Axᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, ρ) * u[i, j, k]
@inline transport_mass_flux_y(i, j, k, grid, ρ, v) = @inbounds Ayᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, ρ) * v[i, j, k]
@inline transport_mass_flux_z(i, j, k, grid, ρ, w) = @inbounds ℑzᵃᵃᶠ(i, j, k, grid, ρ) * w[i, j, k]

#####
##### Section 4 — Adaptive substep computation (acoustic CFL)
#####

# Acoustic substep count from the horizontal acoustic CFL, N ≈ ⌈|Δt| cᵃᶜ / (ν Δx_min)⌉, with
# cᵃᶜ = √(γᵈ Rᵈ Tᵣ) at a nominal Tᵣ = 300 K and ν the target Courant number `acoustic_cfl`
# (0.5 is the conventional ERF/WRF target). The substepper computes Δx_min once (a GPU reduction).
function compute_acoustic_substeps(Δx_min::Number, Δt, thermodynamic_constants, acoustic_cfl)
    FT   = typeof(Δx_min)
    Rᵈ   = dry_air_gas_constant(thermodynamic_constants)
    cᵖᵈ  = thermodynamic_constants.dry_air.heat_capacity
    γᵈ   = cᵖᵈ / (cᵖᵈ - Rᵈ)
    cᵃᶜ  = sqrt(γᵈ * Rᵈ * FT(300))

    return max(1, ceil(Int, abs(Δt) * cᵃᶜ / (acoustic_cfl * Δx_min)))
end

compute_acoustic_substeps(grid, Δt, thermodynamic_constants, acoustic_cfl) =
    compute_acoustic_substeps(minimum_horizontal_spacing(grid), Δt, thermodynamic_constants, acoustic_cfl)

# A `Flat` direction has no spacing and drops out of the minimum.
function minimum_horizontal_spacing(grid)
    FT = eltype(grid)
    TX, TY, _ = topology(grid)
    Δx = TX === Flat ? typemax(FT) : minimum_xspacing(grid)
    Δy = TY === Flat ? typemax(FT) : minimum_yspacing(grid)
    return min(Δx, Δy)
end

@inline acoustic_substeps(N::Int, Δx_min, Δt, constants, acoustic_cfl) = N
@inline acoustic_substeps(::Nothing, Δx_min, Δt, constants, acoustic_cfl) =
    compute_acoustic_substeps(Δx_min, Δt, constants, acoustic_cfl)

#####
##### Section 5 — Stage substep distribution
#####

# Substeps for a stage covering Δt_stage = β·Δt: ⌈β·N⌉ for a fixed full-step count N,
# or the acoustic-CFL count for the stage interval when adaptive (substeps = nothing).
#
# When adaptive, a stage covering more than half of Δt takes at least two substeps. A single
# acoustic substep over most of the outer step is unstable even below the acoustic CFL target:
# SSPMIS43 (first stage 0.56 Δt) on a 5 km tropical-cyclone grid grew a near-surface mode and
# failed for every Δt between 11 and 12.5 s, where its first stage got one substep of 6.2–7 s,
# while Δt ≥ 13 s, with two substeps, ran 6 h. Short stages keep the CFL count.
@inline minimum_stage_substeps(β) = ifelse(β > 1//2, 2, 1)

@inline _stage_substeps(N::Integer, β, Δt_stage, Δx_min, constants, acoustic_cfl) = max(1, ceil(Int, β * N))
@inline _stage_substeps(::Nothing, β, Δt_stage, Δx_min, constants, acoustic_cfl) =
    max(minimum_stage_substeps(β), compute_acoustic_substeps(Δx_min, Δt_stage, constants, acoustic_cfl))

# Uniform full-step count N rounded up to a multiple of 6 so β·N is integral (ConstantSubstepSize,
# MonolithicFirstStage stages 2–3).
@inline function _uniform_substep_count(Δt, Δx_min, constants, acoustic_cfl, substeps)
    N_raw = acoustic_substeps(substeps, Δx_min, Δt, constants, acoustic_cfl)
    return max(6, 6 * cld(N_raw, 6))
end

# ProportionalSubsteps: each stage covers its own interval β·Δt with ⌈β·N⌉ substeps sized to tile
# it exactly (Δτ = β·Δt/Nτ). Exact coverage at the minimum count; Δτ may differ slightly by stage.
@inline function stage_substep_count_and_size(::ProportionalSubsteps, β_stage, Δt, Δx_min, constants, acoustic_cfl, substeps)
    Δt_stage = β_stage * Δt
    Nτ = _stage_substeps(substeps, β_stage, Δt_stage, Δx_min, constants, acoustic_cfl)
    return Nτ, Δt_stage / Nτ
end

# ConstantSubstepSize: about one substep size Δt/N for all stages. N is a multiple of 6, so the WS-RK3
# stages (β = 1/3, 1/2, 1) take exactly β·N substeps of Δt/N. A stage whose β·N is not an integer (the
# MIS tableaux) takes round(β·N) substeps sized to cover its interval β·Δt exactly.
@inline function stage_substep_count_and_size(::ConstantSubstepSize, β_stage, Δt, Δx_min, constants, acoustic_cfl, substeps)
    N = _uniform_substep_count(Δt, Δx_min, constants, acoustic_cfl, substeps)
    return uniform_stage_substeps(β_stage, Δt, N)
end

# MonolithicFirstStage: a stage shorter than 5/12 of the step (the first WS-RK3 stage, β = 1/3) takes a
# single substep over its interval β·Δt; longer stages are the same as ConstantSubstepSize.
@inline function stage_substep_count_and_size(::MonolithicFirstStage, β_stage, Δt, Δx_min, constants, acoustic_cfl, substeps)
    β_stage < (1//3 + 1//2) / 2 && return 1, β_stage * Δt
    N = _uniform_substep_count(Δt, Δx_min, constants, acoustic_cfl, substeps)
    return uniform_stage_substeps(β_stage, Δt, N)
end

@inline function uniform_stage_substeps(β_stage, Δt, N)
    Nτ = max(1, round(Int, β_stage * N))
    Δτ = Nτ == β_stage * N ? Δt / N : β_stage * Δt / Nτ
    return Nτ, Δτ
end

#####
##### Section 6 — Tridiagonal solver coefficient tag types
#####
##### These are stateless tags. The BatchedTridiagonalSolver dispatches on
##### them via `get_coefficient(...)` and computes the entry on the fly.
#####
##### Solver row index k_s aligns with face index k:
#####  - row 1     = bottom-boundary face (b = 1, c = 0, RHS = 0 → (ρw)′[1] = 0)
#####  - rows 2..Nz = interior faces; tridiagonal couples neighbours
#####  - top face (Nz+1) lives outside the solver and is held at 0
#####

struct AcousticTridiagLower    end
struct AcousticTridiagDiagonal end
struct AcousticTridiagUpper    end

import Oceananigans.Solvers: get_coefficient

# At face k, the implicit centered-CN system for `(ρw)′` couples to
# `(ρθ)′` at centers k and k-1 (above and below the face) and to `ρ′`
# at the same centers. Inline coefficient functions:

# Boundary-aware center-to-face z interpolation. At an interior face
# (both adjacent centers are active) this is the standard 2-point average.
# At a boundary face (one of the two adjacent centers is peripheral) the
# peripheral neighbor is replaced by the interior one before averaging,
# giving a one-sided interpolation that returns the interior cell value.
# Mirrors the `ℑbzᵃᵃᶜ` pattern used in Oceananigans CATKE
# (`TKEBasedVerticalDiffusivities.jl`).
@inline function ℑbzᵃᵃᶠ(i, j, k, grid, ψ)
    @inbounds f⁺ = ψ[i, j, k]      # cell ABOVE face k (cell index k)
    @inbounds f⁻ = ψ[i, j, k - 1]  # cell BELOW face k (cell index k-1)

    p⁺ = peripheral_node(i, j, k,     grid, Center(), Center(), Center())
    p⁻ = peripheral_node(i, j, k - 1, grid, Center(), Center(), Center())

    f⁺ = ifelse(p⁺, f⁻, f⁺)
    f⁻ = ifelse(p⁻, f⁺, f⁻)

    return (f⁺ + f⁻) / 2
end

#####
##### Off-centered CN tridiag derivation
#####

# At face k the (ρw)′ CN update is
#
#   (ρw)′ₙ(k) = (ρw)′ₒ(k) + Δτ Gˢρw(k) − Δτ(ωˢ⁻ ∂z p′ₒ + ωᵐ⁺ ∂z p′ₙ) − Δτ g(ωˢ⁻ ρ′_faceₒ + ωᵐ⁺ ρ′_faceₙ),
#
# with ωᵐ⁺=(1+ε)/2, ωˢ⁻=(1−ε)/2 (ε=0 centered). p′ = Cᴸ(ρθ)′ with the cell-centered Cᴸ, so the
# discrete PGF is the gradient of the product Cᴸ·(ρθ)′ (not Cᴸ_face·∂z(ρθ)′). Post-solve
# substitution (δτᵐ⁺=ωᵐ⁺Δτ):
#
#   ρ′ₙ(k)    = ρ′★(k)  − δτᵐ⁺((ρw)′ₙ(k+1) − (ρw)′ₙ(k))/Δz_c(k)
#   (ρθ)′ₙ(k) = ρθ′★(k) − δτᵐ⁺(θᴸ_face(k+1)(ρw)′ₙ(k+1) − θᴸ_face(k)(ρw)′ₙ(k))/Δz_c(k)
#
# yields the tridiag coefficients (ω≡ωᵐ⁺). Every PGF and buoyancy entry carries the face dry-mass
# fraction qᵈ(k) (`dynamics_mass_fractionᶜᶜᶠ`), matching the explicit halves in
# `_solve_vertical_momentum!`. Damping and sponge act on (ρw)′ itself and take no factor:
#
#   A[k,k+1] = qᵈ(k)[−(ωΔτ)² Cᴸ(k)  θᴸ_face(k+1) rdz_c(k)   /Δzᶠ(k) − (ωΔτ)² g rdz_c(k)/2]
#   A[k,k]   = 1 + qᵈ(k)[(ωΔτ)² θᴸ_face(k)(Cᴸ(k)rdz_c(k)+Cᴸ(k−1)rdz_c(k−1))/Δzᶠ(k) + (ωΔτ)² g(rdz_c(k)−rdz_c(k−1))/2]
#   A[k,k−1] = qᵈ(k)[−(ωΔτ)² Cᴸ(k−1)θᴸ_face(k−1)rdz_c(k−1)/Δzᶠ(k) + (ωΔτ)² g rdz_c(k−1)/2]
#
# Implicit vertical damping: for `ThermalDivergenceDamping(damp_vertical=true)`, the vertical divergence
# damping folds into the same tridiag via a discrete vertical Laplacian on (ρw)′:
#
#   (ρw)′ₙ − ωαΔz² ∂z²(ρw)′ₙ = (ρw)′ₒ + (1−ω)αΔz² ∂z²(ρw)′ₒ.
#
# With dᵐ⁺≡ωαΔz², the −∂z² stencil adds  A[k,k±1] += −dᵐ⁺ rdz_c(k or k−1)/Δzᶠ(k),  A[k,k] += +dᵐ⁺(rdz_c(k)
# + rdz_c(k−1))/Δzᶠ(k); the matching (1−ω) term goes on the predictor RHS in `_solve_vertical_momentum!`.
# Constant-Courant scaling γ_z=αΔz²/Δτ makes dᵐ⁺ Δτ-independent. `damp_vertical=false`/`NoDivergenceDamping` ⇒ 0.

# Implicit upper Rayleigh sponge (Klemp, Dudhia & Hassiotis 2008): a layer of thickness `depth`
# below the lid damps the **total** vertical momentum at peak `damping_rate` (1/s) × ramp shape,
# using the reference face coordinate `rnode` (terrain-following grids get a horizontally uniform
# sponge in r). Outside the layer the ramp vanishes and nothing is touched.
#
# Within a substep the total splits as ρw = ρwᴸ + (ρw)′, so the damping −γ(ρwᴸ + (ρw)′) splits too:
#
#   * the stage-entry part −γ ρwᴸ is a *known* constant over the substep loop, so it rides along in
#     the slow tendency Gˢρw (`sponge_slow_tendency`, assembled once per stage);
#   * the acoustic part −γ (ρw)′ is CN-weighted into the column tridiag: `|δτᵐ⁺|·γ` on the LHS
#     diagonal (`sponge_term_diag`), matched by `|δτˢ⁻|·γ·ρw_old` on the RHS in
#     `_solve_vertical_momentum!` (`sponge_rhs`). Local in z, so no off-diagonal coupling.
#
# Damping only the perturbation would leave an established (quasi-steady) gravity wave untouched —
# (ρw)′ measures the *change* over a stage, not the wave itself — and the absorbing layer would be a
# no-op at the very moment it is needed. `|δτ|` (not δτ) makes the acoustic half a one-sided
# dissipative regularizer for either integration direction (forward through a sponge is
# intentionally not exactly invertible).
#
# γ = rate × ramp(z) is a function of the reference face coordinate alone, so it is precomputed
# once per z-face by `materialize_sponge` and read here with a single load. It is read twice per
# face per acoustic substep: from the tridiag diagonal, inside the serial-in-k Thomas sweep, and
# on its explicit RHS in `_solve_vertical_momentum!`.
@inline sponge_damping(i, j, k, grid, ::Nothing) = zero(grid)
@inline sponge_damping(i, j, k, grid, sponge::UpperSponge) = @inbounds sponge.damping_profile[i, j, k]

materialize_sponge(grid, ::Nothing) = nothing

# Materialize the grid-free `UpperSponge` skeleton: evaluate its ramp once per z-face into the
# 1D damping-rate profile γ(z) = rate × ramp(z).
function materialize_sponge(grid, sponge::UpperSponge)
    isnothing(sponge.mask) || return materialize_masked_sponge(grid, sponge)

    # Converting to the *grid* float type is what keeps γ out of the tridiag's promotion path: a
    # Float64 γ on a Float32 grid would widen the whole Thomas recurrence, per column per substep.
    FT = eltype(grid)
    damping_rate = convert(FT, sponge.damping_rate)
    depth = convert(FT, sponge.depth)

    # Faces 1:Nz+1 are the whole read range (the tridiag covers 1:Nz and top face Nz+1 is impenetrable),
    # so the halo values are left at the field's initial zero.
    damping_profile = Field{Nothing, Nothing, Face}(grid)

    @apply_regionally launch_sponge_damping_profile!(damping_profile, grid, damping_rate, depth, sponge.ramp)

    return UpperSponge(damping_rate, depth, sponge.ramp, nothing, damping_profile)
end

# With a `mask` the damping rate varies horizontally, so it is evaluated into a full z-face field:
# γ = rate × max(ramp(r), mask(x, y, z)), read at the same (i, j, k) as the 1D profile.
function materialize_masked_sponge(grid, sponge::UpperSponge)
    FT = eltype(grid)
    damping_rate = convert(FT, sponge.damping_rate)
    depth = convert(FT, sponge.depth)
    damping_profile = ZFaceField(grid)

    @apply_regionally launch_masked_sponge_damping!(damping_profile, grid, damping_rate, depth, sponge.ramp, sponge.mask)

    return UpperSponge(damping_rate, depth, sponge.ramp, nothing, damping_profile)
end

# Per-region launchers: the kernel extents come from the regional grid.
launch_sponge_damping_profile!(γ, grid, damping_rate, depth, ramp) =
    launch!(architecture(grid), grid, tuple(size(grid, 3) + 1), _compute_sponge_damping_profile!,
            γ, grid, damping_rate, depth, ramp)

function launch_masked_sponge_damping!(γ, grid, damping_rate, depth, ramp, mask)
    Nx, Ny, Nz = size(grid)
    launch!(architecture(grid), grid, (Nx, Ny, Nz + 1), _compute_masked_sponge_damping!,
            γ, grid, damping_rate, depth, ramp, mask)
    return nothing
end

@kernel function _compute_masked_sponge_damping!(γ, grid, damping_rate, depth, ramp, mask)
    i, j, k = @index(Global, NTuple)
    r = rnode(i, j, k, grid, Center(), Center(), Face())
    # `node` gives the coordinates `set!` passes to functions: (λ, φ, z) on a LatitudeLongitudeGrid
    # (`xnode`/`ynode` would give distances in metres there), (x, y, z) on a RectilinearGrid.
    m = mask(node(i, j, k, grid, Center(), Center(), Face())...)
    @inbounds γ[i, j, k] = damping_rate * max(ramp(r, grid.Lz, depth), m)
end

# `ramp` is an arbitrary user-supplied callable, so this is the only place it is evaluated,
# once per face at construction rather than per substep.
@kernel function _compute_sponge_damping_profile!(γ, grid, damping_rate, depth, ramp)
    k = @index(Global)
    z = rnode(1, 1, k, grid, Center(), Center(), Face())
    @inbounds γ[1, 1, k] = damping_rate * ramp(z, grid.Lz, depth)
end

@inline sponge_term_diag(i, j, k, grid, sponge, δτᵐ⁺) =
    abs(δτᵐ⁺) * sponge_damping(i, j, k, grid, sponge)

# `_solve_vertical_momentum!` loads ρw′ at this face anyway, so there is nothing for a `::Nothing`
# specialization to save here (unlike `sponge_slow_tendency` below).
@inline sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw_old) =
    @inbounds abs(δτˢ⁻) * sponge_damping(i, j, k, grid, sponge) * ρw_old[i, j, k]

@inline sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw⁰::Number) = abs(δτˢ⁻) * sponge_damping(i, j, k, grid, sponge) * ρw⁰

# Rayleigh damping of the stage-entry vertical momentum, folded into the slow tendency Gˢρw. `ρwᴸ`
# is the **Cartesian** ρw on both height-coordinate and terrain-following grids (see the terrain
# assembly for why targeting ρw̃ would force the mean flow). `direction = sign(Δτ)` keeps the term
# dissipative when integrating backwards, since `_solve_vertical_momentum!` scales Gˢρw by the *signed*
# Δτ (the acoustic half gets the same treatment through its `abs(δτ)` weights). Riding in Gˢρw also
# means this half is scaled by `vertical_momentum_tendency_factor` along with the rest of the slow
# tendency — irrelevant at its default of 1, but worth knowing if that knob is ever turned down.
# The `::Nothing` method is what keeps ρwᴸ out of the sponge-free assembly kernels entirely.
@inline sponge_slow_tendency(i, j, k, grid, ::Nothing, ρwᴸ, direction) = zero(grid)

@inline sponge_slow_tendency(i, j, k, grid, sponge::UpperSponge, ρwᴸ, direction) =
    @inbounds -direction * sponge_damping(i, j, k, grid, sponge) * ρwᴸ[i, j, k]

@inline function get_coefficient(i, j, k, grid, ::AcousticTridiagLower, p, ::ZDirection,
                                 θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics)
    kᶠ     = k + 1
    Δz⁻¹ᶠ  = Δz⁻¹ᶜᶜᶠ(i, j, kᶠ, grid)
    Δz⁻¹ᵏ⁻ = Δz⁻¹ᶜᶜᶜ(i, j, kᶠ - 1, grid)

    @inbounds Cᵏ⁻ = Cᴸ[i, j, kᶠ - 1]
    θᵏ⁻ = ℑbzᵃᵃᶠ(i, j, kᶠ - 1, grid, θᴸ)

    # Solver index k is the lower-diagonal entry of row (face) kᶠ = k + 1.
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, kᶠ, grid, dynamics)

    pgf_term  = - δτᵐ⁺^2 * Cᵏ⁻ * θᵏ⁻ * Δz⁻¹ᵏ⁻ * Δz⁻¹ᶠ
    buoy_term = + δτᵐ⁺^2 * g * Δz⁻¹ᵏ⁻ / 2
    damp_term = - dᵐ⁺ * Δz⁻¹ᵏ⁻ * Δz⁻¹ᶠ

    # Upper sponge is local in z (Rayleigh-type), so no off-diagonal coupling.
    return qᵈ * (pgf_term + buoy_term) + damp_term
end

@inline function get_coefficient(i, j, k, grid, ::AcousticTridiagDiagonal, p, ::ZDirection,
                                 θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics)

    Δz⁻¹ᶠ  = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    Δz⁻¹ᵏ⁺ = Δz⁻¹ᶜᶜᶜ(i, j, k,     grid)
    Δz⁻¹ᵏ⁻ = Δz⁻¹ᶜᶜᶜ(i, j, k - 1, grid)

    @inbounds begin
        Cᵏ⁺ = Cᴸ[i, j, k]
        Cᵏ⁻ = Cᴸ[i, j, k - 1]
    end

    θᶜᶜᶠ = ℑbzᵃᵃᶠ(i, j, k, grid, θᴸ)
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    pgf_diag   = δτᵐ⁺^2 * θᶜᶜᶠ * (Cᵏ⁺ * Δz⁻¹ᵏ⁺ + Cᵏ⁻ * Δz⁻¹ᵏ⁻) * Δz⁻¹ᶠ
    buoy_diag  = δτᵐ⁺^2 * g * (Δz⁻¹ᵏ⁺ - Δz⁻¹ᵏ⁻) / 2
    damp_diag  = dᵐ⁺ * (Δz⁻¹ᵏ⁺ + Δz⁻¹ᵏ⁻) * Δz⁻¹ᶠ
    spnge_diag = sponge_term_diag(i, j, k, grid, sponge, δτᵐ⁺)

    return 1 + (qᵈ * (pgf_diag + buoy_diag) + damp_diag + spnge_diag) * (k > 1)
end

@inline function get_coefficient(i, j, k, grid, ::AcousticTridiagUpper, p, ::ZDirection,
                                 θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics)

    Δz⁻¹ᶠ  = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    Δz⁻¹ᵏ⁺ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)

    @inbounds Cᵏ⁺ = Cᴸ[i, j, k]
    θᵏ⁺ = ℑbzᵃᵃᶠ(i, j, k + 1, grid, θᴸ)
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    pgf_term  = - δτᵐ⁺^2 * Cᵏ⁺ * θᵏ⁺ * Δz⁻¹ᵏ⁺ * Δz⁻¹ᶠ
    buoy_term = - δτᵐ⁺^2 * g * Δz⁻¹ᵏ⁺ / 2
    damp_term = - dᵐ⁺ * Δz⁻¹ᵏ⁺ * Δz⁻¹ᶠ

    # Upper sponge is local in z (Rayleigh-type), so no off-diagonal coupling.
    return (qᵈ * (pgf_term + buoy_term) + damp_term) * (k > 1)
end

#####
##### Section 7 — Slow vertical-momentum tendency assembly
#####

# The full vertical-momentum equation is
#
# ∂t (ρw) + ∇·(ρw u) + ∂z p + g ρ = 0
#
# The dynamics kernel runs with `SlowDynamics` for SplitExplicit,
# which zeroes the PGF and buoyancy in `Gⁿρw`. We reinstate the
# **Uᴸ-state** PGF and buoyancy here so the slow ρw tendency has the
# form
#
#   Gˢρw = -∇·(ρw u)  -  ∂z(pᴸ - pᵣ)  -  g · (ρᴸ - ρᵣ)   (with reference)
#   Gˢρw = -∇·(ρw u)  -  ∂z pᴸ        -  g · ρᴸ           (no reference)
#
# and the per-substep linearized forces operate on the perturbations:
#
#   ∂t (ρw)′ = Gˢρw - ∂z(Cᴸ · (ρθ)′)  -  g · ρ′
#
# Total force = Gˢρw + perturbation force = full ∂t(ρw) at the
# linearization-consistent level. With a hydrostatic-balanced reference
# state, the reference subtraction makes Gˢρw vanish identically on a
# resting atmosphere (no FP-rounding noise).

# Height-coordinate (non-terrain) slow vertical-momentum tendency. The terrain method is dispatched
# separately (`::TerrainCompressibleModel`), so here the single `reference_state`, when present, is
# a 1D-column `ExnerReferenceState`; `nothing` selects the full-pressure fallback.
function assemble_slow_vertical_momentum_tendency!(substepper::AcousticSubstepper, model,
                                                  β_stage = nothing, Δτ = one(eltype(model.grid)))
    launch!(architecture(model.grid), model.grid, slow_vertical_momentum_tendency_launch(substepper, model, Δτ)...)
    return nothing
end

function slow_vertical_momentum_tendency_launch(substepper, model, Δτ)
    grid = model.grid
    arch = architecture(grid)
    FT   = eltype(grid)
    g    = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    Gⁿρw = model.timestepper.Gⁿ.ρw
    direction = sign(kernel_time_step(arch, grid, Δτ))

    ref = model.dynamics.reference_state

    if ref isa Nothing
        return (:xyz, _assemble_slow_vertical_momentum_tendency_no_ref!,
                substepper.slow_vertical_momentum_tendency,
                Gⁿρw,
                model.dynamics.pressure,
                model.dynamics.total_density,
                model.momentum.ρw,
                grid, model.dynamics, g, substepper.sponge, direction)
    else
        return (:xyz, _assemble_slow_vertical_momentum_tendency!,
                substepper.slow_vertical_momentum_tendency,
                Gⁿρw,
                model.dynamics.pressure,
                model.dynamics.total_density,
                ref.pressure, ref.density,
                model.momentum.ρw,
                grid, model.dynamics, g, substepper.sponge, direction)
    end
end

# Slow-tendency assembly with reference state. Buoyancy uses the diagnosed TOTAL density
# `ρ = ρᵈ + Σρˣ` as `ρᴸ` (no virtual-density factor): in the mixture momentum balance
# `ρ Dw/Dt = -∂z p - g ρ`, gravity acts on the total mass of all species. The prognostic mass
# variable is the dry density ρᵈ (its continuity has no sedimentation source); total ρ is
# reconstructed each update. Across the acoustic substeps the water densities are frozen, so the
# evolving density perturbation `ρ′ = ρᵈ′` is also the total-density perturbation, and the
# moisture loading enters exactly once — here, through the stage-entry total `ρᴸ`.
#
# `qᵈ` converts the mixture force `-∂z p - g ρ` onto the dry-air momentum ρw (see
# `dynamics_mass_fractionᶜᶜᶠ`); without a reference state its buoyancy part is exactly `-g ℑᶻ(ρᵈ)`.
@kernel function _assemble_slow_vertical_momentum_tendency!(Gˢρw, Gⁿρw, pᴸ, ρᴸ, pᵣ, ρᵣ, ρwᴸ,
                                                            grid, dynamics, g, sponge, direction)
    i, j, k = @index(Global, NTuple)

    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    @inbounds begin
        # Reference-subtracted PGF and buoyancy: at Uᴸ = reference state
        # both terms are exactly zero by construction of the reference.
        ∂z_p′ = ∂zᶜᶜᶠ(i, j, k, grid, δϕ, pᴸ, pᵣ)
        ρ′ᶜᶜᶠ = ℑzᵃᵃᶠ(i, j, k, grid, δϕ, ρᴸ, ρᵣ)
        Gˢρwˢᵖ = sponge_slow_tendency(i, j, k, grid, sponge, ρwᴸ, direction)

        Gˢρw[i, j, k] = (Gⁿρw[i, j, k] - qᵈ * (∂z_p′ + g * ρ′ᶜᶜᶠ) + Gˢρwˢᵖ) * (k > 1)
    end
end

# Field perturbation about a reference (used for both pressure and density).
@inline δϕ(i, j, k, grid, ϕᴸ, ϕᵣ) = @inbounds ϕᴸ[i, j, k] - ϕᵣ[i, j, k]

@kernel function _assemble_slow_vertical_momentum_tendency_no_ref!(Gˢρw, Gⁿρw, pᴸ, ρᴸ, ρwᴸ,
                                                                   grid, dynamics, g, sponge, direction)
    i, j, k = @index(Global, NTuple)

    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    @inbounds begin
        ∂z_pᴸ  = ∂zᶜᶜᶠ(i, j, k, grid, pᴸ)
        ρᴸᶜᶜᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρᴸ)
        Gˢρwˢᵖ = sponge_slow_tendency(i, j, k, grid, sponge, ρwᴸ, direction)
        Gˢρw[i, j, k] = (Gⁿρw[i, j, k] - qᵈ * (∂z_pᴸ + g * ρᴸᶜᶜᶠ) + Gˢρwˢᵖ) * (k > 1)
    end
end

#####
##### Section 8 — Substep kernels
#####

# Initialize perturbation prognostics at each outer stage start (Skamarock
# & Klemp 2008, above eq. 16): substep variables are deviations from the
# linearization base Uᴸ, the state at the entry of the stage.
# Each stage integrates from its start state U⁰: Uⁿ under WS-RK3, whose invariant is
# ``U^{(k)} = Uⁿ + β_k Δt R(U^{(k-1)})``, and ``Uⁿ + Σⱼ αᵢⱼ (Yⱼ − Uⁿ)`` under a multirate
# infinitesimal step. The WRF/MPAS trick: init the perturbations to the rewind
# ``(U⁰ − Uᴸ)`` so the substep's starting full state ``Uᴸ + (U⁰ − Uᴸ) = U⁰``
# regardless of Uᴸ. Stage 1 rewind = 0; later stages pick up the previous-stage update. `_recover_full_state!`
# then uses per-stage Uᴸ as base, collapsing back to ``U_outer + Δevolved`` —
# preserving the invariant. Auxiliary fields (predictors, divergence/damping
# workspace) reset to zero; they carry no stage-to-stage history.
# Height-coordinate substep kernels use topology-aware horizontal operators and never read
# perturbation halos on serial CPU/GPU; terrain grids still require full halo fills.
function fill_initial_perturbation_halos!(dynamics, substepper, model)
    fill_substep_halos!((substepper.density_perturbation,
                         substepper.density_potential_temperature_perturbation,
                         substepper.previous_density_potential_temperature_perturbation), model)
    fill_substep_halos!((substepper.momentum_perturbation.u,
                         substepper.momentum_perturbation.v), model)
    return nothing
end

#####
##### What the first substep of a stage knows of the perturbations without reading them
#####
##### No substep before it has changed (ρθ)′, so the divergence damping that is fused into its horizontal step
##### subtracts exactly zero, and (ρθ)′ˢ⁻ isn't needed. In the stage that starts from Uⁿ, all perturbations are zero.
#####

struct KnownStart{all_zero} end

# `nothing` where the substeps are traced as one loop, where a kernel reads the perturbations in another way (terrain),
# and on multi-region grids. Listing `F29` in the environment variable `AEOLUS_INFRA_DISABLE` turns it off.
function known_start(model, residual, no_rewind)
    grid = model.grid
    unknown = child_architecture(grid.architecture) isa ReactantState || grid isa MultiRegionGrids ||
              model.dynamics isa TerrainCompressibleDynamics || switched_off("F29")
    return unknown ? nothing : KnownStart{no_rewind === Val(true) && isnothing(residual)}()
end

unless_known(::Nothing, field) = field
unless_known(::KnownStart, field) = nothing
unless_zero(start, field) = field
unless_zero(::KnownStart{true}, field) = nothing

@inline store!(::Nothing, i, j, k, value) = nothing
@inline store!(field, i, j, k, value) = @inbounds field[i, j, k] = value

# A field that is zero although its memory doesn't say so. What a kernel writes goes to memory, and it must not read that again.
struct ZeroUntilWritten{F}
    field :: F
end

Adapt.adapt_structure(to, a::ZeroUntilWritten) = ZeroUntilWritten(adapt(to, a.field))
@inline Base.getindex(a::ZeroUntilWritten, i, j, k) = zero(eltype(a.field))
@inline Base.setindex!(a::ZeroUntilWritten, value, i, j, k) = @inbounds a.field[i, j, k] = value

# The substepper as a kernel of the first substep sees it, where ρ′, (ρθ)′ and these components of the momentum are zero
zero_perturbations(substepper, start, components...) = substepper

function zero_perturbations(substepper, ::KnownStart{true}, components...)
    momentum = substepper.momentum_perturbation
    zero_momentum = NamedTuple{components}(map(name -> ZeroUntilWritten(momentum[name]), components))
    properties = NamedTuple{propertynames(substepper)}(ntuple(n -> getfield(substepper, n), Val(nfields(substepper))))
    return merge(properties, (density_perturbation = ZeroUntilWritten(substepper.density_perturbation),
                              density_potential_temperature_perturbation =
                                  ZeroUntilWritten(substepper.density_potential_temperature_perturbation),
                              momentum_perturbation = merge(momentum, zero_momentum)))
end

#####
##### The horizontal momentum that a stage starts from is a difference, which nobody has to store
#####
##### In a stage behind another one, (ρu)′ and (ρv)′ start as Uᴸ_outer less the state of the stage. Only the first horizontal
##### step reads them, in its own cell, and both terms stay where they are until the end of the stage.
#####

# Not where the difference gets a residual, or the start state is computed when it is read. Listing `F142` in `AEOLUS_INFRA_DISABLE` turns it off.
# Nor where the perturbations are stored in another type of number, which rounds the difference.
starts_from_difference(start, residual, U⁰, momentum_perturbation) = false

function starts_from_difference(::KnownStart{false}, ::Nothing, U⁰, momentum_perturbation)
    (; u, v) = momentum_perturbation
    return U⁰.ρu isa Field && U⁰.ρv isa Field && eltype(u) === eltype(U⁰.ρu) && eltype(v) === eltype(U⁰.ρv) && !switched_off("F142")
end

starts_from_difference(stage::NamedTuple) = get(stage, :starts_from_difference, Val(false)) === Val(true)

# The substepper for the first horizontal step of a stage
function starting_momentum(substepper, model, stage, start)
    !isnothing(start) && starts_from_difference(stage) || return substepper
    (; u, v, w) = substepper.momentum_perturbation
    U⁰, Uᴸ = stage.U⁰, model.momentum
    return with_fields(substepper; momentum_perturbation = (u = StoredBeside(DifferenceOfArrays(U⁰.ρu, Uᴸ.ρu), u),
                                                            v = StoredBeside(DifferenceOfArrays(U⁰.ρv, Uᴸ.ρv), v), w))
end

#####
##### (ρθ)′ and the value before it take turns in two memories
#####
##### The divergence damping needs (ρθ)′ from before the last substep. In place of a copy in each substep, the column
##### solve stores the new (ρθ)′ where the value before last was, and the two fields change their names.
#####

# Where the substeps are a plain loop over one region (`known_start`). Listing `F16t` in `AEOLUS_INFRA_DISABLE` turns it off.
takes_turns(start) = !isnothing(start) && !switched_off("F16t")
takes_turns(stage::NamedTuple) = get(stage, :takes_turns, Val(false)) === Val(true)

# The substepper as it is when `n` substeps have changed it
function after_substeps(n, substepper, stage)
    takes_turns(stage) && isodd(n) || return substepper
    exchanged = (density_potential_temperature_perturbation = :previous_density_potential_temperature_perturbation,
                 previous_density_potential_temperature_perturbation = :density_potential_temperature_perturbation)
    return AcousticSubstepper(map(name -> getfield(substepper, get(exchanged, name, name)), fieldnames(AcousticSubstepper))...)
end

# Where the predictors store a copy of (ρθ)′: only zeros that no memory holds yet, if the fields take turns
function stashed_perturbation(substepper, stage)
    takes_turns(stage) || return substepper.previous_density_potential_temperature_perturbation
    ρθ′ = substepper.density_potential_temperature_perturbation
    return ρθ′ isa ZeroUntilWritten ? ρθ′.field : nothing
end

# Where the column solve stores the new (ρθ)′
next_perturbation(substepper, stage) = takes_turns(stage) ? substepper.previous_density_potential_temperature_perturbation :
                                                            substepper.density_potential_temperature_perturbation

#####
##### The sums over the substeps, without a store for the first two
#####
##### The end of a stage needs (ρu)′, (ρv)′ and (ρw)′ summed over the substeps. The second substep stores its horizontal momentum
##### into the memory of the sum, beside the one of the first, so these two are the sum (`RunningSum`). The last (ρw)′ is added
##### when the end reads it. (Which memory holds what follows from the number of the substep, so only the loop can know it.)
#####

# Where the substeps are a plain loop (`known_start`), the end reads the sums in one launch, and no damping changes a momentum
# that the sum holds already. Listing `F133` in `AEOLUS_INFRA_DISABLE` turns it off.
sums_beside(start, damping, at_once) =
    at_once && !isnothing(start) && separate_divergence_damping(damping) isa NoDivergenceDamping && !switched_off("F133")
sums_beside(stage::NamedTuple) = get(stage, :sums_beside, Val(false)) === Val(true)

with_fields(substepper; changed...) =
    AcousticSubstepper(map(name -> get(changed, name, getfield(substepper, name)), fieldnames(AcousticSubstepper))...)

running_sums(substepper) = map(RunningSum, substepper.momentum_perturbation[(:u, :v)], substepper.time_averaged_velocities[(:u, :v)])

# The substepper for the horizontal step of substep `n`, which replaces (ρu)′ and (ρv)′
function before_horizontal_step(n, substepper, stage)
    sums_beside(stage) || return substepper
    (; u, v) = map(sum -> replacing(sum, n), running_sums(substepper))
    return with_fields(substepper; momentum_perturbation = (; u, v, substepper.momentum_perturbation.w))
end

# The substepper for the launches behind it: they have nothing to add to the horizontal sums, nor the last one to that of (ρw)′
function after_horizontal_step(n, substepper, stage)
    sums_beside(stage) || return substepper
    (; u, v) = map(sum -> latest(sum, n), running_sums(substepper))
    w̄ = n < stage.Nτ ? substepper.time_averaged_velocities.w : nothing
    return with_fields(substepper; momentum_perturbation = (; u, v, substepper.momentum_perturbation.w),
                                   time_averaged_velocities = (u = nothing, v = nothing, w = w̄))
end

# The substepper for the end of the stage. The neighbors of a cell read (ρu)′ and (ρv)′ as a part of the sum, so the last damping
# stores beside them: into the tendencies, which only the horizontal steps have read. (A callback that is called for the scalar
# tendencies after the loop finds the damped momentum there, as it finds the rewind of (ρw)′ in `Gⁿ.ρw`.)
function before_stage_end(substepper, stage, Gⁿ)
    sums_beside(stage) || return substepper
    sums = running_sums(substepper)
    (; u, v) = map(sum -> latest(sum, stage.Nτ), sums)
    fused_divergence_damping(substepper.damping) isa NoDivergenceDamping || ((u, v) = (StoredBeside(u, Gⁿ.ρu), StoredBeside(v, Gⁿ.ρv)))
    ρw′ = substepper.momentum_perturbation.w
    w = stage.Nτ == 1 ? ρw′ : SumOfArrays{2}(substepper.time_averaged_velocities.w, ρw′)
    return with_fields(substepper; momentum_perturbation = (; u, v, w = ρw′),
                                   time_averaged_velocities = (; map(sum -> total(sum, stage.Nτ), sums)..., w))
end

# The memory of a momentum that the damping has changed
damped(ρu′) = ρu′
damped(ρu′::StoredBeside) = ρu′.new

written_beside(ρu′) = ()
written_beside(ρu′::StoredBeside) = (ρu′.new,)

# (`linearize = Val(:diagnosed)`: the diagnosis has refreshed them, see `linearization_for_diagnosis`)
# With `linearize = Val(true)`, the same launch first refreshes θᴸ, Cᴸ and Λᴴ in each cell, from the state
# it reads for the moisture content anyway (`moisture_content_state`).
# Perturbations that the first substep knows without reading them are not stored (`known_start`).
function initialize_stage_perturbations!(substepper, model, Uᴸ_outer, forcing_interval, residual = nothing;
                                         no_rewind = Val(false), implicit_advection_base = nothing,
                                         linearize = Val(false), start = nothing, before = (), begun = Val(false))
    # From here to the end of the loop, the sums are built anew in every cell. The implicit solves still read the copy that their
    # field may share its memory with, so it takes other memory before the first substep.
    prepare_cow_write!(substepper.time_averaged_velocities.w)
    @apply_regionally launch_stage_perturbations!(substepper, model, Uᴸ_outer, forcing_interval, residual,
                                                  no_rewind, implicit_advection_base, linearize, start, before, begun)
    linearize === Val(false) || fill_linearization_halos!(substepper)      # (also if the diagnosis has filled the inside)
    fill_initial_perturbation_halos!(model.dynamics, substepper, model)
    return nothing
end

# First-order upwind flux of the stage-entry thermodynamic state carried by the implicit
# half's velocity wⁱ = (1 - s) w, density-weighted so base + perturbation sum to the full operator.
@inline function implicit_advective_base_flux(i, j, k, grid, scheme, td, W, ρθ, ρᵈ)
    wⁱ = implicit_vertical_velocityᶜᶜᶠ(i, j, k, grid, scheme, td, W)
    ρᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρᵈ)
    θ⁻ = @inbounds ρθ[i, j, k - 1] / ρᵈ[i, j, k - 1]
    θ⁺ = @inbounds ρθ[i, j, k]     / ρᵈ[i, j, k]
    return Azᶜᶜᶠ(i, j, k, grid) * ρᶠ * (max(wⁱ, 0) * θ⁻ + min(wⁱ, 0) * θ⁺)
end

@inline apply_implicit_advection_base!(i, j, k, grid, Gρᵡ, ρθ, ρᵈ, ::Nothing) = @inbounds Gρᵡ[i, j, k]

# Does the start of a stage leave out these fluxes, and the store of the tendency, where neither face has an implicit velocity? They are
# zero there, and those are nearly all cells of a storm. Listing `F203` in the environment variable `AEOLUS_INFRA_ENABLE` when Julia starts turns it on.
leaves_out_absent_base_fluxes() = false

@inline function apply_implicit_advection_base!(i, j, k, grid, Gρᵡ, ρθ, ρᵈ, base::Tuple)
    scheme, td, W = base
    if leaves_out_absent_base_fluxes() && AtmosphereModels.allow_sparse_branches(eltype(grid))
        may_be_implicit = map(|, advection_may_be_implicit(i, j, k, grid, (W,), (td,)), advection_may_be_implicit(i, j, k + 1, grid, (W,), (td,)))
        only(may_be_implicit) || return @inbounds Gρᵡ[i, j, k]
    end
    G = @inbounds Gρᵡ[i, j, k] - V⁻¹ᶜᶜᶜ(i, j, k, grid) *
        δzᵃᵃᶜ(i, j, k, grid, implicit_advective_base_flux, scheme, td, W, ρθ, ρᵈ)
    @inbounds Gρᵡ[i, j, k] = G
    return G
end

function launch_stage_perturbations!(substepper, model, Uᴸ_outer, forcing_interval, residual,
                                     no_rewind = Val(false), implicit_advection_base = nothing,
                                     linearize = Val(false), start = nothing, before = (), begun = Val(false))
    coefficients = linearize === Val(true) ? linearization_coefficients(substepper) : nothing
    if no_rewind isa Val{true} && isnothing(residual)
        state = moisture_content_state(substepper, model)
        densities = moisture_tendency_densities_no_rewind(substepper, model)
        launch_initialize_stage_perturbations_no_rewind!(substepper, model, state, densities, forcing_interval,
                                                         implicit_advection_base, coefficients, start, before)
    else
        # Prognostic perturbations: rewind init (`launch_initialize_stage_perturbations!`).
        # The loop integrates the pressure, so the thermodynamic perturbation (and the copy the divergence
        # damping differences) also gains the moisture content of the start state, and the slow forcing the
        # rate of that content (Section 3b). Both are added in the same launch as the rewind, which also
        # evaluates what the end of the stage takes off again, after the slow tendencies have ramped over
        # `forcing_interval` (`remove_moisture_content!`).
        state, densities = moisture_content_arguments(substepper, model, Uᴸ_outer)
        launch_initialize_stage_perturbations!(substepper, model, Uᴸ_outer, state, densities,
                                               forcing_interval, residual, implicit_advection_base, coefficients, start, before, begun)
    end

    return nothing
end

function launch_initialize_stage_perturbations_no_rewind!(substepper, model, state, densities,
                                                          forcing_interval, implicit_advection_base, coefficients, start, before)
    grid = model.grid
    ρᵡ = thermodynamic_density(model.formulation)
    ρᵡ_name = thermodynamic_density_name(model.formulation)
    launch_stage_start!(substepper, model, before, sum_at_lid ->
           (:xyz, _initialize_stage_perturbations_no_rewind!,
            unless_zero(start, substepper.density_perturbation),
            unless_zero(start, substepper.density_potential_temperature_perturbation),
            unless_known(start, substepper.previous_density_potential_temperature_perturbation),
            unless_zero(start, substepper.momentum_perturbation.u),
            unless_zero(start, substepper.momentum_perturbation.v),
            substepper.momentum_perturbation.w,
            sum_at_lid,
            substepper.scaled_thermodynamic_tendency,
            substepper.stage_end_moisture_content,
            model.timestepper.Gⁿ[ρᵡ_name],
            model.dynamics.dry_density, ρᵡ,
            grid, state, densities, forcing_interval, implicit_advection_base, coefficients))
    return nothing
end

# Launch what begins a stage, behind the launches `before` it. `sum_at_lid`: the sum of (ρw)′ starts from zero at the lid, which the
# substeps don't reach. If all is to be one launch, the lid gets one of its own, as no thread can be alone with a cell of another level.
function launch_stage_start!(substepper, model, before, starts...)
    grid = model.grid
    arch = architecture(grid)
    _, top = closed_sides(topology(grid, 3))
    at_once = !isempty(before)
    launches = map(start -> start(top && !at_once ? substepper.time_averaged_velocities.w : nothing), starts)
    at_once || return foreach(launch -> launch!(arch, grid, launch...), launches)

    # The loop is forced with the scaled tendency, and only this launch reads the transport density tendency
    unread = (model.timestepper.Gⁿ[thermodynamic_density_name(model.formulation)], substepper.transport_density_tendency)
    launch_together!(arch, grid, before..., launches...; unread)
    top && launch!(arch, grid, KernelParameters(1:size(grid, 1), 1:size(grid, 2), size(grid, 3)+1:size(grid, 3)+1), _set_to_zero!,
                   substepper.time_averaged_velocities.w)
    return nothing
end

lid_of(grid) = (Nx = size(grid, 1); Ny = size(grid, 2); Nz = size(grid, 3); KernelParameters(1:Nx, 1:Ny, Nz+1:Nz+1))

@kernel function _copy_cells!(to, from)
    i, j, k = @index(Global, NTuple)
    @inbounds to[i, j, k] = from[i, j, k]
end

@kernel function _set_to_zero!(field)
    i, j, k = @index(Global, NTuple)
    @inbounds field[i, j, k] = 0
end

@accuracy approximate @kernel function _initialize_stage_perturbations_no_rewind!(ρ′, ρθ′, ρθ′ˢ⁻, ρu′, ρv′, ρw′, sum_at_lid,
                                                            Gˢρᵡ, content, Gρᵡ, ρᴸ, ρθᴸ,
                                                            grid, state, densities, forcing_interval,
                                                            implicit_advection_base, coefficients)
    i, j, k = @index(Global, NTuple)
    linearize_basic_state!(i, j, k, grid, coefficients, state)
    Gᵂ, ς = moisture_tendency_no_rewind(i, j, k, grid, state, densities)
    G = apply_implicit_advection_base!(i, j, k, grid, Gρᵡ, ρθᴸ, ρᴸ, implicit_advection_base)
    @inbounds begin
        store!(ρ′, i, j, k, 0)
        store!(ρθ′, i, j, k, 0)
        store!(ρθ′ˢ⁻, i, j, k, 0)
        store!(ρu′, i, j, k, 0)
        store!(ρv′, i, j, k, 0)
        ρw′[i, j, k] = 0
        k == size(grid, 3) && store!(sum_at_lid, i, j, k + 1, 0)

        Gˢ = ς * (G + Gᵂ)
        Gˢρᵡ[i, j, k] = Gˢ

        Gᵡ = Gˢ / ς - Gᵂ
        ρᵡˢ = forcing_interval * Gᵡ
        content[i, j, k] = (ς - 1) * ρᵡˢ + ς * (forcing_interval * Gᵂ)
    end
end

# A function barrier: the slow tendencies in `densities` are of a different type at each stage of a
# multirate step (`moisture_forcing`), so their type is not known in the caller. Behind the barrier
# it is, and the launch is compiled for it rather than dispatched argument by argument.
function launch_initialize_stage_perturbations!(substepper, model, Uᴸ_outer, state, densities,
                                                forcing_interval, residual, implicit_advection_base, coefficients, start, before, begun)
    grid = model.grid
    # The per-stage Uᴸ for ρ and ρθ is held in `model.dynamics.dry_density` and the formulation's ρθ
    # field — untouched by the substep loop, so they equal the per-stage linearization base.
    # The stashed (ρθ)′ˢ⁻ starts equal to (ρθ)′: the divergence damping measures the change of
    # (ρθ)′ over a substep, and none has run. A damping applied at the start of the first
    # substep (see `fused_divergence_damping`) then adds exactly zero.
    ρᵡ = thermodynamic_density(model.formulation)
    ρᵡ_name = thermodynamic_density_name(model.formulation)
    differs = starts_from_difference(start, residual, Uᴸ_outer, substepper.momentum_perturbation)
    # ρw is dispatched: terrain models initialize the contravariant ρw̃ instead.
    vertical = begun === Val(true) ? () :
               (sum_at_lid -> vertical_momentum_perturbation_launch(substepper, model, Uᴸ_outer, residual, sum_at_lid),)
    launch_stage_start!(substepper, model, before, _ ->
           (:xyz, _initialize_stage_perturbations!,
            substepper.density_perturbation,
            substepper.density_potential_temperature_perturbation,
            unless_known(start, substepper.previous_density_potential_temperature_perturbation),
            differs ? nothing : substepper.momentum_perturbation.u,
            differs ? nothing : substepper.momentum_perturbation.v,
            substepper.scaled_thermodynamic_tendency,
            substepper.stage_end_moisture_content,
            model.timestepper.Gⁿ[ρᵡ_name],
            Uᴸ_outer.ρᵈ, Uᴸ_outer[ρᵡ_name], Uᴸ_outer.ρu, Uᴸ_outer.ρv,
            model.dynamics.dry_density, ρᵡ, model.momentum.ρu, model.momentum.ρv,
            grid, state, densities, forcing_interval, residual_fields(residual), implicit_advection_base,
            coefficients), vertical...)
    return nothing
end

# The extent of a launch that visits the interior nodes of all three face fields: along a bounded
# dimension a face field has a node on either side of the domain, N + 1 in all.
face_extent(grid) = size(grid, (Face(), Face(), Face()))

# Which of the cell centers, x, y and z faces of `grid` the node (i, j, k) of a `face_extent` launch is.
@inline function interior_nodes(i, j, k, grid)
    Nx, Ny, Nz = size(grid)
    return (i <= Nx) & (j <= Ny) & (k <= Nz), (j <= Ny) & (k <= Nz), (i <= Nx) & (k <= Nz), (i <= Nx) & (j <= Ny)
end

# Rewind-initialize the four non-vertical perturbations (ρ′, ρθ′, ρu′, ρv′) in one launch, and add the
# moisture content W⁰ of the start state to ρθ′ and its stash and its slow rate Gᵂ to the thermodynamic
# tendency (see `moisture_content_and_tendency`). ρθ′ is the rewind plus W⁰, evaluated in that order,
# and both sums are scaled by ς, which is one except where the partition of the moisture is adjusted.
# The scaled tendency `Gˢρᵡ` is what the loop is forced with; the thermodynamic tendency `Gρᵡ` is
# left as it is.
#
# The same launch evaluates `content`, what the loop's pressure variable holds beyond the
# perturbation of the thermodynamic density and the content of the loop's own mass flux once the
# slow tendencies have ramped over `forcing_interval`: the content of the start state and the ramp
# of its rate, and, where the slow path was scaled to the loop's coefficient (a scheme that adjusts
# the partition of its moisture, Section 3b), what the scaling added to the slow path ρᵡˢ of the
# thermodynamic density. The end of the stage takes it off (`_remove_moisture_content!`).
@accuracy approximate @kernel function _initialize_stage_perturbations!(ρ′, ρθ′, ρθ′ˢ⁻, ρu′, ρv′, Gˢρᵡ, content, Gρᵡ,
                                                  ρ_outer, ρθ_outer, ρu_outer, ρv_outer,
                                                  ρ_stage, ρθ_stage, ρu_stage, ρv_stage,
                                                  grid, state, densities, forcing_interval, residual,
                                                  implicit_advection_base, coefficients)
    i, j, k = @index(Global, NTuple)
    linearize_basic_state!(i, j, k, grid, coefficients, state)
    W⁰, Gᵂ, ς = moisture_content_and_tendency(i, j, k, grid, state, densities)
    G = apply_implicit_advection_base!(i, j, k, grid, Gρᵡ, ρθ_stage, ρ_stage, implicit_advection_base)
    @inbounds begin
        δρᵡ = with_residual(ρθ_outer[i, j, k] - ρθ_stage[i, j, k], residual.ρᵡ, i, j, k)
        ρ′[i, j, k]  = with_residual(ρ_outer[i, j, k] - ρ_stage[i, j, k], residual.ρ, i, j, k)
        ρθ′[i, j, k] = ς * (δρᵡ + W⁰)
        store!(ρθ′ˢ⁻, i, j, k, ς * (δρᵡ + W⁰))
        store!(ρu′, i, j, k, with_residual(ρu_outer[i, j, k] - ρu_stage[i, j, k], residual.ρu, i, j, k))
        store!(ρv′, i, j, k, with_residual(ρv_outer[i, j, k] - ρv_stage[i, j, k], residual.ρv, i, j, k))

        Gˢ = ς * (G + Gᵂ)
        Gˢρᵡ[i, j, k] = Gˢ

        # The thermodynamic tendency as the scaled sum holds it, and the slow path of the
        # thermodynamic density it ramps from the start state.
        Gᵡ = Gˢ / ς - Gᵂ
        ρᵡˢ = δρᵡ + forcing_interval * Gᵡ
        content[i, j, k] = (ς - 1) * ρᵡˢ + ς * (W⁰ + forcing_interval * Gᵂ)
    end
end

@kernel function _initialize_perturbation_with_rewind!(perturbation, sum_at_lid, rewind, Uᴸ_outer, Uᴸ_stage,
                                                     residual, Nz)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δ = Uᴸ_outer[i, j, k] - Uᴸ_stage[i, j, k]
        isnothing(rewind) || (rewind[i, j, k] = δ)
        perturbation[i, j, k] = with_residual(δ, residual, i, j, k)
        k == Nz && store!(sum_at_lid, i, j, k + 1, 0)
    end
end

vertical_momentum_perturbation_launch(substepper, model, Uᴸ_outer, residual, sum_at_lid) =
    (:xyz, _initialize_perturbation_with_rewind!,
     substepper.momentum_perturbation.w, sum_at_lid, stored_rewind(substepper, model),
     Uᴸ_outer.ρw, model.momentum.ρw, vertical_residual(residual), size(model.grid, 3))

#####
##### What the rounded state lacks of the exact one
#####
##### A multirate infinitesimal step forms states of the size of Uⁿ from small increments at the end of
##### a stage, at the start of the next and at Uⁿ⁺¹. The loop integrates perturbations, so the rounding
##### errors of the first two sums (exact in floating point, `rounding_error`) are added back to the
##### small quantity formed next from the rounded state, and only the last recovery rounds, with the
##### time stepper's round-off treatment (see the Round-off section of the documentation):
#####
#####   end of stage j:      Yⱼ = fl(Yⱼ₋₁ + U′),           residual = (Yⱼ₋₁ + U′) − Yⱼ
#####   assembly of stage i: ΔYⱼ = (Yⱼ − Uⁿ) + residual
#####   start of stage i:    U⁰ = fl(Uⁿ + Zᵢ),   U′ = (U⁰ − Yᵢ₋₁) + [(Uⁿ + Zᵢ) − U⁰]
#####
##### The residual of a stage's state is kept in a field per acoustic prognostic until the next stage is
##### assembled; that of a start state is evaluated from its two terms where the loop starts. The
##### differences in parentheses are exact (the states are within a factor of two of each other).
#####

# The residuals of the start state of the current stage of `timestepper`, a `NamedTuple` with keys
# `(ρ, ρᵡ, ρu, ρv, ρw)` of arrays, which need not be stored: the residual of a sum can be evaluated
# from its two terms where it is read. And the fields that take the residual of the state this
# stage recovers. `nothing` where no residual is carried.
start_state_residual(timestepper, model) = nothing
recovered_state_residual(timestepper) = nothing

@inline with_residual(x, ::Nothing, i, j, k) = x
@inline with_residual(x, residual, i, j, k) = @inbounds x + residual[i, j, k]

@inline store_rounding_error!(::Nothing, i, j, k, a, b, s) = nothing
@inline store_rounding_error!(residual, i, j, k, a, b, s) = @inbounds residual[i, j, k] = rounding_error(a, b, s)

const no_residual = (ρ = nothing, ρᵡ = nothing, ρu = nothing, ρv = nothing, ρw = nothing)

residual_fields(::Nothing) = no_residual
residual_fields(residual) = residual
vertical_residual(::Nothing) = nothing
vertical_residual(residual) = residual.ρw

# The assembly of a stage reads the residual of the recovered state wherever it assembles, which
# over terrain includes the halos (`stage_assembly_parameters`).
fill_residual_halos!(residual, model) = nothing

# Explicit forward step for horizontal momentum perturbations (ρu)′, (ρv)′.
# Linearized at Uᴸ, the horizontal pressure gradient splits as
#
#   ∂x p_full = ∂x pᴸ + ∂x(Cᴸ (ρθ)′)
#
# the first piece frozen at the linearization point, the second the
# perturbation force. `ExnerReferenceState` depends only on z, so ∂x pᵣ ≡ 0
# and no horizontal pressure-perturbation field is needed.
#
#   (ρu)′^{τ+Δτ} = (ρu)′^τ + Δτ (Gⁿρu − qᵈ [∂x pᴸ + ∂x(Cᴸ (ρθ)′)])
#   (ρv)′^{τ+Δτ} = (ρv)′^τ + Δτ (Gⁿρv − qᵈ [∂y pᴸ + ∂y(Cᴸ (ρθ)′)])
#
# `Gⁿρu` (SlowDynamics) carries non-pressure slow terms with PGF zeroed;
# we reinstate the frozen large-step PGF here (MPAS keeps it in `tend_u_euler`).
@kernel function _explicit_horizontal_step!(ρu′, ρv′, grid, dynamics, Δτᵐ, ρθ′, Cᴸ, Gⁿρu, Gⁿρv)
    i, j, k = @index(Global, NTuple)

    qᵈˣ = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics)
    qᵈʸ = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics)

    @inbounds begin
        ∂x_pᴸ  = AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics)
        ∂x_p′  = ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)
        ∂y_pᴸ  = AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics)
        ∂y_p′  = ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)

        ∂x_p = ∂x_pᴸ + ∂x_p′
        ∂y_p = ∂y_pᴸ + ∂y_p′

        ρu′[i, j, k] += Δτᵐ * (Gⁿρu[i, j, k] - qᵈˣ * ∂x_p)
        ρv′[i, j, k] += Δτᵐ * (Gⁿρv[i, j, k] - qᵈʸ * ∂y_p)
    end
end

# The same step preceded by the `ThermalDivergenceDamping` correction of the substep before,
#
#   (ρu)′^{τ+Δτ} = [(ρu)′^τ − γˣ ∂x D / θᴸ] + Δτ (Gⁿρu − qᵈ [∂x pᴸ + ∂x(Cᴸ (ρθ)′)]),   D = (ρθ)′ − (ρθ)′ˢ⁻,
#
# in the order the two separate kernels apply them, so the result is the same. Nothing reads
# (ρu)′, (ρv)′ between that damping and this step, and (ρθ)′, (ρθ)′ˢ⁻ and θᴸ do not change in
# between, so the damping can wait for this kernel, which already reads and writes (ρu)′, (ρv)′.
# The first substep of a stage finds D = 0 and skips the damping (`known_start`); the damping of
# the last is applied by `finish_horizontal_momentum_perturbations!`. The damping is that of a
# substep Δτ, whatever interval Δτᵐ the momentum is advanced over (`momentum_substep`).
@kernel function _damped_explicit_horizontal_step!(ρu′, ρv′, grid, dynamics, Δτ, Δτᵐ, ρθ′, Cᴸ, Gⁿρu, Gⁿρv,
                                                   ρθ′ˢ⁻, θᴸ, x_damping_scale, y_damping_scale)
    i, j, k = @index(Global, NTuple)

    qᵈˣ = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics)
    qᵈʸ = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics)

    @inbounds begin
        ∂x_pᴸ  = AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics)
        ∂x_p′  = ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)
        ∂y_pᴸ  = AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics)
        ∂y_p′  = ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)

        ∂x_p = ∂x_pᴸ + ∂x_p′
        ∂y_p = ∂y_pᴸ + ∂y_p′

        ρu′ᵈ = ρu′[i, j, k] - x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
        ρv′ᵈ = ρv′[i, j, k] - y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)

        ρu′[i, j, k] = ρu′ᵈ + Δτᵐ * (Gⁿρu[i, j, k] - qᵈˣ * ∂x_p)
        ρv′[i, j, k] = ρv′ᵈ + Δτᵐ * (Gⁿρv[i, j, k] - qᵈʸ * ∂y_p)
    end
end

# Step A of a substep, with the damping of the substep before fused in
# (`fused_divergence_damping`). The momentum is advanced over Δτᵐ, the damping is that of a substep Δτ.
function explicit_horizontal_step!(::NoDivergenceDamping, substepper, model, Δτ, Δτᵐ=Δτ)
    launch!(architecture(model.grid), model.grid, explicit_horizontal_step_launch(substepper, model, Δτᵐ)...)
    return nothing
end

explicit_horizontal_step_launch(substepper, model, Δτᵐ, Cᴸ=substepper.linearization_pressure_coefficient) =
    (:xyz, _explicit_horizontal_step!,
     substepper.momentum_perturbation.u,
     substepper.momentum_perturbation.v,
     model.grid, model.dynamics, Δτᵐ,
     substepper.density_potential_temperature_perturbation,
     Cᴸ, model.timestepper.Gⁿ.ρu, model.timestepper.Gⁿ.ρv)

# The first horizontal step of a stage whose perturbations are all zero until it writes them, as one more launch at the stage's start,
# which has loaded the pressure and made or loaded the dry mass fraction anyway. It goes in front of the last launch there, the slow
# tendency of ρw: behind the start itself, the compiler can't tell any more that every thread stores what only a register holds.
# Listing `F225` in the environment variable `AEOLUS_INFRA_ENABLE` turns it on, unless it is held off here, until it is timed and reviewed.
may_step_with_start() = false

steps_with_start(start, before) = false
steps_with_start(stage::NamedTuple) = get(stage, :steps_with_start, Val(false)) === Val(true)

function steps_with_start(::KnownStart{true}, before)
    (isempty(before) || !switched_on("F225")) && return false
    may_step_with_start() || @warn "F225 is listed and changes nothing: Breeze.CompressibleEquations.may_step_with_start() holds it off" maxlog=1
    return may_step_with_start()
end

function with_first_horizontal_step(before, substepper, model, stage, Δτᵐ)
    substepper = zero_perturbations(before_horizontal_step(1, substepper, stage), stage.start, :u, :v)
    return (Base.front(before)..., explicit_horizontal_step_launch(substepper, model, Δτᵐ, nothing), last(before))
end

function explicit_horizontal_step!(damping::ThermalDivergenceDamping, substepper, model, Δτ, Δτᵐ=Δτ)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    x_damping_scale, y_damping_scale = horizontal_damping_scales(damping, grid)
    launch!(architecture(grid), grid, :xyz, _damped_explicit_horizontal_step!,
            substepper.momentum_perturbation.u,
            substepper.momentum_perturbation.v,
            grid, model.dynamics, Δτ, Δτᵐ,
            substepper.density_potential_temperature_perturbation,
            substepper.linearization_pressure_coefficient,
            Gⁿ.ρu, Gⁿ.ρv,
            substepper.previous_density_potential_temperature_perturbation,
            substepper.linearization_potential_temperature,
            x_damping_scale, y_damping_scale)
    return nothing
end

# How the substeps of a stage order the horizontal momentum and the pressure it is coupled to.
#
# `ForwardBackwardSubsteps` advance the momentum over Δτ with the old pressure, then the pressure
# with the new momentum. `N` of them are `N` centered (leapfrog) substeps of a state whose momentum
# lags its pressure by Δτ/2, so the state a stage starts from and the one it returns are read
# half a substep askew, an error of first order in the acoustic Courant number of the substep.
# A stage that starts from Uⁿ and is used through its tendency alone (Wicker–Skamarock) tolerates it.
# A multirate infinitesimal step whose stages start from, and are forced with, combinations of
# earlier stages' increments does not: the pure acoustic mode, which the exact fast integration
# leaves neutral or damped, is amplified at almost every Courant number c Δt / Δx above 0.7 (by up
# to 1.4 per step for `:SSPMIS43`), unless the divergence damping removes it.
#
# `SymmetricSubsteps` remove the skew: the first substep of a stage advances the momentum over
# Δτ/2 and the stage ends with another Δτ/2 (`finish_horizontal_momentum_perturbations!`), so the
# stage is `N` substeps of momentum over Δτ/2, pressure over Δτ, momentum over Δτ/2. The momentum
# the pressure and the time-averaged velocities see inside the loop is the same in both forms.
struct ForwardBackwardSubsteps end
struct SymmetricSubsteps end

# The form the substeps of `timestepper`'s stages take.
horizontal_substep_form(timestepper) = ForwardBackwardSubsteps()

# The interval substep `n` of a stage advances the horizontal momentum over.
@inline momentum_substep(::ForwardBackwardSubsteps, Δτ, n) = Δτ
@inline momentum_substep(::SymmetricSubsteps, Δτ, n) = ifelse(n == 1, Δτ / 2, Δτ)

@inline δpᴸ(i, j, k, grid, ρθ′, Cᴸ) = @inbounds Cᴸ[i, j, k] * ρθ′[i, j, k]
@inline δpᴸ(i, j, k, grid, ::ZeroUntilWritten, ::Nothing) = zero(grid)      # without the coefficient, which is finite and positive

@inline ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) = δxTᶠᵃᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) = δyTᵃᶠᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline ∇ᶻp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) = ∂zᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)

# The perturbation pressure force that the (ρw)′ solve subtracts: `qᵈ ∂z p′` on the dry-air ρw.
# On terrain-following grids it acts on ρw̃ = ρw − slopeₓ·ρu − slopeᵧ·ρv, so it also subtracts the
# slope projection of the horizontal forces on ρu and ρv (zero on other grids).
@inline vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′, Cᴸ) =
    AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics) * ∇ᶻp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) -
    terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, dynamics, ρθ′, Cᴸ)

@inline terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, dynamics, ρθ′, Cᴸ) = zero(grid)


#####
##### The part of the stage-entry momentum force that the loop's linear operator does not carry
#####

# R(U) - R(Uⁿ), where R(U) = P(U) - 𝖫 U is the pressure gradient and buoyancy less the loop's linear
# operator. Differencing from the step-start state Uⁿ cancels the hydrostatic parts exactly.
struct StageEntryForceRemainder{D, S, P, R, RD, MN, Q, TC}
    direction :: D
    pressure_gradient_stencil :: S           # of the horizontal gradients; `nothing` in height coordinates
    pressure_remainder :: P                  # Cᴸ [(ρθ − ρθⁿ) − Wⁿ] − (p − pⁿ); see `compute_pressure_remainder!`
    total_density :: R                       # ρ
    dry_density :: RD                        # ρᵈ
    step_start_total_moisture_density :: MN  # (ρ - ρᵈ)ⁿ
    dry_mass_fraction :: Q                   # qᵈ = ρᵈ/ρ at the momentum faces (`dynamics.dry_mass_fraction`)
    thermodynamic_constants :: TC
end

const SEFR = StageEntryForceRemainder

Adapt.adapt_structure(to, r::SEFR) =
    StageEntryForceRemainder(r.direction, r.pressure_gradient_stencil,
                             adapt(to, r.pressure_remainder),
                             adapt(to, r.total_density), adapt(to, r.dry_density),
                             adapt(to, r.step_start_total_moisture_density),
                             adapt(to, r.dry_mass_fraction),
                             r.thermodynamic_constants)

# Fields holding the outer-step-start state that a `StageEntryForceRemainder` is measured from, and
# the pressure remainder of the current stage-entry state relative to it. The step-start
# thermodynamic and dry densities are the time stepper's own copies of the step-start state.
#
# The pressure remainder is evaluated and read while a stage is assembled, between two acoustic
# loops, so it shares the storage of `substepper`'s scaled thermodynamic tendency, which each loop
# rebuilds when it starts and nothing reads once the loop has ended.
step_start_force_state(grid, substepper) = (pressure = CenterField(grid),
                                            total_moisture_density = CenterField(grid),
                                            condensate_mass_fraction = CenterField(grid),
                                            pressure_remainder = substepper.scaled_thermodynamic_tendency)

function store_step_start_force_state!(step_start, model)
    grid = model.grid
    parent(step_start.pressure) .= parent(model.dynamics.pressure)
    parent(step_start.total_moisture_density) .= parent(model.dynamics.total_density) .- parent(model.dynamics.dry_density)
    fill!(parent(step_start.pressure_remainder), 0)
    launch!(architecture(grid), grid, :xyz, _store_condensate_mass_fraction!,
            step_start.condensate_mass_fraction, grid, model.microphysics, model.dynamics.total_density,
            specific_prognostic_moisture(model), model.microphysical_fields)
    return nothing
end

@kernel function _store_condensate_mass_fraction!(qᶜ, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)
    i, j, k = @index(Global, NTuple)
    q = @inbounds grid_moisture_fractions(i, j, k, grid, microphysics, ρ[i, j, k], qᵛᵉ[i, j, k], microphysical_fields)
    @inbounds qᶜ[i, j, k] = abs(q.liquid) + abs(q.ice)
end

# Stores the pressure remainder Cᴸ [(ρθ − ρθⁿ) − Wⁿ] − (p − pⁿ) of the stage-entry state, whose
# gradient is the pressure-gradient remainder relative to the step start. Cᴸ [(ρθ − ρθⁿ) − Wⁿ] is
# the change of the loop's own linear pressure Cᴸ ϖ, which carries the moisture content W:
# Wⁿ is (1 − ς) (ρθ − ρθⁿ) + ς W, with W = W(Uⁿ) − W(Yᵢ₋₁) the moisture content of the step-start
# state relative to the stage-entry state, and ς = 1 where microphysics does not adjust the moisture
# partition. The substepper's cached pressure coefficient must be the one frozen at the outer-step start.
function compute_pressure_remainder!(step_start, substepper, model, Uⁿ)
    grid = model.grid
    state = moisture_content_state(substepper, model)
    moisture_name = moisture_prognostic_name(model.microphysics)
    condensate_names = condensate_field_names(model.microphysics)
    ρᵡ_name = thermodynamic_density_name(model.formulation)
    launch!(architecture(grid), grid, :xyz, _compute_pressure_remainder!,
            step_start.pressure_remainder, grid, state, substepper.linearization_pressure_coefficient,
            model.dynamics.pressure, step_start.pressure, step_start.condensate_mass_fraction,
            Uⁿ[ρᵡ_name], thermodynamic_density(model.formulation),
            Uⁿ.ρᵈ, Uⁿ[moisture_name], values(Uⁿ[condensate_names]),
            model.moisture_density, values(model.microphysical_fields[condensate_names]))
    fill_halo_regions!(step_start.pressure_remainder)
    return nothing
end

compute_pressure_remainder!(::Nothing, substepper, model, Uⁿ) = nothing

@kernel function _compute_pressure_remainder!(R, grid, state, Cᴸ, p, pⁿ, qᶜⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᶜⁿ, ρqᵐ, ρqᶜ)
    i, j, k = @index(Global, NTuple)
    sensitivities = stage_entry_sensitivities(i, j, k, grid, state, ρqᶜ)
    ς = last(sensitivities)
    W = relative_moisture_content(i, j, k, grid, state, sensitivities, ρᵈⁿ, ρqᵐⁿ, ρqᶜⁿ, ρqᵐ, ρqᶜ)
    δp = pressure_change(i, j, k, grid, state, p, pⁿ, qᶜⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)
    @inbounds begin
        δρᵡ = ρᵡ[i, j, k] - ρᵡⁿ[i, j, k]
        Wⁿ = (1 - ς) * δρᵡ + ς * W
        R[i, j, k] = Cᴸ[i, j, k] * (δρᵡ - Wⁿ) - δp
    end
end

# p(Yᵢ₋₁) − p(Uⁿ), the change of the diagnosed pressure since the step start.
#
# The remainder is what is left of this change after the loop's linear pressure is taken off: a
# term of second order in the change of the state, below 10⁻² Pa in most cells. Each diagnosed
# pressure is rounded to its own unit in the last place, 0.008 Pa near 10⁵ Pa in `Float32`, so the
# difference of two of them is mostly that rounding, which a stage then applies with the weight
# βᵢⱼ / dᵢ of its tableau (up to 3.3 for `:SSPMIS43`): the largest source of round-off noise in the
# momentum of a multirate infinitesimal step. Where the equation of state has a closed form, the
# change is evaluated from the changes of the densities instead, in a form that is small when they
# are and loses nothing to the size of the pressure (`clear_air_pressure_change`). Elsewhere it is
# the difference of the diagnosed pressures.
@inline function pressure_change(i, j, k, grid, s, p, pⁿ, qᶜⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        qᵛᵉ = s.qᵛᵉ[i, j, k]
        δp = p[i, j, k] - pⁿ[i, j, k]
        clearⁿ = qᶜⁿ[i, j, k] == 0
    end

    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    clear = clearⁿ & (q.liquid == 0) & (q.ice == 0)
    δpᶜ = clear_air_pressure_change(i, j, k, grid, s.formulation, s, pⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)

    return ifelse(clear, δpᶜ, δp)
end

# Without a closed form, the difference of the diagnosed pressures is used everywhere.
@inline clear_air_pressure_change(i, j, k, grid, formulation, s, pⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ) =
    @inbounds s.dynamics.pressure[i, j, k] - pⁿ[i, j, k]

# In air without condensate the temperature inversion of `LiquidIceDensityState` is its closed form
# for every solver, and the pressure is
#
#   p = pˢᵗ (ρθ m / pˢᵗ)^γ ,    m = Rᵈ + r Rᵛ ,    γ = 1 / (1 − κ) ,
#
# with r = ρᵛ / ρᵈ the mixing ratio and κ the Exner exponent, a function of r. Between the step-start
# state (subscript ₀) and the stage-entry state, therefore,
#
#   δ ln p = γ [ln(1 + δρθ / ρθ₀) + ln(1 + Rᵛ δr / m₀)] + (γ − γ₀) ln(p₀ / pˢᵗ) / γ₀ ,
#
# and δp = p₀ (exp(δ ln p) − 1). δρθ, δρᵛ and δρᵈ are exact differences of the prognostic densities,
# δr and γ − γ₀ are formed from them without cancellation, and the logarithm and exponential are
# `log1p` and `expm1`, so δp has the relative accuracy of the
# arithmetic rather than that of p. It equals the difference of the diagnosed pressures up to the
# rounding of those.
@inline function clear_air_pressure_change(i, j, k, grid, formulation::LiquidIcePotentialTemperatureFormulation,
                                           s, pⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)
    constants = s.constants
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    pˢᵗ = standard_pressure(s.dynamics)

    @inbounds begin
        p₀ = pⁿ[i, j, k]
        ρᵡ₀ = ρᵡⁿ[i, j, k]
        ρᵈ₀ = ρᵈⁿ[i, j, k]
        ρᵛ₀ = ρqᵐⁿ[i, j, k]
        δρᵡ = ρᵡ[i, j, k] - ρᵡ₀
        δρᵈ = s.ρᵈ[i, j, k] - ρᵈ₀
        δρᵛ = ρqᵐ[i, j, k] - ρᵛ₀
        ρᵈ = s.ρᵈ[i, j, k]
    end

    # The divisors are zero only before `set!`.
    p̂₀ = ifelse(p₀ == 0, one(p₀), p₀)
    ρ̂ᵡ₀ = ifelse(ρᵡ₀ == 0, one(ρᵡ₀), ρᵡ₀)
    ρ̂ᵈ₀ = ifelse(ρᵈ₀ == 0, one(ρᵈ₀), ρᵈ₀)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)

    r₀ = ρᵛ₀ / ρ̂ᵈ₀
    δr = (δρᵛ * ρᵈ₀ - ρᵛ₀ * δρᵈ) / (ρ̂ᵈ * ρ̂ᵈ₀)
    r = r₀ + δr

    κ̂ = formulation.exner_exponent
    κ₀ = clear_air_exner_exponent(κ̂, r₀, constants)
    κ = clear_air_exner_exponent(κ̂, r, constants)
    γ₀ = 1 / (1 - κ₀)
    γ = 1 / (1 - κ)
    δγ = γ * γ₀ * clear_air_exner_exponent_change(κ̂, r, r₀, δr, constants)

    δlnm = log1p(Rᵛ * δr / (Rᵈ + r₀ * Rᵛ))
    δlnp = γ * (log1p(δρᵡ / ρ̂ᵡ₀) + δlnm) + δγ * log(p̂₀ / pˢᵗ) / γ₀

    return p₀ * expm1(δlnp)
end

# The Exner exponent of air with vapor mixing ratio r and no condensate (`exner_exponent`), where
# the vapor-equivalent gas constant and heat capacity are those of the mixture, and its change
# κ(r) − κ(r₀) for δr = r − r₀.
@inline clear_air_exner_exponent(::DryExponent, r, constants) =
    dry_air_gas_constant(constants) / constants.dry_air.heat_capacity

@inline clear_air_exner_exponent(::VaporEquivalentExponent, r, constants) =
    (dry_air_gas_constant(constants) + r * vapor_gas_constant(constants)) /
    (constants.dry_air.heat_capacity + r * constants.vapor.heat_capacity)

@inline clear_air_exner_exponent_change(::DryExponent, r, r₀, δr, constants) = zero(δr)

@inline function clear_air_exner_exponent_change(::VaporEquivalentExponent, r, r₀, δr, constants)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    return δr * (Rᵛ * cᵖᵈ - Rᵈ * cᵖᵛ) / ((cᵖᵈ + r * cᵖᵛ) * (cᵖᵈ + r₀ * cᵖᵛ))
end

function StageEntryForceRemainder(direction, substepper::AcousticSubstepper, model, step_start)
    dynamics = model.dynamics

    return StageEntryForceRemainder(direction,
                                    pressure_gradient_stencil(dynamics),
                                    step_start.pressure_remainder,
                                    dynamics.total_density,
                                    dynamics.dry_density,
                                    step_start.total_moisture_density,
                                    dynamics.dry_mass_fraction,
                                    model.thermodynamic_constants)
end

@inline linearized_pressure_remainder(i, j, k, grid, r) = @inbounds r.pressure_remainder[i, j, k]

# (ρ − ρᵈ) − (ρ − ρᵈ)ⁿ: the change of the moisture loading since the step start.
@inline function total_moisture_density_change(i, j, k, grid, r)
    @inbounds begin
        ρ = r.total_density[i, j, k]
        ρᵈ = r.dry_density[i, j, k]
        ρˣⁿ = r.step_start_total_moisture_density[i, j, k]
    end
    return (ρ - ρᵈ) - ρˣⁿ
end

# The horizontal gradients are those of the loop's own stage-entry pressure gradient: over terrain,
# the constant-height gradient of the model's `pressure_gradient_stencil` (see
# terrain_compressible_physics.jl), whose metric terms the remainder then carries. The vertical
# component is the remainder of the Cartesian vertical force in either coordinate: the terrain
# loop forms its contravariant force from the assembled Cartesian tendencies.
pressure_gradient_stencil(dynamics) = nothing

@inline remainder_x_gradient(i, j, k, grid, ::Nothing, args...) = ∂xᶠᶜᶜ(i, j, k, grid, args...)
@inline remainder_y_gradient(i, j, k, grid, ::Nothing, args...) = ∂yᶜᶠᶜ(i, j, k, grid, args...)

@inline stage_entry_force_remainder(i, j, k, grid, r::SEFR) = stage_entry_force_remainder(i, j, k, grid, r.pressure_gradient_stencil, r)
@inline stage_entry_force_remainder(i, j, k, grid, ::Nothing, r::SEFR) = force_remainder(i, j, k, grid, r)

# The remainder is a mixture force like the pressure gradient and gravity it is the remainder of,
# so it lands on the dry-air momentum with the face dry-air mass fraction qᵈ = ρᵈ/ρ, as they do
# (`dynamics_mass_fraction*`).
@inline force_remainder(i, j, k, grid, r::SEFR{Val{:x}}) =
    @inbounds r.dry_mass_fraction.x[i, j, k] * remainder_x_gradient(i, j, k, grid, r.pressure_gradient_stencil, linearized_pressure_remainder, r)
@inline force_remainder(i, j, k, grid, r::SEFR{Val{:y}}) =
    @inbounds r.dry_mass_fraction.y[i, j, k] * remainder_y_gradient(i, j, k, grid, r.pressure_gradient_stencil, linearized_pressure_remainder, r)

# The bottom and top faces carry no vertical momentum tendency (see `_solve_vertical_momentum!`).
@inline function force_remainder(i, j, k, grid, r::SEFR{Val{:z}})
    g = r.thermodynamic_constants.gravitational_acceleration
    ∂z_R = ∂zᶜᶜᶠ(i, j, k, grid, linearized_pressure_remainder, r)
    δρˣ = ℑzᵃᵃᶠ(i, j, k, grid, total_moisture_density_change, r)
    qᵈ = @inbounds r.dry_mass_fraction.z[i, j, k]
    interior_face = (k > 1) & (k < size(grid, 3) + 1)
    return ifelse(interior_face, qᵈ * (∂z_R - g * δρˣ), zero(grid))
end

# The substeps run under `ReactantCore.@trace`: a plain loop on ordinary arrays, a single traced
# `while` loop under Reactant, so the compiled program holds one copy of the substep body rather
# than `Nτ`. Reverse-mode differentiation of that loop caches a minimal cut of its values (`mincut`).
function run_acoustic_substeps!(Nτ, model, substepper, stage, advection)
    @trace mincut=true track_numbers=false for n in 1:Nτ
        acoustic_substep!(model, substepper, stage, advection, n)
    end
    get(stage, :at_once, false) || finish_horizontal_momentum_perturbations!(model, after_substeps(Nτ, substepper, stage), stage)
    return nothing
end

function acoustic_substep_loop!(Nτ, model, substepper, stage, advection)
    if isnothing(substepper.graph_cache)
        run_acoustic_substeps!(Nτ, model, substepper, stage, advection)
    else
        # `stage.U⁰` is only read during open-boundary relaxation; omit it otherwise so
        # iteration-varying `StageStartState` rounding keys do not thrash the cache.
        open_boundary_start_state = has_open_sides(model.momentum.ρu, model.momentum.ρv) ? stage.U⁰ : nothing
        start_momentum = starts_from_difference(stage) ? (stage.U⁰.ρu, stage.U⁰.ρv) : nothing
        key = (Nτ, substepper, stage.Δτ, stage.δτᵐ⁺, stage.δτˢ⁻, stage.Gˢρᵡ, stage.forcing_interval, get(stage, :start, nothing), marches(stage), steps_with_start(stage),
               cow_parent_parity(parent(substepper.time_averaged_velocities.w)), open_boundary_start_state, start_momentum, model, model.timestepper.Gⁿ, advection)
        execute_captured!(substepper.graph_cache, architecture(model.grid), key) do
            run_acoustic_substeps!(Nτ, model, substepper, stage, advection)
        end
    end
    return nothing
end

# Apply the last substep's fused divergence damping and, for `SymmetricSubsteps`, the half substep
# of the momentum that closes the stage; exchange the halos of (ρu)′, (ρv)′ on distributed and
# multi-region grids, and enforce impenetrability, as the loop does after its explicit horizontal step.
function finish_horizontal_momentum_perturbations!(model, substepper, stage)
    close_horizontal_momentum_substeps!(horizontal_substep_form(model.timestepper), substepper, model, stage.Δτ)
    fill_substep_halos!((substepper.momentum_perturbation.u, substepper.momentum_perturbation.v), model)
    @apply_regionally enforce_wall_impenetrability!(substepper, regional_substep_view(model))
    return nothing
end

close_horizontal_momentum_substeps!(::ForwardBackwardSubsteps, substepper, model, Δτ) =
    apply_divergence_damping!(fused_divergence_damping(substepper.damping), substepper, model.grid, Δτ,
                              model.thermodynamic_constants)

close_horizontal_momentum_substeps!(::SymmetricSubsteps, substepper, model, Δτ) =
    @apply_regionally explicit_horizontal_step!(fused_divergence_damping(substepper.damping), substepper,
                                                regional_substep_view(model), Δτ, Δτ / 2)

# Build per-column predictors `ρ′★`, `ρθ′★` (cell centers) AND
# the explicit RHS for the tridiagonal `(ρw)′ᵐ⁺` solve at z-faces.
#
# Off-centered Crank–Nicolson with
#     - ω = forward_weight = "new side" weight
#     - 1 - ω = "old side" weight
#     - δτˢ⁻ = (1 − ω) Δτ
#
# See derivation in the split-explicit derivation in `docs/src/compressible_dynamics.md`.
@inline function compute_predictors(i, j, k, ρ′, ρθ′, ρw′, ρu′, ρv′,
                                    grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ)
    @inbounds begin
        V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
        ∇ʰ_M  = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, Ax_qᶠᶜᶜ, ρu′) + δyTᵃᶜᵃ(i, j, k, grid, Ay_qᶜᶠᶜ, ρv′))
        ∇ʰ_θM = div_xy_ρUθ(i, j, k, grid, θᴸ, ρu′, ρv′)

        ρ★ = ρ′[i, j, k] +
            Δτ * (Gˢρ[i, j, k] - ∇ʰ_M) - δτˢ⁻ * ∂zᶜᶜᶜ(i, j, k, grid, Fʷ, nothing, ρu′, ρv′, ρw′)

        ρθ★ = ρθ′[i, j, k] +
            Δτ * (fθ * Gˢρᵡ[i, j, k] - ∇ʰ_θM) - δτˢ⁻ * ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, θᴸ, nothing, ρu′, ρv′, ρw′)
    end
    return ρ★, ρθ★
end

@kernel function _build_predictors!(ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄, ρ′, ρθ′, ρw′, ρu′, ρv′,
                                    grid, dynamics, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)

    i, j, k = @index(Global, NTuple)

    @inbounds begin
        store!(ρθ′ˢ⁻, i, j, k, ρθ′[i, j, k]) # stash old (ρθ)′ for the divergence damping
        ρ★, ρθ★ = compute_predictors(i, j, k, ρ′, ρθ′, ρw′, ρu′, ρv′,
                                     grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ)
        ρ′★[i, j, k] = ρ★
        ρθ′★[i, j, k] = ρθ★
        accumulate_substep!(ū, i, j, k, ρu′[i, j, k], first_substep)
        accumulate_substep!(v̄, i, j, k, ρv′[i, j, k], first_substep)
    end
end

@inline function vertical_damping_rhs(i, j, k, grid, dˢ⁻, ρw⁻, ρw⁰, ρw⁺)
    dˢ⁻ == 0 && return zero(ρw⁰)
    ∂z⁺ = (ρw⁺ - ρw⁰) * Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z⁻ = (ρw⁰ - ρw⁻) * Δz⁻¹ᶜᶜᶜ(i, j, k - 1, grid)
    return - dˢ⁻ * (∂z⁺ - ∂z⁻) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
end

# Fused face-level RHS evaluation and factorized Thomas column solve for `(ρw)′ᵐ⁺`.
# Keeps a 2-register `(ρw⁻, ρw⁰)` window so in-place writes never clobber `∂z²(ρw)′` at `k + 1`.
@accuracy corrected_divisions @kernel function _solve_vertical_momentum!(ρw′, ρ′★, ρθ′★, ρ′, ρθ′, a, β, t,
                                           grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, g, dˢ⁻,
                                           fw, Gˢρw, sponge)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    FT = eltype(grid)
    Φ = eltype(ρw′)

    @inbounds begin
        ρw⁻ = ρw′[i, j, 1]
        ϕ⁻ = zero(Φ)
        ρw′[i, j, 1] = ϕ⁻

        if Nz >= 2
            ρw⁰ = ρw′[i, j, 2]
            C⁻ = Cᴸ[i, j, 1]
            ρθ′★⁻ = ρθ′★[i, j, 1]
            ρθ′⁻ = ρθ′[i, j, 1]
            ρ′★⁻ = ρ′★[i, j, 1]
            ρ′⁻ = ρ′[i, j, 1]

            for k = 2:Nz
                ρw⁺ = (dˢ⁻ != 0 || k < Nz) ? ρw′[i, j, k + 1] : zero(Φ)

                Gρwᵖ, Gρwᵇ, C⁻, ρθ′★⁻, ρθ′⁻, ρ′★⁻, ρ′⁻ =
                    vertical_pressure_and_buoyancy_rhs(i, j, k, grid, dynamics,
                                                       ρ′★, ρθ′★, ρ′, ρθ′, Cᴸ, g, δτᵐ⁺, δτˢ⁻,
                                                       C⁻, ρθ′★⁻, ρθ′⁻, ρ′★⁻, ρ′⁻, FT)

                Gρwᵈ = vertical_damping_rhs(i, j, k, grid, dˢ⁻, ρw⁻, ρw⁰, ρw⁺)
                Gρwˢ = sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw⁰)

                rhs = ρw⁰ + Δτ * fw * Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ

                aᵏ⁻¹ = a[i, j, k - 1]
                βᵏ = β[i, j, k]
                definitely_diagonally_dominant = abs(βᵏ) > 10 * eps(Φ)
                ϕ★ = (rhs - masked_multiply(aᵏ⁻¹, ϕ⁻)) / βᵏ
                ϕ⁻ = convert(Φ, ifelse(definitely_diagonally_dominant, ϕ★, rhs))
                ρw′[i, j, k] = ϕ⁻

                ρw⁻ = ρw⁰
                ρw⁰ = ρw⁺
            end

            ϕ⁺ = ϕ⁻
            for k = Nz-1:-1:2
                ϕ⁺ = convert(Φ, ρw′[i, j, k] - masked_multiply(t[i, j, k + 1], ϕ⁺))
                ρw′[i, j, k] = ϕ⁺
            end
        end
    end
end

# The caller carries the factors of the pressure `Cᴸ ρθ′` of the level below. If the compiler rounds both products of
# a difference, a cell's pressure is then one number for both its faces. If it fuses one (released CUDA.jl), it isn't.
@inline function vertical_pressure_and_buoyancy_rhs(i, j, k, grid, dynamics,
                                                    ρ′★, ρθ′★, ρ′, ρθ′, Cᴸ, g, δτᵐ⁺, δτˢ⁻,
                                                    C⁻, ρθ′★⁻, ρθ′⁻, ρ′★⁻, ρ′⁻, ::Type{FT}) where FT
    @inbounds begin
        C⁰ = Cᴸ[i, j, k]
        ρθ′★⁰ = ρθ′★[i, j, k]
        ρθ′⁰ = ρθ′[i, j, k]
        ρ′★⁰ = ρ′★[i, j, k]
        ρ′⁰ = ρ′[i, j, k]
    end

    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
    Δz⁻¹ᶠ = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)

    ∂r_p′★ = qᵈ * ((C⁰ * ρθ′★⁰ - C⁻ * ρθ′★⁻) * Δz⁻¹ᶠ)
    ∂r_p′ˢ⁻ = qᵈ * ((C⁰ * ρθ′⁰ - C⁻ * ρθ′⁻) * Δz⁻¹ᶠ)
    Gρwᵖ = δτˢ⁻ * ∂r_p′ˢ⁻ + δτᵐ⁺ * ∂r_p′★

    half = one(FT) / 2
    ρ′ᶜᶜᶠ★ = half * (ρ′★⁻ + ρ′★⁰)
    ρ′ᶜᶜᶠˢ⁻ = half * (ρ′⁻ + ρ′⁰)
    Gρwᵇ = qᵈ * g * (δτˢ⁻ * ρ′ᶜᶜᶠˢ⁻ + δτᵐ⁺ * ρ′ᶜᶜᶠ★)

    return Gρwᵖ, Gρwᵇ, C⁰, ρθ′★⁰, ρθ′⁰, ρ′★⁰, ρ′⁰
end

# θᴸ · (ρu)′ at an x-face. Used in the area-weighted horizontal
# divergence of the perturbation θ-flux.
@inline θFˣ(i, j, k, grid, θᴸ, ρu′) = @inbounds Axᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, θᴸ) * ρu′[i, j, k]
@inline θFʸ(i, j, k, grid, θᴸ, ρv′) = @inbounds Ayᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, θᴸ) * ρv′[i, j, k]

# ∇ʰ·(θᴸ (ρ𝐮)′), the horizontal divergence of the Θ flux
@inline div_xy_ρUθ(i, j, k, grid, θᴸ, ρu′, ρv′) =
    (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, θᴸ, ρu′) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, θᴸ, ρv′)) * V⁻¹ᶜᶜᶜ(i, j, k, grid)

# θᴸ · (ρw)′ at a z-face. Used in the vertical part of the perturbation
# θ-flux divergence; passed to `∂zᶜᶜᶜ` so the divergence is computed at
# cell centers from the face-located product.
@inline Fʷ(i, j, k, grid, dynamics, ρu′, ρv′, ρw′) = @inbounds ρw′[i, j, k]
@inline θFᶻ(i, j, k, grid, θᴸ, dynamics, ρu′, ρv′, ρw′) = ℑbzᵃᵃᶠ(i, j, k, grid, θᴸ) * Fʷ(i, j, k, grid, dynamics, ρu′, ρv′, ρw′)
@inline ℑb_wθ(i, j, k, grid, w, θ) = @inbounds w[i, j, k] * ℑbzᵃᵃᶠ(i, j, k, grid, θ)

@inline function ℑbzᵃᵃᶠ_from_neighbors(i, j, k, grid, f⁺, f⁻)
    p⁺ = peripheral_node(i, j, k,     grid, Center(), Center(), Center())
    p⁻ = peripheral_node(i, j, k - 1, grid, Center(), Center(), Center())
    f⁺ = ifelse(p⁺, f⁻, f⁺)
    f⁻ = ifelse(p⁻, f⁺, f⁻)
    return (f⁺ + f⁻) / 2
end

# Fused Step C + Step D for height-coordinate grids (where the forward sweep is strictly
# column-local): solves the factorized Thomas system for `(ρw)′`, then fuses recovery of
# `ρ′, ρθ′` and `w̄` accumulation directly into the backward substitution sweep.
@accuracy corrected_divisions @kernel function _solve_vertical_momentum_and_recover!(ρ′, ρθ′, ρθ′ⁿ, ρw′, w̄,
                                                       ρ′★, ρθ′★, a, β, t,
                                                       grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
                                                       θᴸ, Cᴸ, g, dˢ⁻,
                                                       fw, Gˢρw, sponge, first_substep)
    i, j = @index(Global, NTuple)
    solve = (ρ′, ρθ′, ρθ′ⁿ, ρw′, w̄, ρ′★, ρθ′★, a, β, t, grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, θᴸ, Cᴸ, g, dˢ⁻, fw, Gˢρw, sponge, first_substep)
    ϕ⁻ = eliminate_upward!(i, j, solve)
    recover_downward!(i, j, solve, ϕ⁻, ρ′)
end

# Step C up a column. Returns the value at the top level
@inline function eliminate_upward!(i, j, (ρ′, ρθ′, ρθ′ⁿ, ρw′, w̄, ρ′★, ρθ′★, a, β, t, grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, θᴸ, Cᴸ, g, dˢ⁻, fw, Gˢρw, sponge, first_substep))
    Nz = size(grid, 3)
    FT = eltype(grid)
    Φ = eltype(ρw′)

    @inbounds begin
        ρw⁻ = ρw′[i, j, 1]
        ϕ⁻ = zero(Φ)
        ρw′[i, j, 1] = ϕ⁻

        if Nz >= 2
            ρw⁰ = ρw′[i, j, 2]
            C⁻ = Cᴸ[i, j, 1]
            ρθ′★⁻ = ρθ′★[i, j, 1]
            ρθ′⁻ = ρθ′[i, j, 1]
            ρ′★⁻ = ρ′★[i, j, 1]
            ρ′⁻ = ρ′[i, j, 1]

            for k = 2:Nz
                ρw⁺ = (dˢ⁻ != 0 || k < Nz) ? ρw′[i, j, k + 1] : zero(Φ)

                Gρwᵖ, Gρwᵇ, C⁻, ρθ′★⁻, ρθ′⁻, ρ′★⁻, ρ′⁻ =
                    vertical_pressure_and_buoyancy_rhs(i, j, k, grid, dynamics,
                                                       ρ′★, ρθ′★, ρ′, ρθ′, Cᴸ, g, δτᵐ⁺, δτˢ⁻,
                                                       C⁻, ρθ′★⁻, ρθ′⁻, ρ′★⁻, ρ′⁻, FT)

                Gρwᵈ = vertical_damping_rhs(i, j, k, grid, dˢ⁻, ρw⁻, ρw⁰, ρw⁺)
                Gρwˢ = sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw⁰)

                rhs = ρw⁰ + Δτ * fw * Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ

                aᵏ⁻¹ = a[i, j, k - 1]
                βᵏ = β[i, j, k]
                definitely_diagonally_dominant = abs(βᵏ) > 10 * eps(Φ)
                ϕ★ = (rhs - masked_multiply(aᵏ⁻¹, ϕ⁻)) / βᵏ
                ϕ⁻ = convert(Φ, ifelse(definitely_diagonally_dominant, ϕ★, rhs))
                ρw′[i, j, k] = ϕ⁻

                ρw⁻ = ρw⁰
                ρw⁰ = ρw⁺
            end
        end
    end
    return ϕ⁻
end

# ρ′ after a substep, from its predictor and the new (ρw)′ below and above the cell
@inline recovered_density(ρ′★, ρw⁻, ρw⁺, δτᵐ⁺, Δz⁻¹) = ρ′★ - δτᵐ⁺ * ((ρw⁺ - ρw⁻) * Δz⁻¹)

# Step C down the column, and Step D
@inline function recover_downward!(i, j, (_, ρθ′, ρθ′ⁿ, ρw′, w̄, ρ′★, ρθ′★, a, β, t, grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, θᴸ, Cᴸ, g, dˢ⁻, fw, Gˢρw, sponge, first_substep), ϕ⁻, ρ′)
    Nz = size(grid, 3)
    Φ = eltype(ρw′)

    @inbounds begin
        ϕ⁺ = ρw′[i, j, Nz + 1]
        θₖ = θᴸ[i, j, Nz]
        θF⁺ = ℑbzᵃᵃᶠ_from_neighbors(i, j, Nz + 1, grid, θᴸ[i, j, Nz + 1], θₖ) * ϕ⁺

        if Nz == 1
            accumulate_substep!(w̄, i, j, 1, ϕ⁻, first_substep)
            θFₖ = ℑbzᵃᵃᶠ_from_neighbors(i, j, 1, grid, θₖ, θᴸ[i, j, 0]) * ϕ⁻
            Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, 1, grid)
            store!(ρ′, i, j, 1, recovered_density(ρ′★[i, j, 1], ϕ⁻, ϕ⁺, δτᵐ⁺, Δz⁻¹))
            ρθ′ⁿ[i, j, 1] = ρθ′★[i, j, 1] - δτᵐ⁺ * ((θF⁺ - θFₖ) * Δz⁻¹)
        else
            accumulate_substep!(w̄, i, j, Nz, ϕ⁻, first_substep)
            θ⁻ = θᴸ[i, j, Nz - 1]
            θFₖ = ℑbzᵃᵃᶠ_from_neighbors(i, j, Nz, grid, θₖ, θ⁻) * ϕ⁻
            Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, Nz, grid)
            store!(ρ′, i, j, Nz, recovered_density(ρ′★[i, j, Nz], ϕ⁻, ϕ⁺, δτᵐ⁺, Δz⁻¹))
            ρθ′ⁿ[i, j, Nz] = ρθ′★[i, j, Nz] - δτᵐ⁺ * ((θF⁺ - θFₖ) * Δz⁻¹)

            ϕ⁺  = ϕ⁻
            θF⁺ = θFₖ
            θₖ  = θ⁻

            for k = Nz-1:-1:2
                ϕₖ = convert(Φ, ρw′[i, j, k] - masked_multiply(t[i, j, k + 1], ϕ⁺))
                ρw′[i, j, k] = ϕₖ
                accumulate_substep!(w̄, i, j, k, ϕₖ, first_substep)

                θ⁻  = θᴸ[i, j, k - 1]
                θFₖ = ℑbzᵃᵃᶠ_from_neighbors(i, j, k, grid, θₖ, θ⁻) * ϕₖ
                Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
                store!(ρ′, i, j, k, recovered_density(ρ′★[i, j, k], ϕₖ, ϕ⁺, δτᵐ⁺, Δz⁻¹))
                ρθ′ⁿ[i, j, k] = ρθ′★[i, j, k] - δτᵐ⁺ * ((θF⁺ - θFₖ) * Δz⁻¹)

                ϕ⁺  = ϕₖ
                θF⁺ = θFₖ
                θₖ  = θ⁻
            end

            ϕ¹ = zero(Φ)
            accumulate_substep!(w̄, i, j, 1, ϕ¹, first_substep)
            θF¹ = ℑbzᵃᵃᶠ_from_neighbors(i, j, 1, grid, θₖ, θᴸ[i, j, 0]) * ϕ¹
            Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, 1, grid)
            store!(ρ′, i, j, 1, recovered_density(ρ′★[i, j, 1], ϕ¹, ϕ⁺, δτᵐ⁺, Δz⁻¹))
            ρθ′ⁿ[i, j, 1] = ρθ′★[i, j, 1] - δτᵐ⁺ * ((θF⁺ - θF¹) * Δz⁻¹)
        end
    end
end

@inline accumulate_substep!(::Nothing, i, j, k, value, first_substep) = nothing

@inline function accumulate_substep!(dest, i, j, k, value, first_substep)
    @inbounds if first_substep isa Bool
        dest[i, j, k] = first_substep ? value : dest[i, j, k] + value
    else
        dest[i, j, k] = ifelse(first_substep, value, dest[i, j, k] + value)
    end
    return nothing
end

# Post-solve recovery (used on terrain grids where Step C reads neighboring columns of `ρθ′`,
# requiring a kernel barrier before overwriting `ρ′` and `ρθ′`; horizontal time-averaged
# velocities are already accumulated during the predictor pass).
@kernel function _post_solve_recovery!(ρ′, ρθ′, ρw′, ρu′, ρv′, ρ′★, ρθ′★, w̄, grid, dynamics, δτᵐ⁺, θᴸ, first_substep)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ′[i, j, k]  = ρ′★[i, j, k]  - δτᵐ⁺ * ∂zᶜᶜᶜ(i, j, k, grid, Fʷ, dynamics, ρu′, ρv′, ρw′)
        ρθ′ᵐ⁺ = ρθ′★[i, j, k] - δτᵐ⁺ * ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, θᴸ, dynamics, ρu′, ρv′, ρw′)
        ρθ′[i, j, k] = ρθ′ᵐ⁺
        accumulate_substep!(w̄, i, j, k, ρw′[i, j, k], first_substep)
    end
end

#####
##### Section 9 — Damping
#####

# Terrain grids specialize these gradients to retain the constant-height chain rule.
@inline x_damping_gradient(i, j, k, grid, args...) = δxTᶠᵃᵃ(i, j, k, grid, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline y_damping_gradient(i, j, k, grid, args...) = δyTᵃᶠᵃ(i, j, k, grid, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)

# No-op default
@inline apply_divergence_damping!(::NoDivergenceDamping, args...) = nothing

# Divergence damping is applied either in its own kernel right after each substep (separate), or
# fused into the next substep's explicit horizontal step (`explicit_horizontal_step!`). Both compute
# the same correction; fusing saves a kernel launch and a halo fill per substep. One of the two
# functions below returns `NoDivergenceDamping`. Only `ThermalDivergenceDamping` can be fused: its
# correction is a single pass over fields that stay put until the next substep's predictors.
fused_divergence_damping(damping) = NoDivergenceDamping()
fused_divergence_damping(damping::ThermalDivergenceDamping) = damping

separate_divergence_damping(damping) = damping
separate_divergence_damping(::ThermalDivergenceDamping) = NoDivergenceDamping()

# The fields whose halos are exchanged after `_post_solve_recovery!` on a distributed grid, in one
# launch per side: (ρθ)′, whose horizontal and vertical neighbors the next substep reads, and what
# the damping reads next to it. Nothing else read off-column is written in a substep except (ρu)′, (ρv)′.
post_recovery_halo_fields(damping, substepper) = (substepper.density_potential_temperature_perturbation,)

# `ThermalDivergenceDamping` differentiates (ρθ)′ − (ρθ)′ˢ⁻ horizontally, and reads no halo of
# (ρθ)′ˢ⁻ before this fill.
post_recovery_halo_fields(::ThermalDivergenceDamping, substepper) =
    (substepper.density_potential_temperature_perturbation,
     substepper.previous_density_potential_temperature_perturbation)

# Implicit-vertical-damping prefactors threaded into the column tridiag and
# its RHS. Returns `(dᵐ⁺, dˢ⁻) = (ω, 1−ω) · α · Δz²` for
# `ThermalDivergenceDamping` with `damp_vertical = true`, and `(0, 0)` for
# `NoDivergenceDamping` or when the user opts out via `damp_vertical = false`
# — which makes the tridiag and predictor-RHS additions vanish, recovering
# the pure off-centered CN acoustic system. In the latter case the off-
# centering itself supplies the vertical damping (Klemp et al. 2018 eq. 32).
@inline implicit_damping_factors(::AcousticDampingStrategy, ω, grid, FT) = (zero(FT), zero(FT))

@inline function implicit_damping_factors(damping::ThermalDivergenceDamping, ω, grid, FT)
    damping.damp_vertical || return (zero(FT), zero(FT))
    α    = convert(FT, damping.coefficient)
    Δz   = damping_vertical_spacing(damping.minimum_vertical_spacing, grid, FT)
    base = α * Δz^2
    return (convert(FT, ω) * base, convert(FT, 1 - ω) * base)
end

# The minimum vertical spacing Δz of the implicit vertical damping: stored when the substepper is
# built (`materialize_damping`), or computed on every call where it is not.
# TODO: `minimum_zspacing` is not inferred in Oceananigans (the keyword method of `minimum` on a
# `KernelFunctionOperation` returns `Any`). The assertion keeps the launches that take the damping
# factors inferred.
@inline damping_vertical_spacing(::Nothing, grid, FT) = convert(FT, minimum_zspacing(grid))::FT
@inline damping_vertical_spacing(Δz, grid, FT) = convert(FT, Δz)

# Store the minimum vertical spacing of the implicit vertical damping, which otherwise reduces over
# the grid on every substep (`implicit_damping_factors`). Only a damping that folds the vertical part
# into the column solve needs it.
materialize_damping(grid, damping) = damping

function materialize_damping(grid, damping::ThermalDivergenceDamping)
    damping.damp_vertical || return damping
    Δz = static_minimum_zspacing(grid)
    return ThermalDivergenceDamping(damping.coefficient, damping.length_scale, damping.damp_vertical, Δz)
end

# The minimum vertical spacing of a grid whose vertical spacing is fixed, or `nothing` where it changes
# in time (a `MutableVerticalDiscretization`): then it is computed on every substep.
static_minimum_zspacing(grid) = convert(eltype(grid), minimum_zspacing(grid))
static_minimum_zspacing(::MutableGridOfSomeKind) = nothing

# The regions of a multi-region grid share their vertical discretization.
static_minimum_zspacing(grid::MultiRegionGrids) =
    isnothing(static_minimum_zspacing(grid[1])) ? nothing : convert(eltype(grid), minimum_zspacing(grid))

# Klemp, Skamarock & Ha (2018) acoustic divergence damping (MPAS form).
# In the linearized acoustic mode,
#
#   (ρθ)′ − (ρθ)′ˢ⁻ ≈ −Δτ · θᴸ · ∇·((ρu)′, (ρv)′, (ρw)′)
#
# so D ≡ ((ρθ)′ − (ρθ)′ˢ⁻) / θᴸ is a discrete proxy for −Δτ · ∇·(ρu)′.
# The default per-substep momentum correction is horizontal:
#
#   Δ(ρu)′ = −γ · ∂x D , Δ(ρv)′ = −γ · ∂y D
#
# with per-direction horizontal diffusivities:
#
#   γˣ = α · Δx² / Δτ,   γʸ = α · Δy² / Δτ
#
# or, when `length_scale = ℓ` is specified, fixed diffusivity
#
#   γ = α · ℓ² / Δτ
#
# in both horizontal directions.
# If `damp_vertical = true`, the vertical contribution
#
#   γ_z = α · Δz² / Δτ
#
# is folded into the column tridiag instead of applied as a post-substep
# correction.
# `α` is the dimensionless Klemp 2018 coefficient (`config_smdiv` in MPAS,
# default 0.1). Linear stability of the explicit forward-Euler horizontal
# step gives `A(k) = 1 − 4α · Σᵢ sin²(kᵢ Δxᵢ/2)`; worst case (2-D Nyquist)
# is `8α ≤ 2 → α ≤ 0.25`; we default to 0.1 for margin. The optional
# vertical component is not applied by default; the default vertical acoustic
# damping comes from off-centering (`forward_weight > 0.5`) in the implicit
# column solve.
function apply_divergence_damping!(damping::ThermalDivergenceDamping, substepper, grid, Δτ, thermodynamic_constants)
    @apply_regionally launch!(architecture(grid), grid, thermal_divergence_damping(damping, substepper, grid, Δτ)...)
    return nothing
end

thermal_divergence_damping(damping, substepper, grid, Δτ) =
    (:xyz, _thermal_divergence_damping!,
     substepper.momentum_perturbation.u,
     substepper.momentum_perturbation.v,
     substepper.density_potential_temperature_perturbation,
     substepper.previous_density_potential_temperature_perturbation,
     substepper.linearization_potential_temperature,
     grid, kernel_time_step(architecture(grid), grid, Δτ), horizontal_damping_scales(damping, grid)...)

function horizontal_damping_scales(damping::ThermalDivergenceDamping, grid)
    α = damping.coefficient
    TX, TY, _ = topology(grid)
    x_damping_scale = TX === Flat ? NoHorizontalDampingScale() : horizontal_damping_scale(damping, α)
    y_damping_scale = TY === Flat ? NoHorizontalDampingScale() : horizontal_damping_scale(damping, α)
    return x_damping_scale, y_damping_scale
end

@inline dρθ′(i, j, k, grid, ρθ′, ρθ′ˢ⁻) = @inbounds ρθ′[i, j, k] - ρθ′ˢ⁻[i, j, k]

struct NoHorizontalDampingScale end

# Stores only the dimensionless Klemp coefficient α. Δτ is excluded from the
# struct so that a TracedRNumber substep size never ends up as a struct field
# (embedding traced values in structs causes invalid LLVM IR in Reactant kernels).
# Δτ is passed as a direct scalar argument to the kernel instead.
struct LocalHorizontalDampingScale{FT}
    α :: FT
end

# Stores α · ℓ² (without the 1/Δτ factor) for the same reason.
struct FixedHorizontalDampingScale{FT}
    coefficient :: FT
end

@inline horizontal_damping_scale(damping::ThermalDivergenceDamping{FT, Nothing}, α) where FT =
    LocalHorizontalDampingScale(α)

@inline function horizontal_damping_scale(damping::ThermalDivergenceDamping, α)
    ℓ = convert(typeof(α), damping.length_scale)
    return FixedHorizontalDampingScale(α * ℓ^2)
end

@inline κˣ(i, j, k, grid, ::NoHorizontalDampingScale, Δτ) = zero(grid)
@inline κʸ(i, j, k, grid, ::NoHorizontalDampingScale, Δτ) = zero(grid)

@inline κˣ(i, j, k, grid, scale::FixedHorizontalDampingScale, Δτ) = scale.coefficient / Δτ
@inline κʸ(i, j, k, grid, scale::FixedHorizontalDampingScale, Δτ) = scale.coefficient / Δτ

# Isotropic, mesh-varying horizontal damping (MPAS-style): a single scalar diffusivity
# κ = α/Δτ · ℓ² applied identically in x and y, with ℓ the *smallest* local horizontal
# spacing.  Using min(Δx, Δy) (rather than Δx, Δy separately, or the geometric mean
# √(ΔxΔy), or cbrt(V) which is dragged down by the thin Δz) keeps the explicit-diffusion
# number κΔτ/Δ² ≤ α in both directions everywhere — including the converging meridians at
# high latitude, where √(ΔxΔy) would push it past the α ≤ 0.25 stability bound.
# Smallest local horizontal spacing, excluding Flat dimensions. A Flat direction has degenerate
# unit spacing (Δ = 1), which must not enter the min — otherwise it collapses the diffusivity in the
# non-Flat direction(s). Treating Flat dims as +∞ makes `min` select the physical spacing.
@inline function _min_horizontal_spacing(i, j, k, grid)
    FT = eltype(grid)
    TX, TY, _ = topology(grid)
    Δx = TX === Flat ? FT(Inf) : Δxᶠᶜᶜ(i, j, k, grid)
    Δy = TY === Flat ? FT(Inf) : Δyᶜᶠᶜ(i, j, k, grid)
    return min(Δx, Δy)
end

@inline _κ_local(i, j, k, grid, scale::LocalHorizontalDampingScale, Δτ) =
    scale.α * _min_horizontal_spacing(i, j, k, grid)^2 / Δτ
@inline κˣ(i, j, k, grid, scale::LocalHorizontalDampingScale, Δτ) = _κ_local(i, j, k, grid, scale, Δτ)
@inline κʸ(i, j, k, grid, scale::LocalHorizontalDampingScale, Δτ) = _κ_local(i, j, k, grid, scale, Δτ)


# Horizontal divergence damping in the form of Klemp, Skamarock & Ha (2018)
# eq. (36): per-substep momentum correction is the gradient of the (ρθ)′
# tendency, divided by θᴸ at the face,
#   Δ(ρu)′ = −γˣ · ∂x[(ρθ)′ − (ρθ)′ˢ⁻] / ℑxᶠᵃᵃ(θᴸ)
#   Δ(ρv)′ = −γʸ · ∂y[(ρθ)′ − (ρθ)′ˢ⁻] / ℑyᵃᶠᵃ(θᴸ)
# with local default diffusivities γˣ = α Δx² / Δτ and γʸ = α Δy² / Δτ.
# If the user passes a fixed `length_scale`, both directions use the fixed
# diffusivity γ = α length_scale² / Δτ for backwards-compatible tuning.
# The vertical component lives in the column tridiag (it's a Laplacian on
# (ρw)′ folded into the implicit acoustic solve), not here.
@kernel function _thermal_divergence_damping!(ρu′, ρv′, ρθ′, ρθ′ˢ⁻, θᴸ, grid, Δτ,
                                              x_damping_scale, y_damping_scale)
    i, j, k = @index(Global, NTuple)

    @inbounds begin
        ρu′[i, j, k] -= x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
        ρv′[i, j, k] -= y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)
    end
end

# The corrections γˣ ∂x D / θᴸ and γʸ ∂y D / θᴸ that the damping subtracts from (ρu)′ and (ρv)′.
@inline function x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
    ∂x_div = x_damping_gradient(i, j, k, grid, dρθ′, ρθ′, ρθ′ˢ⁻)
    θᴸᶠᶜᶜ  = ℑxᶠᵃᵃ(i, j, k, grid, θᴸ)
    γˣ = κˣ(i, j, k, grid, x_damping_scale, Δτ)
    return γˣ * ∂x_div / θᴸᶠᶜᶜ
end

@inline function y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)
    ∂y_div = y_damping_gradient(i, j, k, grid, dρθ′, ρθ′, ρθ′ˢ⁻)
    θᴸᶜᶠᶜ  = ℑyᵃᶠᵃ(i, j, k, grid, θᴸ)
    γʸ = κʸ(i, j, k, grid, y_damping_scale, Δτ)
    return γʸ * ∂y_div / θᴸᶜᶠᶜ
end

# Direct divergence damping (`DirectDivergenceDamping`): form the *horizontal* Θ-flux divergence
# δ = ∂x(θᴸ(ρu)′) + ∂y(θᴸ(ρv)′) directly from the velocity — the divergence carried by the (ρθ)′
# continuity equation (Klemp, Skamarock & Ha 2018, eq. 36) — rather than approximating it through the
# (ρθ)′ tendency as `ThermalDivergenceDamping` does. The horizontal momentum is then corrected by the
# θᴸ-scaled gradient:
#   Δ(ρu)′ = α Δx² ∂x[δ] / θᴸ,   Δ(ρv)′ = α Δy² ∂y[δ] / θᴸ,   δ = ∇ʰ·(θᴸ(ρ𝐮)′).
# Horizontal only — by design. Folding the vertical Θ-flux divergence ∂z(θᴸ(ρw)′) into δ damps the
# *resolved* vertical flux and blows up the baroclinic wave; the horizontal divergence is the correct
# quantity for the horizontal filter (cf. PR #794, which fixes the same cold-start blow-up this way).
# Two launches: materialize δ into the (now-free, post-recovery) density-predictor scratch, halo-fill it,
# then take its gradient. The local diffusivity α Δx² carries no 1/Δτ — δ is the divergence itself, not
# the Δτ-scaled (ρθ)′ tendency — which also removes the thermal form's cold-start ∝ α/Δτ spurious force.
function apply_divergence_damping!(damping::DirectDivergenceDamping, substepper, grid, Δτ, thermodynamic_constants)
    arch = architecture(grid)
    α = convert(eltype(grid), damping.coefficient)

    δ   = substepper.density_predictor   # free between recovery and the next predictor build
    θᴸ  = substepper.linearization_potential_temperature
    ρu′ = substepper.momentum_perturbation.u
    ρv′ = substepper.momentum_perturbation.v

    @apply_regionally launch!(arch, grid, :xyz, _compute_div_xy_ρUθ!, δ, grid, θᴸ, ρu′, ρv′)
    fill_substep_halos!(δ, grid)
    @apply_regionally launch!(arch, grid, :xyz, _apply_direct_divergence_damping!, ρu′, ρv′, grid, δ, θᴸ, α)

    return nothing
end

# δ = ∇ʰ·(θᴸ(ρ𝐮)′), the divergence `_build_predictors!` uses, so the damped divergence matches the Θ equation's
@kernel function _compute_div_xy_ρUθ!(δ, grid, θᴸ, ρu′, ρv′)
    i, j, k = @index(Global, NTuple)
    @inbounds δ[i, j, k] = div_xy_ρUθ(i, j, k, grid, θᴸ, ρu′, ρv′)
end

@kernel function _apply_direct_divergence_damping!(ρu′, ρv′, grid, δ, θᴸ, α)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρu′[i, j, k] += α * Δxᶠᶜᶜ(i, j, k, grid)^2 * x_damping_gradient(i, j, k, grid, δ) / ℑxᶠᵃᵃ(i, j, k, grid, θᴸ)
        ρv′[i, j, k] += α * Δyᶜᶠᶜ(i, j, k, grid)^2 * y_damping_gradient(i, j, k, grid, δ) / ℑyᵃᶠᵃ(i, j, k, grid, θᴸ)
    end
end

#####
##### Section 10 — Time-averaged velocity for non-acoustic scalar transport
#####
##### WRF/MPAS dynamics-transport split: non-acoustic scalars (moisture,
##### tracers, chemistry, TKE) advect against the substep-loop-averaged
##### velocity, not a snapshot. (The slow `ρθ` tendency is part of the
##### acoustic system, computed separately before the loop.) We accumulate
##### raw `momentum_perturbation` each substep, then normalize at stage end:
#####
#####   ⟨ρu⟩ = ρuᴸ + (1/Nτ) ∑ₙ (ρu)′(n) = model.momentum.ρu + accum/Nτ
#####   ⟨u⟩  ≈ ⟨ρu⟩ / ρᴸ_face
#####
##### ρ′ sees the off-centered vertical flux (1 − ω)(ρw)′(n−1) + ω(ρw)′(n), so ⟨ρw⟩ must too.
##### The vertical solve is the only writer of (ρw)′ inside the loop, so the sum of that flux over
##### n = 1…Nτ telescopes onto the raw accumulation:
#####
#####   ∑ₙ [(1 − ω)(ρw)′(n−1) + ω(ρw)′(n)] = ∑ₙ (ρw)′(n) − (1 − ω)[(ρw)′(Nτ) − (ρw)′(0)]
#####
##### The rewind (ρw)′(0) is zero in stage 1 but not in stages 2–3, so it is recomputed
##### from Uᴸ_outer.
#####
##### `model.momentum.*` and `model.dynamics.dry_density` are still the stage-entry
##### (Uᴸ_stage) values here. Dividing by ρᴸ ignores ρ's variation over the
##### loop, small for acoustic perturbations.
#####

function finalize_time_averaged_velocity!(substepper, model, Nτ, Uᴸ_outer)
    grid = model.grid
    arch = architecture(grid)
    FT   = eltype(grid)
    inv_Nτ = one(FT) / Nτ
    ωˢ⁻ = 1 - substepper.forward_weight

    # The velocities at the faces between the panels of a Yin-Yang grid, from the accumulated momentum
    compute_time_averaged_seam_face_velocities!(substepper.seam_face_velocities, substepper, model, inv_Nτ)

    # `model.dynamics.dry_density` and `model.momentum.*` are still the
    # stage-entry (Uᴸ) values here — the substep loop only touched
    # substepper-owned perturbation fields. They serve as ρᴸ and ρu/v/wᴸ.
    @apply_regionally launch_finalize_time_averaged_velocity!(substepper.time_averaged_velocities,
                                                              model.momentum, model.dynamics.dry_density,
                                                              substepper.momentum_perturbation.w,
                                                              Uᴸ_outer.ρu, Uᴸ_outer.ρv, Uᴸ_outer.ρw,
                                                              grid, model.dynamics, inv_Nτ, ωˢ⁻)

    fill_horizontal_velocity_halos!(substepper.time_averaged_velocities)
    set_seam_face_velocities!(substepper.time_averaged_velocities, substepper.seam_face_velocities, grid)

    return nothing
end

# The east and north faces of a Yin-Yang panel are halo nodes, where the halo fill above interpolates ⟨u⟩ and
# ⟨v⟩ from the other panel. Every substep moved the density through those faces with the halo-filled momentum
# perturbation, though, and the halo fill is linear: the mass the loop moved is the stage-entry momentum plus
# the halo fill of the accumulated perturbation, and the velocities at those faces are that mean momentum
# divided by the stage-entry density, as at the interior faces (see `compute_seam_face_velocities!` in
# `AtmosphereModels`). They are computed while the accumulation is still in `time_averaged_velocities`, and
# kept in `seam_face_velocities` across the halo fill of the velocities.
compute_time_averaged_seam_face_velocities!(::Nothing, substepper, model, inv_Nτ) = nothing

function compute_time_averaged_seam_face_velocities!(seam_face_velocities, substepper, model, inv_Nτ)
    Σρu′, Σρv′, _ = substepper.time_averaged_velocities
    fill_halo_regions!((Σρu′, Σρv′))

    @apply_regionally launch_time_averaged_seam_face_velocities!(seam_face_velocities.u, seam_face_velocities.v, Σρu′, Σρv′,
                                                   model.momentum.ρu, model.momentum.ρv,
                                                   model.dynamics.dry_density, model.grid, inv_Nτ)

    return nothing
end

function launch_time_averaged_seam_face_velocities!(uˢ, vˢ, Σρu′, Σρv′, ρu, ρv, ρᴸ, grid, inv_Nτ)
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    launch!(arch, grid, KernelParameters(1:1, 1:Ny, 1:Nz), _compute_x_seam_face_velocity!, uˢ, Σρu′, ρu, ρᴸ, grid, Nx + 1, inv_Nτ)
    launch!(arch, grid, KernelParameters(1:Nx, 1:1, 1:Nz), _compute_y_seam_face_velocity!, vˢ, Σρv′, ρv, ρᴸ, grid, Ny + 1, inv_Nτ)
    return nothing
end

@kernel function _compute_x_seam_face_velocity!(uˢ, Σρu′, ρu, ρᴸ, grid, i, inv_Nτ)
    _, j, k = @index(Global, NTuple)
    @inbounds uˢ[1, j, k] = (ρu[i, j, k] + Σρu′[i, j, k] * inv_Nτ) / ℑxᶠᵃᵃ(i, j, k, grid, ρᴸ)
end

@kernel function _compute_y_seam_face_velocity!(vˢ, Σρv′, ρv, ρᴸ, grid, j, inv_Nτ)
    i, _, k = @index(Global, NTuple)
    @inbounds vˢ[i, 1, k] = (ρv[i, j, k] + Σρv′[i, j, k] * inv_Nτ) / ℑyᵃᶠᵃ(i, j, k, grid, ρᴸ)
end

set_seam_face_velocities!(velocities, ::Nothing, grid) = nothing

function set_seam_face_velocities!(velocities, seam_face_velocities, grid)
    @apply_regionally launch_set_seam_face_velocities!(velocities.u, velocities.v,
                                                       seam_face_velocities.u, seam_face_velocities.v, grid)
    return nothing
end

function launch_set_seam_face_velocities!(u, v, uˢ, vˢ, grid)
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    launch!(arch, grid, KernelParameters(1:1, 1:Ny, 1:Nz), _set_x_seam_face_velocity!, u, uˢ, Nx + 1)
    launch!(arch, grid, KernelParameters(1:Nx, 1:1, 1:Nz), _set_y_seam_face_velocity!, v, vˢ, Ny + 1)
    return nothing
end

@kernel function _set_x_seam_face_velocity!(u, uˢ, i)
    _, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] = uˢ[1, j, k]
end

@kernel function _set_y_seam_face_velocity!(v, vˢ, j)
    i, _, k = @index(Global, NTuple)
    @inbounds v[i, j, k] = vˢ[i, 1, k]
end

# Over `face_extent(grid)`, so that the east and north faces of a bounded grid, through which an open
# boundary carries the prescribed stage-entry momentum, take its velocity like every other face. The top
# face, the impermeable lid, keeps the zero the start of the stage gave it.
function launch_finalize_time_averaged_velocity!(averages, momentum, ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer,
                                                 grid, dynamics, inv_Nτ, ωˢ⁻)
    launch!(architecture(grid), grid,
            velocity_averaging(face_extent(grid), averages, averages, momentum, ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer, grid, dynamics, inv_Nτ, ωˢ⁻)...)
    return nothing
end

velocity_averaging(extent, averages, sums, momentum, ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer, grid, dynamics, inv_Nτ, ωˢ⁻) =
    (extent, _finalize_time_averaged_velocity!,
     averages.u, averages.v, averages.w, sums.u, sums.v, sums.w, momentum.ρu, momentum.ρv, momentum.ρw,
     ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer, grid, dynamics, inv_Nτ, ωˢ⁻)

@kernel function _finalize_time_averaged_velocity!(u_avg, v_avg, w_avg, u_sum, v_sum, w_sum,
                                                   ρu_stage, ρv_stage, ρw_stage,
                                                   ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer,
                                                   grid, dynamics, inv_Nτ, ωˢ⁻)
    i, j, k = @index(Global, NTuple)
    Nx, Ny, Nz = size(grid)
    _, x_face, y_face, z_face = interior_nodes(i, j, k, grid)

    @inbounds begin
        if x_face
            Σρu′ = ifelse(i <= Nx, u_sum[i, j, k], zero(eltype(u_sum)))
            ρu_total = ρu_stage[i, j, k] + Σρu′ * inv_Nτ
            ρᶠᶜᶜ = ℑxᶠᵃᵃ(i, j, k, grid, ρᴸ)
            ρ̂ᶠᶜᶜ = ifelse(ρᶠᶜᶜ == 0, one(ρᶠᶜᶜ), ρᶠᶜᶜ)
            u_avg[i, j, k] = ρu_total / ρ̂ᶠᶜᶜ
        end

        if y_face
            Σρv′ = ifelse(j <= Ny, v_sum[i, j, k], zero(eltype(v_sum)))
            ρv_total = ρv_stage[i, j, k] + Σρv′ * inv_Nτ
            ρᶜᶠᶜ = ℑyᵃᶠᵃ(i, j, k, grid, ρᴸ)
            ρ̂ᶜᶠᶜ = ifelse(ρᶜᶠᶜ == 0, one(ρᶜᶠᶜ), ρᶜᶠᶜ)
            v_avg[i, j, k] = ρv_total / ρ̂ᶜᶠᶜ
        end

        if z_face
            if k <= Nz
                ρwᴸ = transport_ρw(i, j, k, grid, dynamics, ρu_stage, ρv_stage, ρw_stage)
                ρw′⁰ = transport_ρw_rewind(i, j, k, grid, dynamics, ρu_outer, ρv_outer, ρw_outer, ρu_stage, ρv_stage, ρw_stage)
                ρw_total = ρwᴸ + (w_sum[i, j, k] - ωˢ⁻ * (ρw′[i, j, k] - ρw′⁰)) * inv_Nτ
                ρᶜᶜᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρᴸ)
                ρ̂ᶜᶜᶠ = ifelse(ρᶜᶜᶠ == 0, one(ρᶜᶜᶠ), ρᶜᶜᶠ)
                w_avg[i, j, k] = ρw_total / ρ̂ᶜᶜᶠ * (k > 1)
            else
                w_avg[i, j, k] = 0
            end
        end
    end
end

@inline transport_ρw(i, j, k, grid, dynamics, ρu_stage, ρv_stage, ρw_stage) =
    @inbounds ρw_stage[i, j, k]

# The vertical momentum of the start state less that of the stage entry: computed, or as the start of the stage stored it
@inline transport_ρw_rewind(i, j, k, grid, dynamics, ρu⁰, ρv⁰, ρw⁰, ρuᴸ, ρvᴸ, ρwᴸ) =
    transport_ρw(i, j, k, grid, dynamics, ρu⁰, ρv⁰, ρw⁰) - transport_ρw(i, j, k, grid, dynamics, ρuᴸ, ρvᴸ, ρwᴸ)

@inline transport_ρw_rewind(i, j, k, grid, dynamics, ::Nothing, ::Nothing, rewind, ρuᴸ, ρvᴸ, ρwᴸ) = @inbounds rewind[i, j, k]

#####
##### Section 11 — Full-state recovery at stage end
#####

# After the substep loop completes for a stage, reconstruct the full
# prognostic state ρ, ρu, ρv, ρw, ρθ from the stage-entry linearization
# state plus the accumulated perturbations:
#   ρᵐ⁺  = ρᴸ  + ρ′
#   ρθᵐ⁺ = ρθᴸ + (ρθ)′
#   ρuᵐ⁺ = ρuᴸ + (ρu)′, etc.
#
# Velocity diagnosis is deliberately not done in this kernel. Face velocities
# require neighbor-cell density interpolation; computing them while this same
# kernel writes ρ can read a GPU-scheduling-dependent mix of old and new
# neighbor values. The driver calls AtmosphereModels.compute_velocities! after
# recovery and halo fill.
#
# Each sum is rounded with the round-off treatment `rounding` (see `RoundingTreatments`);
# `key` seeds its random numbers, offset by one per prognostic with `offset_rounding_key`.
@kernel function _recover_full_state!(ρ, ρθ, m,
                                      ρ′, ρθ′, ρu′, ρv′, ρw′,
                                      ρᴸ, ρuᴸ, ρvᴸ, ρwᴸ, ρθᴸ,
                                      grid, dynamics, rounding, key, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρᵐ⁺  = rounded_add(rounding, ρᴸ[i, j, k],  ρ′[i, j, k],  i, j, k, offset_rounding_key(key, 1))
        ρθᵐ⁺ = rounded_add(rounding, ρθᴸ[i, j, k], ρθ′[i, j, k], i, j, k, offset_rounding_key(key, 2))
        ρuᵐ⁺ = rounded_add(rounding, ρuᴸ[i, j, k], ρu′[i, j, k], i, j, k, offset_rounding_key(key, 3))
        ρvᵐ⁺ = rounded_add(rounding, ρvᴸ[i, j, k], ρv′[i, j, k], i, j, k, offset_rounding_key(key, 4))
        ρwᵐ⁺ = recovered_vertical_momentum(residual.ρw, rounding, i, j, k, grid, dynamics, ρwᴸ[i, j, k],
                                           ρu′, ρv′, ρw′, offset_rounding_key(key, 5))

        # The residuals are those of round-to-nearest sums: a stage that carries them rounds to nearest.
        store_rounding_error!(residual.ρ,  i, j, k, ρᴸ[i, j, k],  ρ′[i, j, k],  ρᵐ⁺)
        store_rounding_error!(residual.ρᵡ, i, j, k, ρθᴸ[i, j, k], ρθ′[i, j, k], ρθᵐ⁺)
        store_rounding_error!(residual.ρu, i, j, k, ρuᴸ[i, j, k], ρu′[i, j, k], ρuᵐ⁺)
        store_rounding_error!(residual.ρv, i, j, k, ρvᴸ[i, j, k], ρv′[i, j, k], ρvᵐ⁺)

        ρ[i, j, k]  = ρᵐ⁺
        ρθ[i, j, k] = ρθᵐ⁺

        m.ρu[i, j, k] = ρuᵐ⁺
        m.ρv[i, j, k] = ρvᵐ⁺
        m.ρw[i, j, k] = ρwᵐ⁺
    end
end

@inline acoustic_recovered_vertical_momentum(i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′) =
    @inbounds ρwᴸ_ccf + ρw′[i, j, k]

# Round-to-nearest keeps the original summation order (bitwise unchanged); other treatments
# round the sum of the stage-entry value and the whole recovered increment.
@inline rounded_recovered_vertical_momentum(::RoundToNearest, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key) =
    acoustic_recovered_vertical_momentum(i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′)

@inline function rounded_recovered_vertical_momentum(rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key)
    δ = acoustic_recovered_vertical_momentum(i, j, k, grid, dynamics, 0, ρu′, ρv′, ρw′)
    return rounded_add(rounding, ρwᴸ_ccf, δ, i, j, k, key)
end

@inline recovered_vertical_momentum(::Nothing, rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key) =
    rounded_recovered_vertical_momentum(rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key)

# With a residual to keep, the sum is that of the stage-entry value and the whole recovered increment.
@inline function recovered_vertical_momentum(residual, rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key)
    δ = acoustic_recovered_vertical_momentum(i, j, k, grid, dynamics, 0, ρu′, ρv′, ρw′)
    ρwᵐ⁺ = ρwᴸ_ccf + δ
    store_rounding_error!(residual, i, j, k, ρwᴸ_ccf, δ, ρwᵐ⁺)
    return ρwᵐ⁺
end

#####
##### Section 12 — Substep loop driver
#####

# Per-substep open-boundary enforcement (Breeze.jl issue #738).
# The perturbation scalars `ρ′,(ρθ)′` carry zero-gradient halos on `Bounded`
# dims, so an open lateral boundary reflects the acoustic pressure perturbation
# back inward — the boundary mass flux is then carried only by the frozen slow
# tendency `Gˢρ`, biasing mass balance under transient inflow. WRF/ERF/MPAS
# instead enforce the specified lateral boundary every substep.
# We mirror that by relaxing the outermost open-boundary cell of `ρ′`, `(ρθ)′`
# toward the prescribed wall value `v` each substep. `update_state!` applied the
# prognostic `ValueBoundaryCondition` to the base at stage entry, so
# `ρᴸ[halo] = 2v − ρᴸ[cell]` and the target perturbation is
# `v − ρᴸ[cell] = (ρᴸ[halo] − ρᴸ[cell]) / 2`, read straight from the base field.
# The loop's `(ρθ)′` is its pressure variable ϖ, which holds the moisture content
# besides the perturbation of the thermodynamic density (Section 3b), and the end
# of the stage takes that content off the boundary cell like any other. Its target
# is therefore the prescribed perturbation plus the content the cell holds after
# this substep (the content at the forcing interval the substep has reached),
# so that the relaxed cell is the prescribed thermodynamic density once the
# content comes off. The content is zero in dry air.
# Relaxation factor `α ∈ (0, 1]` (default 0.5, via
# `SplitExplicitTimeDiscretization(; open_boundary_relaxation = α)`). No-op on any
# side without an active `NormalFlowBoundaryCondition` (periodic/walls/`nothing`
# all skip it) — zero cost when no open lateral BC is present.

@inline is_active_open_bc(bc) = (bc isa BoundaryCondition{<:NormalFlow}) && !(bc.condition isa Nothing)

# Relax ρ′ and (ρθ)′ at the outermost open-boundary cell toward the prescribed
# wall value in a single kernel: target = v − cᴸ[iᴮ] = (cᴸ[iᴴ] − cᴸ[iᴮ]) / 2, plus
# the content of the loop's (ρθ)′ there (`content_arguments` are those of `substep_content`).
# `iᴮ` is the outermost interior cell index, `iᴴ` the adjacent halo cell index.
@kernel function _relax_open_boundary_x!(ρ′, ρθ′, ρᴸ, ρθᴸ, iᴮ, iᴴ, α, content_arguments)
    j, k = @index(Global, NTuple)
    content = substep_content(iᴮ, j, k, content_arguments...)
    @inbounds begin
        ρ′[iᴮ, j, k]  += α * ((ρᴸ[iᴴ, j, k]  - ρᴸ[iᴮ, j, k])  / 2 - ρ′[iᴮ, j, k])
        ρθ′[iᴮ, j, k] += α * (((ρθᴸ[iᴴ, j, k] - ρθᴸ[iᴮ, j, k]) / 2 + content) - ρθ′[iᴮ, j, k])
    end
end

@kernel function _relax_open_boundary_y!(ρ′, ρθ′, ρᴸ, ρθᴸ, jᴮ, jᴴ, α, content_arguments)
    i, k = @index(Global, NTuple)
    content = substep_content(i, jᴮ, k, content_arguments...)
    @inbounds begin
        ρ′[i, jᴮ, k]  += α * ((ρᴸ[i, jᴴ, k]  - ρᴸ[i, jᴮ, k])  / 2 - ρ′[i, jᴮ, k])
        ρθ′[i, jᴮ, k] += α * (((ρθᴸ[i, jᴴ, k] - ρθᴸ[i, jᴮ, k]) / 2 + content) - ρθ′[i, jᴮ, k])
    end
end

# What the loop's pressure variable holds beyond the perturbation of the thermodynamic density with
# `remaining_interval` of the stage's forcing interval still to run: the content the end of the
# stage takes off (`_remove_moisture_content!`), less the ramp over the remaining interval. The
# rate of that ramp, (ς − 1) Gρᵡ + ς Gᵂ, is the difference of the scaled and the thermodynamic
# tendency, so the sensitivities are not evaluated again.
@inline function substep_content(i, j, k, content, Gˢρᵡ, Gρᵡ, remaining_interval, grid, Λᴴ, dynamics,
                                 Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, Δτ, ωˢ⁻)
    ∇_ΛM = fast_content_divergence(i, j, k, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    return @inbounds content[i, j, k] - remaining_interval * (Gˢρᵡ[i, j, k] - Gρᵡ[i, j, k]) - Δτ * ∇_ΛM
end

# The west, east, south and north sides at which the substeps relax ρ′ and (ρθ)′ toward the open boundary
open_sides(ρu, ρv) = (is_active_open_bc(ρu.boundary_conditions.west), is_active_open_bc(ρu.boundary_conditions.east),
                      is_active_open_bc(ρv.boundary_conditions.south), is_active_open_bc(ρv.boundary_conditions.north))

# Whether any side of any region is open: a multi-region field holds the boundary conditions of each region
has_open_sides(ρu, ρv) = any(open_sides(ρu, ρv))
has_open_sides(ρu::MultiRegionField, ρv) = any(any, construct_regionally(open_sides, ρu, ρv).regional_objects)

# `n` substeps of the stage have run.
function apply_open_boundary_relaxation!(substepper, model, stage, n)
    has_open_sides(model.momentum.ρu, model.momentum.ρv) || return nothing
    fill_integrated_momentum_halos!(substepper, model)
    @apply_regionally launch_open_boundary_relaxation!(substepper, model, stage, n)
    return nothing
end

function launch_open_boundary_relaxation!(substepper, model, stage, n)
    grid = model.grid
    arch = architecture(grid)
    west, east, south, north = open_sides(model.momentum.ρu, model.momentum.ρv)
    Nx, Ny, _ = size(grid)
    α   = substepper.open_boundary_relaxation
    ρ′  = substepper.density_perturbation
    ρθ′ = substepper.density_potential_temperature_perturbation
    ρᴸ  = model.dynamics.dry_density
    ρθᴸ = thermodynamic_density(model.formulation)

    # The forcing interval this substep has reached falls short of the stage's by this much.
    (; Δτ, Gˢρᵡ, U⁰, forcing_interval) = stage
    remaining_interval = forcing_interval - n * Δτ * substepper.thermodynamic_tendency_factor
    Gρᵡ = model.timestepper.Gⁿ[thermodynamic_density_name(model.formulation)]
    content_arguments = (substepper.stage_end_moisture_content, Gˢρᵡ, Gρᵡ, remaining_interval,
                         fast_content_arguments(substepper, model, U⁰)..., Δτ, 1 - substepper.forward_weight)

    west  && launch!(arch, grid, :yz, _relax_open_boundary_x!, ρ′, ρθ′, ρᴸ, ρθᴸ, 1, 0, α, content_arguments)
    east  && launch!(arch, grid, :yz, _relax_open_boundary_x!, ρ′, ρθ′, ρᴸ, ρθᴸ, Nx, Nx + 1, α, content_arguments)
    south && launch!(arch, grid, :xz, _relax_open_boundary_y!, ρ′, ρθ′, ρᴸ, ρθᴸ, 1, 0, α, content_arguments)
    north && launch!(arch, grid, :xz, _relax_open_boundary_y!, ρ′, ρθ′, ρᴸ, ρθᴸ, Ny, Ny + 1, α, content_arguments)
    return nothing
end

# Zero normal perturbations at walls and prescribed-flow faces.

@kernel function _zero_x_wall_faces!(ρu′, Nx, left, right)
    j, k = @index(Global, NTuple)
    @inbounds begin
        left && (ρu′[1, j, k] = 0)
        right && (ρu′[Nx + 1, j, k] = 0)
    end
end

@kernel function _zero_y_wall_faces!(ρv′, Ny, left, right)
    i, k = @index(Global, NTuple)
    @inbounds begin
        left && (ρv′[i, 1, k] = 0)
        right && (ρv′[i, Ny + 1, k] = 0)
    end
end

# Whether the left and right sides of a dimension are walls. On a distributed grid either side
# may be a seam with another rank, and on a multi-region grid with another region, instead.
closed_sides(::Type{TwoSided{L, R}}) where {L, R} = (L === Closed, R === Closed)
closed_sides(topology) = (false, false)

function enforce_wall_impenetrability!(substepper, model)
    grid = model.grid
    arch = architecture(grid)
    TX, TY, _ = topology(grid)
    Nx, Ny, _ = size(grid)
    ρu′ = substepper.momentum_perturbation.u
    ρv′ = substepper.momentum_perturbation.v
    west, east = closed_sides(TX)
    south, north = closed_sides(TY)
    # Auxiliary `nothing` BCs do not zero faces. Enforce zero perturbations explicitly
    # to match the topology-aware divergence and hold prescribed flow in the stage-entry state.
    (west || east) && launch!(arch, grid, :yz, _zero_x_wall_faces!, ρu′, Nx, west, east)
    (south || north) && launch!(arch, grid, :xz, _zero_y_wall_faces!, ρv′, Ny, south, north)
    return nothing
end

@inline function predictor_perturbation_rhs!(i, j, k, ρ′★, ρθ′ˢ⁻, ū, v̄,
                                             ρ′, ρθ′, ρw′, ρu′, ρv′,
                                             grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)
    @inbounds begin
        store!(ρθ′ˢ⁻, i, j, k, ρθ′[i, j, k])
        accumulate_substep!(ū, i, j, k, ρu′[i, j, k], first_substep)
        accumulate_substep!(v̄, i, j, k, ρv′[i, j, k], first_substep)
        ρ★, ρθ★ = compute_predictors(i, j, k, ρ′, ρθ′, ρw′, ρu′, ρv′,
                                     grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ)
        ρ★₀ = convert(eltype(ρ′★), ρ★)
        ρ′★[i, j, k] = ρ★₀
        θρ★ = θᴸ[i, j, k] * ρ★₀
    end
    return ρθ★, θρ★
end

# Fused predictor build and factorized implicit vertical advection column sweep: solves
# `(I + Δτ Lⁱ)(ρθ′★ − θᴸ ρ′★)` in the upward/downward sweeps and restores `+ θᴸ ρ′★`.
# Where the whole column is explicit, the solution is the right-hand side.
@accuracy corrected_divisions @kernel function _build_and_solve_implicit_advection_predictors!(ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄,
                                                                 ρ′, ρθ′, ρw′, ρu′, ρv′,
                                                                 a, β, t, identity,
                                                                 grid, Δτ, δτˢ⁻,
                                                                 Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    Φ = eltype(ρθ′★)

    @inbounds if is_identity(identity, i, j)
        f = θρ★ = zero(Φ)
        for k = 1:Nz
            ρθ★, θρ★ = predictor_perturbation_rhs!(i, j, k, ρ′★, ρθ′ˢ⁻, ū, v̄,
                                                   ρ′, ρθ′, ρw′, ρu′, ρv′,
                                                   grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)
            f = convert(Φ, convert(Φ, ρθ★) - θρ★)
            ρθ′★[i, j, k] = f + θρ★
        end
        # The solve rounds the last `θρ★` before it adds it, and fuses the others with the sum
        Nz > 1 && (ρθ′★[i, j, Nz] = f + θρ★)
    else
        implicit_predictors!(i, j, (ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄, ρ′, ρθ′, ρw′, ρu′, ρv′, a, β, t, identity, grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep))
    end
end

# Up for the right-hand sides and the elimination, down for the substitution
@inline function implicit_predictors!(i, j, (ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄, ρ′, ρθ′, ρw′, ρu′, ρv′, a, β, t, identity, grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep))
    Nz = size(grid, 3)
    Φ = eltype(ρθ′★)
    @inbounds begin
        ρθ★, θρ★ = predictor_perturbation_rhs!(i, j, 1, ρ′★, ρθ′ˢ⁻, ū, v̄,
                                               ρ′, ρθ′, ρw′, ρu′, ρv′,
                                               grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)
        f¹ = convert(Φ, convert(Φ, ρθ★) - θρ★)
        ϕ⁻ = convert(Φ, f¹ / β[i, j, 1])

        if Nz == 1
            ρθ′★[i, j, 1] = ϕ⁻ + θρ★
        else
            ρθ′★[i, j, 1] = ϕ⁻

            for k = 2:Nz
                ρθ★, θρ★ = predictor_perturbation_rhs!(i, j, k, ρ′★, ρθ′ˢ⁻, ū, v̄,
                                                       ρ′, ρθ′, ρw′, ρu′, ρv′,
                                                       grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep)
                fᵏ = convert(Φ, convert(Φ, ρθ★) - θρ★)
                aᵏ⁻¹ = a[i, j, k - 1]
                βᵏ = β[i, j, k]
                definitely_diagonally_dominant = abs(βᵏ) > 10 * eps(Φ)
                ϕ★ = (fᵏ - masked_multiply(aᵏ⁻¹, ϕ⁻)) / βᵏ
                ϕ⁻ = convert(Φ, ifelse(definitely_diagonally_dominant, ϕ★, fᵏ))
                k < Nz && (ρθ′★[i, j, k] = ϕ⁻)
            end

            ϕ⁺ = ϕ⁻
            ρθ′★[i, j, Nz] = ϕ⁺ + θρ★
            for k = Nz-1:-1:1
                ϕ⁺ = convert(Φ, ρθ′★[i, j, k] - masked_multiply(t[i, j, k + 1], ϕ⁺))
                ρθ′★[i, j, k] = ϕ⁺ + θᴸ[i, j, k] * ρ′★[i, j, k]
            end
        end
    end
end

#####
##### The predictors and the column solve of a substep in one march
#####
##### The predictors store what the column solve behind them loads again, in the same columns. The march does both on one way up: the
##### predictors of a level, the right-hand side for (ρw)′ and a step of the elimination. No thread reads what another one stores: of its
##### neighbors only (ρu)′, (ρv)′ and θᴸ. The first march of a stage makes the factors of the matrix. Nobody stores ρ′: who needs it recovers
##### it. Columns whose vertical advection has an implicit part need their predictors complete before the elimination, so they go up twice.
#####

# ρ′ as the last march left it
@inline density_of_march(i, j, k, grid, ρ′★, ρw′, δτᵐ⁺) =
    @inbounds recovered_density(ρ′★[i, j, k], ρw′[i, j, k], ρw′[i, j, k + 1], δτᵐ⁺, Δz⁻¹ᶜᶜᶜ(i, j, k, grid))

# The same for a kernel that holds (ρw)′ below and above the cell
@inline density_between(ρ′, i, j, k, ρw⁻, ρw⁺) = @inbounds ρ′[i, j, k]
@inline density_between((; grid, arguments)::KernelFunctionOperation{<:Any, <:Any, <:Any, <:Any, <:Any, typeof(density_of_march)}, i, j, k, ρw⁻, ρw⁺) =
    density_of_march(i, j, k, grid, arguments[1], TwoLevels(k, ρw⁻, ρw⁺), arguments[3])

# `predictors` and `solve`: the arguments of the two kernels that this one replaces
@accuracy corrected_divisions @kernel function _predict_and_solve_in_one_march!(predictors, solve, coefficients, dᵐ⁺, makes_factors)
    i, j = @index(Global, NTuple)
    ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄, ρ′, ρθ′, ρw′ᵒ, ρu′, ρv′, a★, β★, t★, identity, grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep = predictors
    density_memory, _, _, ρw′, _, _, _, a, β, t, _, dynamics, _, δτᵐ⁺, _, _, Cᴸ, g, dˢ⁻, fw, Gˢρw, sponge, _ = solve
    Nz, FT, Φ = size(grid, 3), eltype(grid), eltype(ρw′)
    factors, matrix = (; a, β), (θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics)
    ϕ⁻ = zero(Φ)

    @inbounds if is_identity(identity, i, j)
        β⁻ = first_pivot!(i, j, factors, t, grid, coefficients, nothing, ZDirection(), matrix, makes_factors)
        ρw⁻, ρw⁰ = zero(Φ), ρw′ᵒ[i, j, 1]
        ρw′[i, j, 1] = ϕ⁻
        C⁻ = ρθ′★⁻ = ρθ′⁻ = ρ′★⁻ = ρ′⁻ = zero(Φ)
        for k in 1:Nz
            ρw⁺ = ρw′ᵒ[i, j, k + 1]
            ρ′⁰, ρθ′⁰ = density_between(ρ′, i, j, k, ρw⁰, ρw⁺), ρθ′[i, j, k]
            store!(ρθ′ˢ⁻, i, j, k, ρθ′⁰)
            ρ★, ρθ★ = compute_predictors(i, j, k, ThisLevel(ρ′⁰), ThisLevel(ρθ′⁰), TwoLevels(k, ρw⁰, ρw⁺), ρu′, ρv′,
                                         grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ)
            ρ′★[i, j, k] = ρ′★⁰ = convert(eltype(ρ′★), ρ★)
            # Without an implicit part the solution is the right-hand side. The implicit solve rounds the last θρ★ before it adds it, and
            # fuses the others with the sum. (What comes through `ifelse` is no product any more for the compiler.)
            θρ★ = θᴸ[i, j, k] * ρ′★⁰
            f = convert(Φ, convert(Φ, ρθ★) - θρ★)
            top = (k == Nz) & (k > 1)
            ρθ′★[i, j, k] = ρθ′★⁰ = convert(Φ, ifelse(top, f + ifelse(top, θρ★, zero(θρ★)), f + θρ★))

            C⁰ = Cᴸ[i, j, k]
            if k > 1
                Gρwᵖ, Gρwᵇ = vertical_pressure_and_buoyancy_rhs(i, j, k, grid, dynamics, ThisLevel(ρ′★⁰), ThisLevel(ρθ′★⁰), ThisLevel(ρ′⁰), ThisLevel(ρθ′⁰),
                                                                ThisLevel(C⁰), g, δτᵐ⁺, δτˢ⁻, C⁻, ρθ′★⁻, ρθ′⁻, ρ′★⁻, ρ′⁻, FT)
                Gρwᵈ = vertical_damping_rhs(i, j, k, grid, dˢ⁻, ρw⁻, ρw⁰, ifelse(dˢ⁻ != 0 || k < Nz, ρw⁺, zero(Φ)))
                Gρwˢ = sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw⁰)
                rhs = ρw⁰ + Δτ * fw * Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ
                aᵏ⁻¹, β⁻ = factors_of_level!(i, j, k, factors, t, grid, coefficients, nothing, ZDirection(), matrix, β⁻, makes_factors)
                ϕ⁻ = Oceananigans.Solvers.eliminate_level!(i, j, k, grid, ρw′, ThisLevel(rhs), ϕ⁻, nothing, ZDirection(), (), aᵏ⁻¹, β⁻)
            end
            ρw⁻, ρw⁰, C⁻, ρθ′★⁻, ρθ′⁻, ρ′★⁻, ρ′⁻ = ρw⁰, ρw⁺, C⁰, ρθ′★⁰, ρθ′⁰, ρ′★⁰, ρ′⁰
        end
    else
        # The predictors overwrite what ρ′ is recovered from, so it goes to its memory for the elimination behind them
        implicit_predictors!(i, j, (ρ′★, ρθ′★, ρθ′ˢ⁻, ū, v̄, StoredWhenRead(ρ′, density_memory), ρθ′, ρw′ᵒ, ρu′, ρv′, a★, β★, t★, identity,
                                    grid, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ, first_substep))
        factors_of_system!(i, j, Nz, factors, t, grid, coefficients, nothing, ZDirection(), matrix, makes_factors)
        ϕ⁻ = eliminate_upward!(i, j, solve)
    end

    recover_downward!(i, j, solve, ϕ⁻, nothing)
end

# Whether the substeps of a stage are such marches: not between regions or ranks, with walls at the sides or over terrain, nor for a time stepper
# that reads the perturbations again (`sums_beside`). Listing `F166` in `AEOLUS_INFRA_DISABLE` turns it off.
marches(stage::NamedTuple) = get(stage, :marches, Val(false)) === Val(true)
marches(model, substepper, advection, start) = advection isa AdaptiveImplicitVerticalAdvection && !switched_off("F166") && takes_turns(start) &&
    sums_beside(start, substepper.damping, ends_in_one_launch(substepper, model)) && eltype(substepper.density_perturbation) === eltype(substepper.momentum_perturbation.w) === eltype(substepper.density_perturbation.grid)

# ρ′ when `n` substeps have changed it
density_after(n, substepper, stage) = !marches(stage) || n == 0 ? substepper.density_perturbation :
    KernelFunctionOperation{Center, Center, Center}(density_of_march, substepper.density_perturbation.grid, substepper.density_predictor,
                                                    substepper.momentum_perturbation.w, stage.δτᵐ⁺)

function launch_march!(substepper, model, stage, start, n)
    (; grid, dynamics) = model
    dᵐ⁺, _ = implicit_damping_factors(substepper.damping, eltype(grid)(substepper.forward_weight), grid, eltype(grid))
    solver = substepper.vertical_solver
    before = zero_perturbations(substepper, start, :w)
    predictors = implicit_predictor_arguments(before, model, stage, n == 1, density_after(n - 1, before, stage))
    solve = column_solve_arguments(dynamics, zero_perturbations(substepper, start), model, stage, n == 1)
    launch!(architecture(grid), grid, :xy, _predict_and_solve_in_one_march!, predictors, solve, (solver.a, solver.b, solver.c), dᵐ⁺, factors_for_solve(n == 1))
    return nothing
end

# The (ρθ)′ implicit-advection system is the same on every substep of a stage — its coefficients depend only on
# the frozen stage-entry w and ρᵈ caches and on Δτ — so it is factored once per stage (`factor_implicit_advection!`)
# and each substep only substitutes. The factorization reproduces `implicit_step!` bitwise: it evaluates the
# implicit solver's own coefficients with the arguments `implicit_step!` passes.
factor_implicit_advection!(model, substepper, advection, Δτ) = nothing

function factor_implicit_advection!(model, substepper, advection::AdaptiveImplicitVerticalAdvection, Δτ)
    field = substepper.density_potential_temperature_predictor
    args = implicit_step_solver_arguments(field, nothing, nothing, nothing, model.clock, fields(model),
                                          Δτ, advection, substepper.vertical_velocity_cache, substepper.density_cache)
    compute_factorization!(substepper.implicit_advection_solver, args...)
    return nothing
end

# A factorized solver with the coefficients of the model's implicit solver (`implicit_diffusion_solver`). The kernel
# that reads its factors asks `is_identity` for each column.
factorized_implicit_solver(grid) =
    BatchedTridiagonalSolver(grid;
                             lower_diagonal = VerticallyImplicitDiffusionLowerDiagonal(),
                             diagonal       = VerticallyImplicitDiffusionDiagonal(),
                             upper_diagonal = VerticallyImplicitDiffusionUpperDiagonal(),
                             factorized = true,
                             leave_out_identity = true)

# The coefficient arguments `Oceananigans.TimeSteppers.implicit_step!` passes to `solve!`: the vertically
# implicit closures (`nothing` for the substep's solve, which integrates advection alone), the advection
# scheme with its velocity and density, the boundary conditions of `field`, and the forcing (`nothing`: the
# solve has no implicit forcing).
# TODO: this mirrors `implicit_step!`; an Oceananigans helper returning these arguments would remove the duplication.
function implicit_step_solver_arguments(field, closure, closure_fields, tracer_index, clock, model_fields, Δt,
                                        advection, w, density)
    implicit_closure, implicit_closure_fields = implicit_step_closures(closure, closure_fields)
    LX, LY, LZ = location(field)
    bcs = field.boundary_conditions
    return (implicit_closure, implicit_closure_fields, tracer_index, LX(), LY(), LZ(), Δt, clock, model_fields,
            advection, w, density, bcs.top, bcs.bottom, bcs.immersed, field, nothing)
end

# The vertically implicit closures among `closure`, as `implicit_step!` selects them: `nothing` when there are none.
function implicit_step_closures(closure, closure_fields)
    implicit_closure, implicit_closure_fields = vertically_implicit_closures(closure, closure_fields)
    return implicit_closure === () ? (nothing, nothing) : (implicit_closure, implicit_closure_fields)
end

# The per-stage implicit steps (scalars; momentum and the thermodynamic variable) solve up to this
# many fields per column thread (`solve_tridiagonal_columns_in_place!`); 1 solves each field with a
# kernel of its own. The limits are the number of scratch arrays (`implicit_step_scratch`, 4) and
# the size of a GPU kernel's arguments, which each field of a batch adds to (CUDA allows 4 KiB,
# and the model's fields, passed once, take much of that): lower it if a kernel fails to compile
# with a formal-parameter-space overflow.
const column_solve_batch_size = 3

# Shared-operator fields reuse `implicit_solver.t` (one factorization), so up to 6 fit in registers without spilling.
const shared_column_solve_batch_size = 6

# Per-request key identifying fields whose vertical tridiagonal matrices are identical.
function implicit_operator_key(implicit_closure, implicit_closure_fields, field, tracer_index, advection, velocities, rhs = nothing)
    loc = location(field)
    w = isnothing(velocities) ? nothing : velocities.w
    closure_key = implicit_closure_operator_key(implicit_closure, implicit_closure_fields, tracer_index)
    advection_key = implicit_advection_operator_key(advection, loc, w)
    bc_key = needs_implicit_solver(field.boundary_conditions) ? field : nothing
    return (loc, closure_key, advection_key, bc_key)
end

implicit_advection_operator_key(op::DensityWeightedImplicitOperator, loc, w) = (implicit_advection_operator_key(op.scheme, loc, w), op.density)
implicit_advection_operator_key(advection, loc, w) = needs_implicit_solver(advection) ? (advection, w) : nothing

function implicit_advection_operator_key(advection::AdaptiveImplicitVerticalAdvection, loc, w)
    loc === (Center, Center, Center) || return (advection, w)
    td = time_discretization(vertical_scheme(advection))
    return (:adaptive_implicit_center, td.cfl, td.Δt[], w)
end

@inline field_data(f::Field) = f.data
@inline field_data(a) = a

@inline request_field_data(request) = field_data(first(request))

@inline rhs_data(rhs::RK3RHS) = RK3RHS(field_data(rhs.u⁰), field_data(rhs.G), rhs.Δt)
@inline rhs_data(f) = field_data(f)

@inline request_rhs(request::NTuple{4, Any}) = field_data(first(request))
@inline request_rhs(request::NTuple{5, Any}) = rhs_data(request[5])

@inline filter_implicit_requests(implicit_closure, ::Tuple{}) = ()

@inline function filter_implicit_requests(implicit_closure, requests::Tuple)
    request = first(requests)
    remaining = filter_implicit_requests(implicit_closure, Base.tail(requests))
    return needs_implicit_step(implicit_closure, request...) ? (request, remaining...) : remaining
end

function solve_implicit_request_group!(fields::F, rhss::R, representative::Rep, implicit_solver, shared) where {F, R, Rep}
    # Shared groups have no IMEX boundary conditions, so the diagonal boundary term folds away without `ϕ`.
    ϕ = fields isa Tuple ? nothing : first(representative)
    args = implicit_step_arguments(shared, implicit_step_column(representative...), ϕ)
    solve!(fields, implicit_solver, rhss, args...)
    return nothing
end

@inline @generated function select_by_mask(t::Tuple, ::Val{MASK}) where MASK
    M = fieldcount(t)
    exprs = [:(getfield(t, $i)) for i in 1:M if ((MASK >> (i - 1)) & 1) != 0]
    return Expr(:tuple, exprs...)
end

@inline @generated function split_tuple(t::Tuple, ::Val{N}) where N
    M = fieldcount(t)
    k = clamp(N, 0, M)
    head = Expr(:tuple, (:(getfield(t, $i)) for i in 1:k)...)
    tail = Expr(:tuple, (:(getfield(t, $i)) for i in (k + 1):M)...)
    return :(($head, $tail))
end

@noinline function solve_shared_mask!(needed::Tuple, ::Val{MASK}, implicit_solver, shared) where MASK
    group = select_by_mask(needed, Val(MASK))
    fields = map(request_field_data, group)
    rhss = map(request_rhs, group)
    return solve_implicit_request_group!(fields, rhss, first(group), implicit_solver, shared)
end

@noinline function solve_single_mask!(needed::Tuple, ::Val{MASK}, implicit_solver, shared) where MASK
    request = first(select_by_mask(needed, Val(MASK)))
    return solve_implicit_request_group!(request_field_data(request), request_rhs(request),
                                         request, implicit_solver, shared)
end

# Return the mask of the fields that are alone, and those of the groups that aren't solved here because `waits(mask)`
@generated function dispatch_shared_groups!(needed::Tuple, op_keys::Tuple, ::Val{B},
                                            implicit_solver, shared, waits::W) where {B, W}
    M = fieldcount(op_keys)
    all_mask = ~UInt64(0) >> (64 - M)
    waiting = [Symbol(:waiting, i) for i in 1:M]
    stmts = Any[:(handled = UInt64(0)), :(singles = UInt64(0)), (:($mask = UInt64(0)) for mask in waiting)...]
    for i in 1:M
        bit = UInt64(1) << (i - 1)
        match_stmts = Any[:(matches = UInt64(0))]
        for j in (i + 1):M
            jbit = UInt64(1) << (j - 1)
            push!(match_stmts, :(if getfield(op_keys, $j) === key; matches |= $jbit; end))
        end
        dispatch_chunk = if i == 1 && 2 <= M <= B
            quote
                if chunk == $all_mask
                    solve_implicit_request_group!(map(request_field_data, needed),
                                                  map(request_rhs, needed),
                                                  first(needed), implicit_solver, shared)
                else
                    solve_shared_mask!(needed, Val(chunk), implicit_solver, shared)
                end
            end
        else
            :(solve_shared_mask!(needed, Val(chunk), implicit_solver, shared))
        end
        push!(stmts, quote
            if (handled & $bit) == 0
                key = getfield(op_keys, $i)
                $(match_stmts...)
                matches &= ~handled
                if matches == 0
                    singles |= $bit
                else
                    rem = $bit | matches
                    while count_ones(rem) >= 2
                        chunk = UInt64(0)
                        for _ in 1:$B
                            rem == 0 && break
                            b = rem & -rem
                            rem &= rem - 1
                            chunk |= b
                        end
                        handled |= chunk
                        if $(waiting[i]) == 0 && waits(chunk)
                            $(waiting[i]) = chunk
                        else
                            $dispatch_chunk
                        end
                    end
                end
            end
        end)
    end
    push!(stmts, :(return singles, filter(!iszero, ($(waiting...),))))
    return Expr(:block, stmts...)
end

#####
##### Fields whose systems differ only in their implicit vertical advection
#####
##### Adaptive implicit advection leaves most columns explicit, and there tracers with the same diffusivity have the same
##### matrix, although each falls at its own speed. So one sweep solves for all of them without advection, and then a second
##### launch solves again, each field with its own system, where a face of a column may be implicit in that field. The right-hand
##### sides must not be the solutions, because the second launch needs them again.
#####
##### Where there is no diffusion, an entry beside the diagonal is a zero whose sign comes from the velocity, and it can decide the
##### sign of a zero in the solution. The sweep doesn't know the velocities, so it marks such columns for the second launch, too.
#####
##### LIMIT: this isn't done where today one field would be alone in the last batch, so with 1, 4, 7, ... fields that no shared
##### operator takes. Such a field divides with a common reciprocal, and its last digits could change in a sweep that divides
##### exactly. `warn_that_one_field_is_alone` says so once.
#####

# `F140` switches it on. (Only host code asks. So it's a value and not a method: a method that `__init__` replaces throws away the host code
# that was built with it.)
const SHARES_SWEEP_WITHOUT_ADVECTION = Ref(false)
shares_sweep_without_advection() = SHARES_SWEEP_WITHOUT_ADVECTION[]

# Three more kinds of sweeps, each switched on by its number in `AEOLUS_INFRA_ENABLE`: for a field with a diffusivity of its own, beside those of others,
# whose marks and second launch it shares; for fields that have one matrix with their fall, too, which divide like the solve that this replaces; and
# sweeps that ask once a column, and not at every level, what `Oceananigans.Solvers.AsksOnceAColumn` leaves out.
takes_groups_of_one() = switched_on("F213")
takes_groups_with_one_matrix() = false      # (`F214`. Off whatever the variable says: on an H100 the solves of a step took 1.1 and 0.7 ms more with it)
asks_once_a_column() = switched_on("F209")

# Fields with the same key, which isn't `nothing`, have the same system but for its advection
common_sweep_key(implicit_closure, implicit_closure_fields, field, tracer_index, advection, velocities, rhs = nothing) = nothing

function common_sweep_key(implicit_closure, implicit_closure_fields, field, tracer_index,
                          advection::DensityWeightedImplicitOperator{<:AdaptiveImplicitVerticalAdvection}, velocities::NamedTuple, rhs::RK3RHS)
    isnothing(implicit_closure) && return nothing      # (all entries would be such zeros)
    location(field) === (Center, Center, Center) && !needs_implicit_solver(field.boundary_conditions) || return nothing
    same_memory(field, rhs.u⁰) && return nothing
    # (`solve_columns_locally!` can't solve these. Each is solved in its own way then, and that is known here, before anything is marked)
    may_read_solution(implicit_closure) && return nothing
    eltype(field) === eltype(field.grid) || return nothing
    # (the fields and right-hand sides may have different types: the sweep takes each array with its own layout)
    return (implicit_closure_operator_key(implicit_closure, implicit_closure_fields, tracer_index), advection.density)
end

without_advection((field, tracer_index, advection, velocities, rhs), scheme = nothing) =
    (field, tracer_index, DensityWeightedImplicitOperator(scheme, advection.density), velocities, rhs)

@inline function advection_may_be_implicit(i, j, k, grid, ws, time_discretizations)
    Δz⁻¹ = previous_Δz⁻¹ᶜᶜᶠ(i, j, k, grid)      # the spacing that the implicit velocity is computed with
    return map((w, td) -> exceeds_explicit_limit(@inbounds(w[i, j, k]), Δz⁻¹, td), ws, time_discretizations)
end

# The same answers for fields that share the wind `w` and fall in it with speeds of their own. Where a bound for the speeds of the whole
# line of 32 cells is small enough, none is loaded: |w + wˢ| is at most |w| plus the bound, also after rounding.
@inline function advection_may_be_implicit(i, j, k, grid, w, speeds, time_discretizations, falls::FastestFalls, numbers)
    Δz⁻¹ = previous_Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    wᵢ = @inbounds w[i, j, k]
    word = fastest_fall(falls, i, j, k)
    return map((wˢ, td, n) -> fall_exceeds_explicit_limit(i, j, k, wᵢ, wˢ, Δz⁻¹, td, word, n), speeds, time_discretizations, numbers)
end

# Fields with the same limit, all of whose speeds have a bound: one test for the largest of these bounds answers for all of them
@inline function advection_may_be_implicit(i, j, k, grid, w, speeds, time_discretization::AdaptiveVerticallyImplicitDiscretization, falls::FastestFalls, numbers)
    wᵢ = @inbounds w[i, j, k]
    word = fastest_fall(falls, i, j, k)
    fastest = line_bound(word, known_numbers(numbers...), typeof(wᵢ))
    exceeds_explicit_limit(abs(wᵢ) + fastest, previous_Δz⁻¹ᶜᶜᶠ(i, j, k, grid), time_discretization) || return map(_ -> false, speeds)
    return advection_may_be_implicit(i, j, k, grid, w, speeds, map(_ -> time_discretization, speeds), falls, numbers)
end

@inline known_numbers() = ()
@inline known_numbers(::Nothing, rest...) = known_numbers(rest...)
@inline known_numbers(n, rest...) = (n, known_numbers(rest...)...)

same_explicit_limit(a, b) = a === b
same_explicit_limit(a::TD, b::TD) where TD <: AdaptiveVerticallyImplicitDiscretization = a.cfl == b.cfl && a.Δt[] == b.Δt[]

@inline fall_exceeds_explicit_limit(i, j, k, w, ::Nothing, Δz⁻¹, td, word, ::Nothing) = exceeds_explicit_limit(w, Δz⁻¹, td)
@inline fall_exceeds_explicit_limit(i, j, k, w, wˢ, Δz⁻¹, td, word, ::Nothing) = exceeds_explicit_limit(w + @inbounds(wˢ[i, j, k]), Δz⁻¹, td)
@inline fall_exceeds_explicit_limit(i, j, k, w, wˢ, Δz⁻¹, td, word, n::Val) =
    exceeds_explicit_limit(abs(w) + line_bound(word, n, typeof(w)), Δz⁻¹, td) && fall_exceeds_explicit_limit(i, j, k, w, wˢ, Δz⁻¹, td, word, nothing)

wind_and_fall(w) = (w, nothing)
wind_and_fall(w::OutflowEnabledVelocity) = wind_and_fall(w.velocity)
wind_and_fall(w::SumOfArrays{2}) = w.arrays

# With which number a `FastestFalls` knows a fall speed
number_of_fall(wˢ, known_speeds) = (n = findfirst(speed -> speed === wˢ, known_speeds); isnothing(n) ? nothing : Val(n))

# What `advection_may_be_implicit` is asked with
question_of_marks(::Nothing, ws, time_discretizations) = (ws, time_discretizations)

function question_of_marks((falls, known_speeds), ws, time_discretizations)
    winds, speeds = map(first ∘ wind_and_fall, ws), map(last ∘ wind_and_fall, ws)
    numbers = map(wˢ -> number_of_fall(wˢ, known_speeds), speeds)
    # (too careful a rule costs time and no bits, so nothing else would show it)
    one_wind = all(w -> w === first(winds), winds)
    @debug "Marks from the fastest falls" one_wind falling = count(!isnothing, speeds) bounded = count(!isnothing, numbers) same_limit = all(td -> same_explicit_limit(td, first(time_discretizations)), time_discretizations)
    one_wind || return (ws, time_discretizations)
    td = first(time_discretizations)
    one_test = any(!isnothing, numbers) && all(map((wˢ, n) -> isnothing(wˢ) || !isnothing(n), speeds, numbers)) &&
               all(other -> same_explicit_limit(td, other), time_discretizations)
    return (first(winds), speeds, one_test ? td : time_discretizations, falls, numbers)
end

# The solver's own scratch in global memory has room for the marks, a level for each field of all groups: it is free while the sweeps
# have theirs in local memory. `MASKS` has one mask for each group of fields that have the same matrix without advection, and `ONE_MATRIX` for those
# that have it with advection, too.
@noinline function solve_common_sweeps!(needed::Tuple, ::Val{MASKS}, ::Val{ONE_MATRIX}, implicit_solver, marks, shared, falls) where {MASKS, ONE_MATRIX}
    (; grid, parameters) = implicit_solver
    all_masks = (MASKS..., ONE_MATRIX...)
    groups = ntuple(n -> select_by_mask(needed, Val(all_masks[n])), Val(length(all_masks)))
    requests = foldl((a, b) -> (a..., b...), groups)
    columns = map(request -> implicit_step_column(request...), requests)
    time_discretizations = map(column -> time_discretization(vertical_scheme(column.advection.scheme)), columns)
    question = question_of_marks(falls, map(column -> column.w, columns), time_discretizations)
    mark_columns!(marks, grid, Val(length(requests)), advection_may_be_implicit, question...)

    asks = asks_once_a_column() ? AsksOnceAColumn() : nothing
    starts = (0, accumulate(+, map(length, groups))...)
    marks_of(n) = starts[n] == 0 ? marks : view(marks, :, :, (starts[n] + 1):starts[n + 1])
    division(n) = n ≤ length(MASKS) ? (;) : tridiagonal_division
    solutions(group) = (map(request_field_data, group),)
    systems(group, request) = (DensityWeightedColumns(map(request_rhs, group), parameters, implicit_step_arguments(shared, implicit_step_column(request...), nothing)),)
    foreach(eachindex(groups), groups) do n, group
        new_marks = isnothing(asks) ? (; marks_of_zeros = marks_of(n)) : (; marks_of_doubts = marks_of(n))
        solve_columns_locally!(solutions(group), systems(group, without_advection(first(group), asks)), grid; hints = division(n), new_marks...) ||
            error("One sweep for $(length(group)) fields isn't possible in local memory, and `common_sweep_key` should have said so")
    end

    # Where advection may be implicit, or the sweep was in doubt, everything once more with its own matrix
    alone = foldl((a, b) -> (a..., b...), groups[1:length(MASKS)]; init = ())
    if !isempty(alone)
        ϕ = map(request_field_data, alone)
        batch = ColumnBatch(ϕ, map(request_rhs, alone), parameters, implicit_step_arguments, shared, columns[1:length(alone)])
        solve_columns_locally!(ϕ, batch, grid; marks) ||
            error("The marked columns of $(length(alone)) fields aren't solved: their own systems can't be solved in local memory")
    end
    for n in (length(MASKS) + 1):length(groups)
        solve_columns_locally!(solutions(groups[n]), systems(groups[n], first(groups[n])), grid; hints = tridiagonal_division, marks = marks_of(n)) ||
            error("The marked columns of $(length(groups[n])) fields aren't solved: their common system can't be solved in local memory")
    end
    return nothing
end

@noinline function warn_that_one_field_is_alone(keys, fields)
    count(!isnothing, keys) > 1 || return nothing
    @warn "Tracers that differ only in their fall are NOT solved with one sweep: of $fields fields, one is alone in its batch, " *
          "and it would get other last digits. Add or remove a field, or solve it with others." maxlog = 1
    return nothing
end

sweeps_in_local_memory(implicit_solver, fields) = false
sweeps_in_local_memory(solver::DensityWeightedImplicitSolver, fields) =
    !(solver.grid isa ZFlatGrid) && size(solver.grid, 3) >= max(2, fields) && !isnothing(column_scratch_width(architecture(solver.grid), solver.grid, 1 + fields))

# The fields that no common sweep took, also one alone, divide like a batch and not like `solve_implicit_request_group!`
@noinline function solve_mask_in_batches!(needed::Tuple, ::Val{MASK}, ::Val{B}, implicit_solver, scratch, shared) where {MASK, B}
    return solve_in_batches!(select_by_mask(needed, Val(MASK)), Val(B), implicit_solver, scratch, shared)
end

@inline solve_in_batches!(::Tuple{}, ::Val, implicit_solver, scratch, shared) = nothing

@inline function solve_in_batches!(requests::Tuple, ::Val{B}, implicit_solver, scratch, shared) where B
    batch, rest = split_tuple(requests, Val(B))
    columns = map(request -> implicit_step_column(request...), batch)
    solve_tridiagonal_columns_in_place!(map(request_field_data, batch), implicit_solver, scratch, implicit_step_arguments, shared, columns,
                                        map(request_rhs, batch))
    return solve_in_batches!(rest, Val(B), implicit_solver, scratch, shared)
end

# Solve groups of the fields in `singles` with one sweep each, and return the mask of those that are left. A field that is alone gets one
# only if there are marks for others. The groups in `one_matrix` have one matrix with their transport, too.
@generated function dispatch_common_sweeps!(needed::Tuple, keys::Tuple, singles::UInt64, one_matrix::Tuple, ::Val{B}, implicit_solver, scratch, shared, falls) where B
    M = fieldcount(keys)
    stmts = Any[:(left = singles)]
    groups = [Symbol(:group, i) for i in 1:M]
    append!(stmts, :($group = UInt64(0)) for group in groups)
    for i in 1:M
        keys.parameters[i] === Nothing && continue
        bit = UInt64(1) << (i - 1)
        matches = [:(getfield(keys, $j) === key && (group |= left & $(UInt64(1) << (j - 1))))
                   for j in (i + 1):M if keys.parameters[j] === keys.parameters[i]]
        push!(stmts, quote
            if (left & $bit) != 0
                key = getfield(keys, $i)
                group = $bit
                $(matches...)
                while count_ones(group) > $B
                    group &= ~(UInt64(1) << (63 - leading_zeros(group)))
                end
                if count_ones(group) > 1 ? sweeps_in_local_memory(implicit_solver, count_ones(group)) : takes_groups_of_one()
                    $(groups[i]) = group
                    left &= ~group
                end
            end
        end)
    end
    return quote
        $(stmts...)
        masks = shared_and_single_groups(($(groups...),), !isempty(one_matrix))
        isempty(masks) && isempty(one_matrix) && return singles
        solve_common_sweeps!(needed, Val(masks), Val(one_matrix), implicit_solver, first(scratch), shared, falls)
        return singles & ~reduce(|, masks; init = UInt64(0))
    end
end

function shared_and_single_groups(masks, others_have_marks)
    shared, single = filter(mask -> count_ones(mask) > 1, masks), filter(mask -> count_ones(mask) == 1, masks)
    return isempty(shared) && !others_have_marks ? () : (shared..., single...)
end

function dispatch_singles_one_by_one!(needed::Tuple, mask::UInt64, implicit_solver, shared)
    rem = mask
    while rem != 0
        b = rem & -rem
        rem &= rem - 1
        solve_single_mask!(needed, Val(b), implicit_solver, shared)
    end
    return nothing
end

@inline solve_single_tuples!(::Tuple{}, ::Val, implicit_solver, scratch, shared) = nothing

@inline function solve_single_tuples!(singles::Tuple, ::Val{B}, implicit_solver, scratch, shared) where B
    batch, rest = split_tuple(singles, Val(B))
    if length(batch) == 1
        request = first(batch)
        solve_implicit_request_group!(request_field_data(request), request_rhs(request), request, implicit_solver, shared)
    else
        fields = map(request_field_data, batch)
        rhss = map(request_rhs, batch)
        columns = map(request -> implicit_step_column(request...), batch)
        solve_tridiagonal_columns_in_place!(fields, implicit_solver, scratch, implicit_step_arguments, shared, columns, rhss)
    end
    return solve_single_tuples!(rest, Val(B), implicit_solver, scratch, shared)
end

@noinline function dispatch_singles_by_mask!(needed::Tuple, ::Val{MASK}, ::Val{B},
                                             implicit_solver, scratch, shared) where {MASK, B}
    singles = select_by_mask(needed, Val(MASK))
    solve_single_tuples!(singles, Val(B), implicit_solver, scratch, shared)
    return nothing
end

@inline function dispatch_singles!(needed::Tuple, singles_mask::UInt64, ::Val{B},
                                   implicit_solver, scratch, shared) where B
    all_mask = ~UInt64(0) >> (64 - length(needed))
    if singles_mask == all_mask
        solve_single_tuples!(needed, Val(B), implicit_solver, scratch, shared)
    elseif count_ones(singles_mask) == 1
        dispatch_singles_one_by_one!(needed, singles_mask, implicit_solver, shared)
    else
        dispatch_singles_by_mask!(needed, Val(singles_mask), Val(B), implicit_solver, scratch, shared)
    end
    return nothing
end

# Requests are grouped into shared-operator solves of up to `shared_column_solve_batch_size` fields,
# using a bitmask over chunks of at most `implicit_request_chunk_size` requests (a multiple of
# `shared_column_solve_batch_size`) to keep tuple specialization bounded even for large request tuples.
const implicit_request_chunk_size = 3 * shared_column_solve_batch_size

function dispatch_implicit_requests!(needed::Tuple, implicit_solver::BatchedTridiagonalSolver, scratch,
                                     implicit_closure, implicit_closure_fields, shared, falls = nothing)
    isempty(needed) && return nothing

    op_keys = map(needed) do request
        return (implicit_operator_key(implicit_closure, implicit_closure_fields, request...),
                typeof(request_field_data(request)),
                typeof(request_rhs(request)))
    end
    batch_size = min(column_solve_batch_size, length(scratch))
    # (each field has a level of the scratch for its marks)
    shares_sweeps = shares_sweep_without_advection() && batch_size == 3 && length(needed) ≤ size(implicit_solver.grid, 3)
    keys = map(request -> shares_sweeps ? common_sweep_key(implicit_closure, implicit_closure_fields, request...) : nothing, needed)
    waits(mask) = shares_sweeps && takes_groups_with_one_matrix() && sweeps_in_local_memory(implicit_solver, count_ones(mask)) &&
                  all(n -> isodd(mask >> (n - 1)) ? !isnothing(keys[n]) : true, 1:length(keys))
    singles_mask, one_matrix = dispatch_shared_groups!(needed, op_keys, Val(shared_column_solve_batch_size), implicit_solver, shared, waits)
    singles_mask == 0 && isempty(one_matrix) && return nothing

    if shares_sweeps
        one_is_alone = count_ones(singles_mask) % 3 == 1
        one_is_alone && warn_that_one_field_is_alone(keys, count_ones(singles_mask))
        candidates = one_is_alone ? UInt64(0) : singles_mask
        left = dispatch_common_sweeps!(needed, keys, candidates, one_matrix, Val(shared_column_solve_batch_size), implicit_solver, scratch, shared, falls) | (singles_mask & ~candidates)
        # A rule that is too careful costs time and no bits, so nothing else would show that it left a field out
        @debug "One sweep without implicit advection" together = count_ones(singles_mask & ~left) own_solves = count_ones(left) without_a_key = count(isnothing, keys)
        if left != singles_mask || left == 0
            left == 0 || solve_mask_in_batches!(needed, Val(left), Val(3), implicit_solver, scratch, shared)
            return nothing
        end
    end

    if batch_size <= 1 || size(implicit_solver.grid, 3) < 2
        dispatch_singles_one_by_one!(needed, singles_mask, implicit_solver, shared)
    elseif batch_size == 2
        dispatch_singles!(needed, singles_mask, Val(2), implicit_solver, scratch, shared)
    else
        dispatch_singles!(needed, singles_mask, Val(3), implicit_solver, scratch, shared)
    end

    return nothing
end

# `Oceananigans.TimeSteppers.implicit_step!` for several fields per column thread; a request is
# `(field, tracer_index, advection, velocities)` (in place) or
# `(field, tracer_index, advection, velocities, rhs)` with a separate/lazy right-hand side.
# Requests sharing the same vertical tridiagonal operator, field-data type, and RHS type are
# grouped and factored once into `implicit_solver.t`. Invariants: no field's coefficients may
# depend on another field of `requests`, and `Δt` must be in the grid's float type
# (`kernel_time_step`) since it enters every coefficient of the sweep. `falls`: see `bounds_of_falls`.
function implicit_steps_in_place!(requests::Tuple, implicit_solver::BatchedTridiagonalSolver, scratch,
                                  closure, closure_fields, clock, model_fields, Δt, density, falls = nothing)
    if length(requests) > implicit_request_chunk_size
        head, tail = split_tuple(requests, Val(implicit_request_chunk_size))
        implicit_steps_in_place!(head, implicit_solver, scratch, closure, closure_fields, clock, model_fields, Δt, density, falls)
        return implicit_steps_in_place!(tail, implicit_solver, scratch, closure, closure_fields, clock, model_fields, Δt, density, falls)
    end

    implicit_closure, implicit_closure_fields = implicit_step_closures(closure, closure_fields)
    needed = filter_implicit_requests(implicit_closure, requests)
    isempty(needed) && return nothing

    shared = (; closure = implicit_closure, closure_fields = implicit_closure_fields,
                Δt, clock, model_fields, density)
    return dispatch_implicit_requests!(needed, implicit_solver, scratch, implicit_closure, implicit_closure_fields, shared, falls)
end

function implicit_steps_in_place!(requests::AbstractVector, implicit_solver::BatchedTridiagonalSolver, scratch,
                                  closure, closure_fields, clock, model_fields, Δt, density, falls = nothing)
    return implicit_steps_in_place!(Tuple(requests), implicit_solver, scratch,
                                    closure, closure_fields, clock, model_fields, Δt, density, falls)
end

implicit_steps_in_place!(requests, ::Nothing, args...) = nothing

function needs_implicit_step(implicit_closure, field, tracer_index, advection, velocities, rhs = nothing)
    return !isnothing(implicit_closure) || needs_implicit_solver(advection) || needs_implicit_solver(field.boundary_conditions)
end

# What the coefficients of one field's implicit step take beyond the arguments common to a batch.
function implicit_step_column(field, tracer_index, advection, velocities, rhs = nothing)
    LX, LY, LZ = location(field)
    bcs = field.boundary_conditions
    w = isnothing(velocities) ? nothing : velocities.w
    return (; tracer_index, ℓx = LX(), ℓy = LY(), ℓz = LZ(), advection, w,
              top = bcs.top, bottom = bcs.bottom, immersed = bcs.immersed)
end

# The coefficient arguments `implicit_step!` passes to `solve!` (see `implicit_step_solver_arguments`),
# from the arguments common to a batch and those of one field.
@inline implicit_step_arguments(shared, column, ϕ) =
    (shared.closure, shared.closure_fields, column.tracer_index, column.ℓx, column.ℓy, column.ℓz,
     shared.Δt, shared.clock, shared.model_fields, column.advection, column.w, shared.density,
     column.top, column.bottom, column.immersed, ϕ, nothing)

# Scratch for the post-loop column sweeps: the implicit solver's own array plus the stored
# factorization of the loop's (ρw)′ solver, free once the loop has run and recomputed before the
# next one (`factor_vertical_solver!`).
function implicit_step_scratch(substepper, implicit_solver)
    solver = substepper.vertical_solver
    return (implicit_solver.t, solver.factors.β, solver.t, solver.factors.a)
end

# The implicit (ρw)′ column system depends only on θᴸ, Cᴸ, δτᵐ⁺, the vertical damping, the
# sponge and the dry-air mass fraction qᵈ, all fixed over a stage's substeps (qᵈ is cached by
# `update_state!`), so it is factored once per stage and each substep only substitutes.
function factor_vertical_solver!(substepper, grid, dynamics, thermodynamic_constants, δτᵐ⁺)
    FT = eltype(grid)
    g = convert(FT, thermodynamic_constants.gravitational_acceleration)
    ω = FT(substepper.forward_weight)
    dᵐ⁺, _ = implicit_damping_factors(substepper.damping, ω, grid, FT)
    args = (substepper.linearization_potential_temperature,
            substepper.linearization_pressure_coefficient, g, δτᵐ⁺, dᵐ⁺,
            substepper.sponge, dynamics)
    compute_factorization!(substepper.vertical_solver, args...)
    return nothing
end

# Substep `n` of the stage, of size `stage.Δτ`. `stage` holds the loop-invariant quantities of the outer
# stage (Δτ, the Crank–Nicolson weights δτᵐ⁺ and δτˢ⁻, the slow thermodynamic tendency Gˢρᵡ, the
# state U⁰ the stage starts from, the forcing interval it ends at); everything is passed explicitly so
# Reactant can trace the calling loop with no captured state.
function acoustic_substep!(model, substepper, stage, advection, n)
    grid = model.grid
    constants = model.thermodynamic_constants
    # The interval the horizontal momentum takes in this substep (`SymmetricSubsteps` halve the
    # first), read off the time stepper before the regional view below leaves it out
    Δτᵐ = momentum_substep(horizontal_substep_form(model.timestepper), stage.Δτ, n)
    model = regional_substep_view(model)
    substepper = after_substeps(n - 1, substepper, stage)

    # Step A: explicit horizontal forward of (ρu)′, (ρv)′, after the divergence damping of the
    # substep before when that is fused into this step.
    first_substep = (n == 1)
    start = first_substep === true ? get(stage, :start, nothing) : nothing
    damping = isnothing(start) ? fused_divergence_damping(substepper.damping) : NoDivergenceDamping()
    before_step = starting_momentum(before_horizontal_step(n, substepper, stage), model, stage, start)
    !isnothing(start) && steps_with_start(stage) ||
        @apply_regionally explicit_horizontal_step!(damping, zero_perturbations(before_step, start, :u, :v), model, stage.Δτ, Δτᵐ)
    substepper = after_horizontal_step(n, substepper, stage)

    # Distributed and multi-region exchanges only (`fill_substep_halos!`), here and below: the kernels
    # read no other halos.
    fill_substep_halos!((substepper.momentum_perturbation.u, substepper.momentum_perturbation.v), model)

    # Impenetrability on the wall-normal momentum perturbations, before the
    # predictor takes their horizontal divergence (mass conservation).
    @apply_regionally enforce_wall_impenetrability!(substepper, model)

    # (old (ρθ)′ is stashed into ρθ′ˢ⁻ inside `_build_predictors!`; its halos are filled with
    # those of the new (ρθ)′ after Step D, before the damping that reads them.)

    marches(stage) && return launch_march!(substepper, model, stage, start, n)

    # Step B: the predictors ρ′★, ρθ′★ (and pre-damping `avg.{u,v}` accumulation), with the
    # implicit half of the thermodynamic perturbation's vertical advection applied to ρθ′★.
    @apply_regionally launch_acoustic_predictors!(zero_perturbations(substepper, start, :w), model, stage,
                                                  advection, first_substep)
    fill_predictor_halos!(model.dynamics, substepper.density_potential_temperature_predictor, model)

    # Steps C and D: the implicit (ρw)′ column solve and the recovery of ρ′, (ρθ)′ (and `avg.w`).
    # (It reads the old (ρw)′ from memory in any case, where it keeps half-done values, too.)
    @apply_regionally launch_acoustic_column_solve!(zero_perturbations(substepper, start), model, stage, first_substep)
    substepper = after_substeps(1, substepper, stage)

    # Per-substep open-boundary enforcement (issue #738): relax the outermost
    # open-boundary cell of ρ′, (ρθ)′ toward the prescribed wall value, before
    # the halo fill, so the boundary cell tracks the prescribed inflow state.
    apply_open_boundary_relaxation!(substepper, model, stage, n)

    # ρ′ takes no fill: nothing in the loop reads its halos (see `initialize_stage_perturbations!`).
    fill_substep_halos!(post_recovery_halo_fields(substepper.damping, substepper), model)

    # Step E: optional Klemp 2018 post-substep damping (no-op for
    # `NoDivergenceDamping`). It writes (ρu)′, (ρv)′, including the south/west wall face, after
    # this substep's last reader of them: the next substep's explicit step adds to them and then
    # fills their halos and enforces impenetrability, and the last substep's are finished by
    # `finish_horizontal_momentum_perturbations!`.
    apply_divergence_damping!(separate_divergence_damping(substepper.damping), substepper, grid, stage.Δτ, constants)
    return nothing
end

# The parts of `model` that the regional substep launches read. Passing these instead of the
# model keeps `getregion` from rebuilding the whole model per region on every substep, which
# needs several MB of stack on a `YinYangGrid`.
regional_substep_view(model) =
    (; grid = model.grid, dynamics = model.dynamics, formulation = model.formulation,
       thermodynamic_constants = model.thermodynamic_constants, momentum = model.momentum,
       timestepper = (; Gⁿ = model.timestepper.Gⁿ))

# Step B on one region: column predictors and, when active, implicit vertical advection.
function launch_acoustic_predictors!(substepper, model, stage, advection, first_substep = false)
    grid = model.grid
    arch = architecture(grid)
    Gⁿ = model.timestepper.Gⁿ
    (; Δτ, δτˢ⁻, Gˢρᵡ) = stage

    launch!(arch, grid, :xyz, _build_predictors!,
            substepper.density_predictor,
            substepper.density_potential_temperature_predictor,
            stashed_perturbation(substepper, stage),
            substepper.time_averaged_velocities.u,
            substepper.time_averaged_velocities.v,
            substepper.density_perturbation,
            substepper.density_potential_temperature_perturbation,
            substepper.momentum_perturbation.w,
            substepper.momentum_perturbation.u, substepper.momentum_perturbation.v,
            grid, nothing, Δτ, δτˢ⁻,
            Gⁿ.ρᵈ, Gˢρᵡ, substepper.thermodynamic_tendency_factor,
            substepper.linearization_potential_temperature,
            first_substep)

    return nothing
end

function launch_acoustic_predictors!(substepper, model, stage,
                                     advection::AdaptiveImplicitVerticalAdvection, first_substep = false)
    launch!(architecture(model.grid), model.grid, :xy, _build_and_solve_implicit_advection_predictors!,
            implicit_predictor_arguments(substepper, model, stage, first_substep)...)
    return nothing
end

function implicit_predictor_arguments(substepper, model, stage, first_substep, ρ′ = substepper.density_perturbation)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    (; Δτ, δτˢ⁻, Gˢρᵡ) = stage
    solver = substepper.implicit_advection_solver

    return (substepper.density_predictor,
            substepper.density_potential_temperature_predictor,
            stashed_perturbation(substepper, stage),
            substepper.time_averaged_velocities.u,
            substepper.time_averaged_velocities.v,
            ρ′,
            substepper.density_potential_temperature_perturbation,
            substepper.momentum_perturbation.w,
            substepper.momentum_perturbation.u, substepper.momentum_perturbation.v,
            solver.factors.a, solver.factors.β, solver.t, solver.factors.identity,
            grid, Δτ, δτˢ⁻,
            Gⁿ.ρᵈ, Gˢρᵡ, substepper.thermodynamic_tendency_factor,
            substepper.linearization_potential_temperature,
            first_substep)
end

# Steps C and D on one region: on height-coordinate grids the forward sweep is strictly
# column-local, so Step C and Step D fuse into one `:xy` column sweep; terrain grids read
# neighboring columns of `ρθ′` in Step C and dispatch to separate kernels.
function launch_acoustic_column_solve!(substepper, model, stage, first_substep = false)
    return launch_acoustic_column_solve!(model.dynamics, substepper, model, stage, first_substep)
end

function launch_acoustic_column_solve!(dynamics, substepper, model, stage, first_substep)
    launch!(architecture(model.grid), model.grid, :xy, _solve_vertical_momentum_and_recover!, column_solve_arguments(dynamics, substepper, model, stage, first_substep)...)
    return nothing
end

function column_solve_arguments(dynamics, substepper, model, stage, first_substep)
    grid = model.grid
    FT = eltype(grid)
    g = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    ω = FT(substepper.forward_weight)
    (; Δτ, δτᵐ⁺, δτˢ⁻) = stage

    _, dˢ⁻ = implicit_damping_factors(substepper.damping, ω, grid, FT)

    solver = substepper.vertical_solver
    return (substepper.density_perturbation,
            substepper.density_potential_temperature_perturbation,
            next_perturbation(substepper, stage),
            substepper.momentum_perturbation.w,
            substepper.time_averaged_velocities.w,
            substepper.density_predictor,
            substepper.density_potential_temperature_predictor,
            solver.factors.a, solver.factors.β, solver.t,
            grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
            substepper.linearization_potential_temperature,
            substepper.linearization_pressure_coefficient,
            g, dˢ⁻, substepper.vertical_momentum_tendency_factor,
            substepper.slow_vertical_momentum_tendency,
            substepper.sponge,
            first_substep)
end

fill_vertical_halos!(field, args...) = fill_bottom_and_top_halo!(field, args...)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Execute the linearized acoustic substep loop of one stage of the outer scheme, over the
interval `β_stage * Δt` and starting from the state `Uᴸ`. Number and size of substeps in this
stage depend on `substepper.substep_distribution`. `advection` is the advection scheme of the
thermodynamic density. The recovery of the full state from the stage-entry state and
the accumulated perturbations is rounded with the round-off treatment `rounding`.
"""
function acoustic_rk3_substep_loop!(model::AtmosphereModel, substepper, Δt, β_stage, Uᴸ, advection, rounding;
                                    refresh_velocities_and_halos = true,
                                    stage_end_momentum = model.momentum,
                                    solves_compute_velocities = false,
                                    no_rewind = Val(false),
                                    implicit_advection_base = nothing,
                                    linearize = Val(false),
                                    begun = Val(false),
                                    takes_over = Val(false))
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)
    constants = model.thermodynamic_constants

    # Substep count Nτ and size Δτ for this stage, which covers β·Δt (β = dᵢ of the outer tableau;
    # 1/3, 1/2, 1 under WS-RK3). The distribution decides how to split: ProportionalSubsteps fits
    # ⌈β·N⌉ substeps to each stage's interval; ConstantSubstepSize/MonolithicFirstStage share Δτ ≈ Δt/N.
    Δt_FT = kernel_time_step(arch, grid, Δt)
    Nτ, Δτ = stage_substep_count_and_size(substepper.substep_distribution, β_stage, Δt_FT,
                                          substepper.minimum_horizontal_spacing, constants,
                                          substepper.acoustic_cfl, substepper.substeps)

    # CN time-step weights for this substep. δτᵐ⁺ = ω·Δτ is the
    # new-side weight (used by the matrix and the post-solve);
    # δτˢ⁻ = (1−ω)·Δτ is the old-side weight (used by the
    # predictor's old-flux contribution and the old part of the
    # vertical RHS). See `docs/src/compressible_dynamics.md`.
    ω = FT(substepper.forward_weight) # CN weight on the new side
    δτᵐ⁺ = ω * Δτ
    δτˢ⁻ = (1 - ω) * Δτ

    at_once = ends_in_one_launch(substepper, model)
    averages = substepper.time_averaged_velocities
    substepper = at_once ? accumulating_in(substepper, model.velocities) : substepper

    # Build the slow vertical-momentum tendency Gˢρw at z-faces:
    #   Gˢρw = Gⁿρw − ∂z(pᴸ − pᵣ) − g (ρᴸ − ρᵣ)        (with reference state)
    #   Gˢρw = Gⁿρw − ∂z pᴸ − g ρᴸ                     (no reference state)
    # which the per-substep linearized acoustic forces add to.
    # Where the stage starts in one launch, this is a part of it, and so is what `update_state!` has left to a stage: always to one after
    # the first, and to the first one if it `takes_over` from the last step.
    # (A stage that has begun doesn't ask again whether it may: `Gⁿ.ρw` holds the rewind now.)
    before = begun === Val(true) ? (transport_density_tendency_launch(substepper, model, averages),) :
             !starts_in_one_launch(substepper, model) ? () :
             no_rewind === Val(true) && takes_over !== Val(true) ? (slow_vertical_momentum_tendency_launch(substepper, model, Δτ),) :
             (transport_density_tendency_launch(substepper, model, averages), slow_vertical_forcing_launches(substepper, model, Δτ)...)
    isempty(before) && @apply_regionally assemble_slow_vertical_momentum_tendency!(substepper, model, β_stage, Δτ)
    start_residual = start_state_residual(model.timestepper, model)
    start = known_start(model, start_residual, no_rewind)
    beside = Val(sums_beside(start, substepper.damping, at_once))
    stepped = steps_with_start(start, before)
    if stepped
        Δτᵐ = momentum_substep(horizontal_substep_form(model.timestepper), Δτ, 1)
        before = with_first_horizontal_step(before, substepper, model, (; start, sums_beside = beside), Δτᵐ)
    end

    # Initialize perturbations with the SK08 rewind term so the substep
    # effectively starts from U(t) = Uᴸ (the outer-step-start state). The slow thermodynamic
    # tendency ramps over `forcing_interval` in the stage.
    forcing_interval = Nτ * Δτ * substepper.thermodynamic_tendency_factor
    initialize_stage_perturbations!(substepper, model, Uᴸ, forcing_interval, start_residual;
                                    no_rewind, implicit_advection_base, linearize, start, before, begun)

    Gˢρᵡ = substepper.scaled_thermodynamic_tendency
    stage = (; Nτ, Δτ, δτᵐ⁺, δτˢ⁻, Gˢρᵡ, U⁰ = Uᴸ, forcing_interval, at_once, start, takes_turns = Val(takes_turns(start)),
             sums_beside = beside, steps_with_start = Val(stepped), marches = Val(marches(model, substepper, advection, start)),
             starts_from_difference = Val(starts_from_difference(start, start_residual, Uᴸ, substepper.momentum_perturbation)))
    # The column solvers are per region, and so are their factorizations
    @apply_regionally factor_implicit_advection!(model, substepper, advection, Δτ)
    marches(stage) || @apply_regionally factor_vertical_solver!(substepper, grid, model.dynamics, constants, δτᵐ⁺)
    acoustic_substep_loop!(Nτ, model, substepper, stage, advection)
    substepper = before_stage_end(after_substeps(Nτ, substepper, stage), stage, model.timestepper.Gⁿ)

    # Stage-end: convert the accumulated momentum perturbations into a
    # time-averaged velocity field. Read by `update_state!` through
    # `transport_velocities(model)` for moisture/tracer tendencies.
    # Done BEFORE `_recover_full_state!` so we read the stage-entry
    # `model.momentum.*` (substep loop hasn't touched it) and stage-entry
    # `model.dynamics.dry_density` as the Uᴸ_stage reference.
    if !at_once
        remove_moisture_content!(substepper, model, Uᴸ, Δτ)
        finalize_time_averaged_velocity!(substepper, model, Nτ, Uᴸ)
    end

    # Stage-end: recover the full prognostic state in-place. `model.dynamics.dry_density`,
    # `ρᵡ`, and `model.momentum.*` are still the stage-entry Uᴸ values here
    # (the substep loop only touched substepper.* perturbation fields). The
    # recovery kernel reads them as Uᴸ AND writes the full state back to the
    # same fields; per-thread read-before-write makes this aliasing safe
    # because all reads are local to the same grid point. In the first stage of a step the state still shares
    # its memory with the start state `U⁰`: it gets other memory here, and `U⁰` holds the old values.
    # The sums are rounded with `rounding`; field numbers from 0x8000 keep their keys apart from those of the scalar updates.
    ρᵡ = thermodynamic_density(model.formulation)
    key = rounding_key(rounding, model.clock.iteration, model.clock.stage, 0x8000)
    residual = recovered_state_residual(model.timestepper)
    # (what `cache_advecting_state!` shared keeps the memory of the start of the stage, and the recovered density gets another)
    ρᴸ = at_once ? substepper.density_cache : AtmosphereModels.holder_of_values(model.dynamics.dry_density, substepper.density_cache, Uᴸ.ρᵈ)
    ρᵡᴸ = AtmosphereModels.holder_of_values(ρᵡ, Uᴸ[AtmosphereModels.thermodynamic_density_name(model.formulation)])
    momentumᴸ = map(AtmosphereModels.holder_of_values, model.momentum, NamedTuple{keys(model.momentum)}(Uᴸ))
    foreach(prepare_cow_write!, (model.dynamics.dry_density, ρᵡ, model.momentum...))
    # The recovery stores the cells, and `ρw` has one more level, the lid: the implicit solve reads it before anybody fills halos
    momentumᴸ.ρw === model.momentum.ρw || launch!(arch, grid, lid_of(grid), _copy_cells!, model.momentum.ρw, momentumᴸ.ρw)
    recovery = (:xyz, _recover_full_state!,
                model.dynamics.dry_density, ρᵡ,
                stage_end_momentum,
                density_after(Nτ, substepper, stage),
                substepper.density_potential_temperature_perturbation,
                damped(substepper.momentum_perturbation.u),
                damped(substepper.momentum_perturbation.v),
                substepper.momentum_perturbation.w,
                ρᴸ,
                momentumᴸ.ρu, momentumᴸ.ρv, momentumᴸ.ρw,
                ρᵡᴸ,
                grid, model.dynamics, rounding, key, residual_fields(residual))
    at_once ? finish_stage_in_one_launch!(substepper, model, averages, stage, no_rewind, momentumᴸ, recovery) :
              @apply_regionally launch!(arch, grid, recovery...)
    fill_residual_halos!(residual, model)

    if refresh_velocities_and_halos
        # Thread clock + model fields so time-dependent Open BCs on the recovered
        # prognostic state dispatch correctly in `getbc` (see #717).
        fill_halo_regions!((model.dynamics.dry_density, ρᵡ), boundary_condition_args(model)...)
        fill_horizontal_velocity_halos!(model.momentum, boundary_condition_args(model)...)
        AtmosphereModels.compute_velocities!(model; fill_momentum = false, fill_density = false) # filled just above
    elseif !isnothing(model.timestepper.implicit_solver)
        # The solves read the levels above and below, and with the velocities also the cells beside them. Nobody writes this density until the
        # next stage, so all of it is filled here. Behind the scalars' solves, those would have to end before the one for the momenta can start
        fill_density_halos! = solves_compute_velocities ? fill_halo_regions! : fill_vertical_halos!
        fill_density_halos!(model.dynamics.dry_density, boundary_condition_args(model)...)
    end

    return nothing
end

#####
##### The end of a stage in one launch
#####
##### The last divergence damping, the removal of the moisture content, the average of the velocities and the recovery of
##### the state follow each other over the same cells, and read most arrays twice or more. As one launch they read each
##### once (`launch_together!`), if no cell reads what its neighbors overwrite. So the kernels find three things elsewhere,
##### in memory that nobody needs until the end of the stage:
#####
##### - the sums of the momentum perturbations are in `model.velocities`, which are diagnosed again after the stage, so
#####   that the averages can be stored while a neighbor reads the sums;
##### - the stage-entry density is read from `density_cache`, and `dry_density` is only stored;
##### - the rewind of (ρw)′ is kept in `Gⁿ.ρw`, which the stage has read, so that nobody reads a neighbor's ρw.
#####

# Not between regions or ranks, whose halos are exchanged in between, nor with walls at the sides or over terrain
function ends_in_one_launch(substepper, model)
    TX, TY, _ = topology(model.grid)
    return architecture(model.grid) isa Union{CPU, GPU} && !(model.grid isa MultiRegionGrids) &&
           TX <: Union{Periodic, Flat} && TY <: Union{Periodic, Flat} && has_fixed_heights(model) &&
           spends_tendencies(model.timestepper) && !isnothing(substepper.density_cache)
end

has_fixed_heights(model) = true

# Whether a stage starts in one launch, too: the slow tendency of the vertical momentum and the initial perturbations, which read the
# same state. In a stage behind another one they take over what else is computed from this state, and `update_state!` leaves it to
# them: the dry mass fraction and the transport density tendency. The first stage does so if the last step has left them.
# Listing `F129b` in the environment variable `AEOLUS_INFRA_DISABLE` turns it off.
starts_in_one_launch(substepper, model) =
    ends_in_one_launch(substepper, model) && builds_scalar_tendencies_before_loop(model.timestepper) && !switched_off("F129b")

builds_scalar_tendencies_before_loop(timestepper) = false

# The dry mass fraction, and the slow tendency of ρw, which reads it
slow_vertical_forcing_launches(substepper, model, Δτ) =
    (dry_mass_fraction_launch(:xyz, model.grid, model.dynamics.dry_mass_fraction..., model.dynamics.dry_density, model.dynamics.total_density),
     slow_vertical_momentum_tendency_launch(substepper, model, Δτ))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

What the start of a stage does for the vertical momentum alone, as launches in their order: the dry mass fraction, the slow tendency
of ρw, and the initial (ρw)′. A thread that computes the tendency of ρw holds most of what they read, and computes the rest. So a
time stepper that knows the start state `U⁰` of the next stage launches them behind that tendency (`begins_next_stage`), and the
stage is told that it has `begun`. `Δt` gives them the direction of time. The tendency of ρw is gone afterwards: `Gⁿ.ρw` holds the rewind.
(It has to be stored between its kernel and these, so don't name it `unread`: the slow tendency adds to the rounded number.)
"""
vertical_start_launches(substepper, model, U⁰, Δt) =
    (slow_vertical_forcing_launches(substepper, model, kernel_time_step(architecture(model.grid), model.grid, Δt))...,
     vertical_momentum_perturbation_launch(substepper, model, U⁰, nothing, nothing))

# Whether nothing reads the tendencies of a stage once its acoustic loop has begun
spends_tendencies(timestepper) = false

# The same substepper, which adds up the momentum perturbations in other fields
accumulating_in(substepper::AcousticSubstepper, fields) =
    AcousticSubstepper(map(name -> name === :time_averaged_velocities ? NamedTuple(fields) : getfield(substepper, name),
                           fieldnames(AcousticSubstepper))...)

stored_rewind(substepper, model) = ends_in_one_launch(substepper, model) ? model.timestepper.Gⁿ.ρw : nothing

# (`momentumᴸ` holds the momentum of the stage's start, which the recovery may overwrite in place)
function finish_stage_in_one_launch!(substepper, model, averages, stage, no_rewind, momentumᴸ, recovery)
    (; Nτ, Δτ) = stage
    grid = model.grid
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    ωˢ⁻ = 1 - substepper.forward_weight
    inv_Nτ = one(eltype(grid)) / Nτ
    rewind = no_rewind isa Val{true} ? ZeroField(eltype(grid)) : stored_rewind(substepper, model)
    (; momentum_perturbation, density_potential_temperature_perturbation) = substepper

    averaging(extent) = velocity_averaging(extent, averages, substepper.time_averaged_velocities, momentumᴸ, substepper.density_cache,
                                           momentum_perturbation.w, nothing, nothing, rewind, grid, model.dynamics, inv_Nτ, ωˢ⁻)

    launches = (moisture_content_removal(substepper, model, (ρu = nothing, ρv = nothing, ρw = rewind), Δτ), averaging(:xyz), recovery)

    damping = fused_divergence_damping(substepper.damping)
    damping isa ThermalDivergenceDamping && (launches = (thermal_divergence_damping(damping, substepper, grid, Δτ), launches...))

    # The next stage starts the perturbations anew, and the borrowed fields are computed again before anybody reads them.
    # (The terms of a sum are only read here. They needn't be named, and can't be: a sum has to stay a sum of arrays.)
    unread = sums_beside(stage) ? (written_beside(momentum_perturbation.u)..., written_beside(momentum_perturbation.v)...,
                                   density_potential_temperature_perturbation, stored_rewind(substepper, model)) :
                                  (momentum_perturbation.u, momentum_perturbation.v, density_potential_temperature_perturbation,
                                   substepper.time_averaged_velocities..., stored_rewind(substepper, model))

    # The scalars still read the average that their tendencies were built with, from a copy that may share this memory
    AtmosphereModels.prepare_cow_write!(averages.w)
    launch_together!(arch, grid, launches...; unread)

    # Without walls at the sides, only w has faces beyond the cells
    launch!(arch, grid, averaging(KernelParameters(1:Nx, 1:Ny, Nz+1:Nz+1))...)
    fill_horizontal_velocity_halos!(averages)
    return nothing
end

# C = -∇·(θᴸ (ρu)ᴸ), the part of the thermodynamic tendency that the acoustic loop integrates as fast.
# `prepare_acoustic_cache!` must have run for this stage.
function compute_linearized_thermodynamic_flux_divergence!(C, substepper::AcousticSubstepper, model)
    grid = model.grid
    launch!(architecture(grid), grid, :xyz, _linearized_thermodynamic_flux_divergence!,
            C, grid, model.dynamics, substepper.linearization_potential_temperature,
            substepper.fixed_composition_sensitivity,
            model.momentum.ρu, model.momentum.ρv, model.momentum.ρw)
    return nothing
end

# The cached θᴸ field holds θᴸ + Λᴴ (Section 3b); the thermodynamic density's own flux carries θᴸ,
# so the flux of Λᴴ, which is exactly zero without condensate, is taken off.
@kernel function _linearized_thermodynamic_flux_divergence!(C, grid, dynamics, θᴸ, Λᴴ, ρu, ρv, ρw)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
        ∇ʰ_θM = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, θᴸ, ρu) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, θᴸ, ρv))
        ∇ʰ_ΛM = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, Λᴴ, ρu) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, Λᴴ, ρv))
        ∇_ΛM = ∇ʰ_ΛM + ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, Λᴴ, dynamics, ρu, ρv, ρw)
        C[i, j, k] = - ∇ʰ_θM - ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, θᴸ, dynamics, ρu, ρv, ρw) + ∇_ΛM
    end
end

Oceananigans.prognostic_state(substepper::AcousticSubstepper) =
    (time_averaged_velocities = Oceananigans.prognostic_state(substepper.time_averaged_velocities),
     time_averaged_vertical_velocity_cache = Oceananigans.prognostic_state(substepper.time_averaged_vertical_velocity_cache),
     transport_density_tendency = Oceananigans.prognostic_state(substepper.transport_density_tendency))

function Oceananigans.restore_prognostic_state!(restored::AcousticSubstepper, from)
    Oceananigans.restore_prognostic_state!(restored.time_averaged_velocities, from.time_averaged_velocities)
    Oceananigans.restore_prognostic_state!(restored.time_averaged_vertical_velocity_cache,
                                           from.time_averaged_vertical_velocity_cache)
    # The pressure projection pairs the first stage's moisture tendencies with this divergence,
    # which `cache_transport_velocity!` only refreshes after a tendency build.
    hasproperty(from, :transport_density_tendency) &&
        Oceananigans.restore_prognostic_state!(restored.transport_density_tendency, from.transport_density_tendency)
    return restored
end

Oceananigans.restore_prognostic_state!(substepper::AcousticSubstepper, ::Nothing) = substepper
