include(joinpath(@__DIR__, "setup.jl"))

#####
##### Component-level tests for acoustic substepping in CompressibleDynamics
#####
##### These tests cover the building blocks of the AcousticRungeKutta3
##### (WS-RK3) Exner-pressure acoustic substepping formulation: substep
##### sequencing, the explicit horizontal step and vertical tridiagonal
##### coefficients, substepper and time-stepper construction, divergence
##### damping strategies, the upper sponge, the Exner reference state,
##### the slow-dynamics wrapper, and show methods.
#####
##### Open-boundary behavior lives in
##### `test/acoustic_substepping_open_boundaries.jl`; longer time
##### integrations live in `test/acoustic_substepping_stability.jl`.
#####

using Breeze
using Breeze: AcousticSubstepper
using Breeze.CompressibleEquations: ExplicitTimeStepping, SplitExplicitTimeDiscretization,
                                    compute_acoustic_substeps, minimum_horizontal_spacing,
                                    stage_substep_count_and_size, ProportionalSubsteps,
                                    ConstantSubstepSize, MonolithicFirstStage,
                                    sponge_term_diag, sponge_rhs, sponge_slow_tendency,
                                    materialize_sponge,
                                    assemble_slow_vertical_momentum_tendency!,
                                    AcousticTridiagLower, AcousticTridiagDiagonal,
                                    AcousticTridiagUpper,
                                    horizontal_damping_scale, κˣ, κʸ,
                                    FixedHorizontalDampingScale, LocalHorizontalDampingScale,
                                    NoHorizontalDampingScale
using Breeze.CompressibleEquations: _build_predictors!,
                                    _explicit_horizontal_step!,
                                    _solve_vertical_momentum!, _solve_vertical_momentum_and_recover!,
                                    _post_solve_recovery!,
                                    launch_acoustic_predictors!, regional_substep_view,
                                    implicit_damping_factors, prepare_acoustic_cache!, acoustic_substep_loop!,
                                    factor_vertical_solver!, factor_implicit_advection!, implicit_step_solver_arguments,
                                    RK3RHS,
                                    solve_tridiagonal_columns_in_place!,
                                    filter_implicit_requests, split_tuple,
                                    implicit_operator_key, implicit_steps_in_place!,
                                    implicit_step_arguments, implicit_step_column, _solve_density_weighted_columns_in_place_z!
using Breeze.RoundingTreatments: RoundToNearest, StochasticRounding
using Breeze.TimeSteppers: scalar_substep!
using Breeze.AtmosphereModels: SlowDynamics, StageEndDensity, FastestFalls, OutflowEnabledVelocity, implicit_step_scheme,
                               x_pressure_gradient, y_pressure_gradient, z_pressure_gradient,
                               buoyancy_forceᶜᶜᶜ, continuity_density, standard_pressure
using Breeze.Thermodynamics: ExnerReferenceState, surface_density, LiquidIceDensityState, MoistureMassFractions,
                             VaporEquivalentExponent, DryExponent, air_pressure, dry_air_gas_constant
using Breeze.Microphysics: adjust_thermodynamic_state
using Dates: DateTime
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Advection: AbstractAdvectionScheme, AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.BoundaryConditions: BoundaryConditions, fill_halo_regions!, IMEXFluxBoundaryCondition
using Oceananigans.Grids: ZDirection
using Oceananigans.Solvers: BatchedTridiagonalSolver, get_coefficient, solve!
using Oceananigans.TimeSteppers: implicit_step!
using Oceananigans.TurbulenceClosures: VerticallyImplicitTimeDiscretization, VerticalScalarDiffusivity,
                                       implicit_diffusion_solver, build_closure_fields
using Oceananigans.Units
using Oceananigans.Utils: KernelParameters, LineWords, SumOfArrays, launch!, pack_bounds, store_line_word!, with_tracers
using Test
using Test: collect_test_logs
using Metal: Metal, MetalBackend

const arches = (Metal.functional() || get(ENV, "BREEZE_FORCE_METAL_FUNCTIONAL", "false") == "true") ? (default_arch, GPU(MetalBackend())) : (default_arch,)

as_test_float_types(arch) = arch isa GPU{MetalBackend} ? (Float32,) : test_float_types()

struct CustomImplicitAdvection <: AbstractAdvectionScheme{1, Float64, Nothing} end
BoundaryConditions.needs_implicit_solver(::CustomImplicitAdvection) = true

# Verify `launch_acoustic_predictors!` matches the independent 3-step oracle
# (`_build_predictors!` -> `ρθ′★ -= θᴸ ρ′★` -> `solve!` -> `ρθ′★ += θᴸ ρ′★`)
# for both `first_substep = true` (overwrite) and `first_substep = false` (accumulate).
function assert_fused_implicit_predictor_parity(model, advection, Δτ; require_offdiag = true)
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)
    substepper = model.timestepper.substepper
    ω = FT(substepper.forward_weight)
    δτᵐ⁺ = ω * Δτ
    δτˢ⁻ = (1 - ω) * Δτ

    prepare_acoustic_cache!(substepper, model)
    parent(substepper.vertical_velocity_cache) .= parent(model.velocities.w)
    parent(substepper.density_cache) .= parent(model.dynamics.dry_density)
    # The factors of columns without implicit advection are neither stored nor read
    (; factors, t) = substepper.implicit_advection_solver
    foreach(factor -> fill!(factor, NaN), (factors.a, factors.β, t))
    factor_implicit_advection!(model, substepper, advection, Δτ)
    require_offdiag && @test any(a -> !isnan(a) && !iszero(a), Array(factors.a))
    solver = implicit_diffusion_solver(VerticallyImplicitTimeDiscretization(), grid)
    solver_arguments = implicit_step_solver_arguments(substepper.density_potential_temperature_predictor, nothing, nothing, nothing,
                                                      model.clock, Oceananigans.fields(model), Δτ, advection,
                                                      substepper.vertical_velocity_cache, substepper.density_cache)

    Lx = grid.Lx
    Ly = grid.Ly
    Lz = grid.Lz
    set!(substepper.density_perturbation, (x, y, z) -> FT(1e-3) * sinpi(2x / Lx) + FT(2e-4) * cospi(z / Lz))
    set!(substepper.density_potential_temperature_perturbation, (x, y, z) -> FT(0.2) * cospi(2y / Ly) + FT(0.05) * sinpi(z / Lz))
    set!(substepper.momentum_perturbation.u, (x, y, z) -> FT(0.4) * cospi(2x / Lx))
    set!(substepper.momentum_perturbation.v, (x, y, z) -> FT(0.3) * sinpi(2y / Ly))
    set!(substepper.momentum_perturbation.w, (x, y, z) -> FT(0.5) * sinpi(z / Lz))
    set!(model.timestepper.Gⁿ.ρᵈ, (x, y, z) -> FT(1e-4) * cospi(z / Lz))
    set!(substepper.scaled_thermodynamic_tendency, (x, y, z) -> FT(2e-2) * (1 + sinpi(z / Lz)))
    fill_halo_regions!((substepper.density_perturbation,
                        substepper.density_potential_temperature_perturbation,
                        substepper.momentum_perturbation.u,
                        substepper.momentum_perturbation.v,
                        substepper.momentum_perturbation.w))

    θᴸ = substepper.linearization_potential_temperature
    stage = (; Δτ, δτᵐ⁺, δτˢ⁻, Gˢρᵡ = substepper.scaled_thermodynamic_tendency,
             U⁰ = model.timestepper.U⁰, forcing_interval = Δτ)
    view = regional_substep_view(model)
    ρ′★₀ = CenterField(grid)
    ρθ′★₀ = CenterField(grid)
    ρθ′ˢ⁻₀ = CenterField(grid)
    ū₀ = XFaceField(grid)
    v̄₀ = YFaceField(grid)

    for first_substep in (true, false)
        fill!(parent(ρ′★₀), 0); fill!(parent(ρθ′★₀), 0); fill!(parent(ρθ′ˢ⁻₀), 0)
        fill!(parent(ū₀), FT(-11)); fill!(parent(v̄₀), FT(9))
        launch!(arch, grid, :xyz, _build_predictors!,
                ρ′★₀, ρθ′★₀, ρθ′ˢ⁻₀, ū₀, v̄₀,
                substepper.density_perturbation, substepper.density_potential_temperature_perturbation,
                substepper.momentum_perturbation.w, substepper.momentum_perturbation.u, substepper.momentum_perturbation.v,
                grid, model.dynamics, Δτ, δτˢ⁻, model.timestepper.Gⁿ.ρᵈ,
                substepper.scaled_thermodynamic_tendency, substepper.thermodynamic_tendency_factor, θᴸ, first_substep)
        interior(ρθ′★₀) .-= interior(θᴸ) .* interior(ρ′★₀)
        solve!(ρθ′★₀, solver, ρθ′★₀, solver_arguments...)
        interior(ρθ′★₀) .+= interior(θᴸ) .* interior(ρ′★₀)

        fill!(parent(substepper.density_predictor), 0)
        fill!(parent(substepper.density_potential_temperature_predictor), 0)
        fill!(parent(substepper.previous_density_potential_temperature_perturbation), 0)
        fill!(parent(substepper.time_averaged_velocities.u), FT(-11))
        fill!(parent(substepper.time_averaged_velocities.v), FT(9))
        launch_acoustic_predictors!(substepper, view, stage, advection, first_substep)

        @test all(isfinite, Array(interior(substepper.density_potential_temperature_predictor)))
        for (actual, expected) in ((substepper.density_predictor, ρ′★₀),
                                   (substepper.density_potential_temperature_predictor, ρθ′★₀),
                                   (substepper.previous_density_potential_temperature_perturbation, ρθ′ˢ⁻₀),
                                   (substepper.time_averaged_velocities.u, ū₀),
                                   (substepper.time_averaged_velocities.v, v̄₀))
            if arch isa CPU
                @test Array(interior(actual)) == Array(interior(expected))
            else
                @test isapprox(Array(interior(actual)), Array(interior(expected)); rtol = 8eps(FT), atol = 8eps(FT))
            end
        end
    end
    return nothing
end

@testset "Horizontal acoustic step applies the frozen and perturbation pressure gradients" begin
    FT = Float64
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(CPU();
                           size = (4, 4, 4),
                           halo = (3, 3, 3),
                           x = (0, 4),
                           y = (0, 4),
                           z = (0, 4),
                           topology = (Periodic, Periodic, Bounded))

    ρu′ = XFaceField(grid)
    ρv′ = YFaceField(grid)
    ρθ′ = CenterField(grid)
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()))
    pᴸ = model.dynamics.pressure
    Gρu = XFaceField(grid)
    Gρv = YFaceField(grid)
    Cᴸ = CenterField(grid)

    set!(Cᴸ, 1)
    set!(pᴸ, (x, y, z) -> 2x + 3y)
    set!(ρθ′, (x, y, z) -> x + y)
    fill!(Gρu, 0)
    fill!(Gρv, 0)
    fill!(ρu′, 0)
    fill!(ρv′, 0)

    launch!(CPU(), grid, :xyz, _explicit_horizontal_step!,
            ρu′, ρv′, grid, model.dynamics, FT(0.5), ρθ′, Cᴸ, Gρu, Gρv)

    # −Δτ (∂x pᴸ + ∂x(Cᴸ (ρθ)′)) with Cᴸ = 1
    @test @allowscalar(ρu′[2, 2, 2]) == -0.5 * (2 + 1)
    @test @allowscalar(ρv′[2, 2, 2]) == -0.5 * (3 + 1)
end

@testset "Acoustic vertical tridiagonal coefficients" begin
    FT = Float64
    Oceananigans.defaults.FloatType = FT
    Nz = 5
    Lz = FT(1000)
    grid = RectilinearGrid(CPU();
                           size = (4, 4, Nz),
                           halo = (3, 3, 3),
                           x = (0, 1),
                           y = (0, 1),
                           z = (0, Lz),
                           topology = (Periodic, Periodic, Bounded))

    θᴸ = CenterField(grid)
    Cᴸ = CenterField(grid)

    @allowscalar begin
        for k in 1:Nz
            θᴸ[2, 2, k] = FT(280 + 3k)
            Cᴸ[2, 2, k] = FT(350 + 8k)
        end
    end

    fill_halo_regions!(θᴸ, Cᴸ)

    δτᵐ⁺ = FT(0.7)
    dᵐ⁺ = FT(0.03)
    g = FT(9.81)
    Δz = Lz / Nz

    C(k) = @allowscalar Cᴸ[2, 2, k]
    θ_face(k) = ifelse(k == 1,
                       @allowscalar(θᴸ[2, 2, 1]),
                       ifelse(k == Nz + 1,
                              @allowscalar(θᴸ[2, 2, Nz]),
                              (@allowscalar(θᴸ[2, 2, k]) + @allowscalar(θᴸ[2, 2, k - 1])) / 2))

    direction = ZDirection()

    # `nothing` in the dynamics slot takes the default unit mass fraction and checks the bare
    # coefficient algebra. A uniformly moist compressible state then weights every PGF and
    # buoyancy entry of a row by that row's face fraction qᵈ = ρᵈ/ρ = 1 − qᵗ, and leaves the
    # damping entry alone — the matrix side of the weighting `_solve_vertical_momentum!` applies.
    qᵗ = FT(0.02)
    moist_model = AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()))
    set!(moist_model; θ=300, ρ=1.1, qᵗ=qᵗ)
    weightings = ((nothing, one(FT)), (moist_model.dynamics, 1 - qᵗ))

    code_diag(k, dynamics) = get_coefficient(2, 2, k, grid, AcousticTridiagDiagonal(), nothing, direction,
                                             θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, nothing, dynamics)
    code_upper(k, dynamics) = get_coefficient(2, 2, k, grid, AcousticTridiagUpper(), nothing, direction,
                                              θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, nothing, dynamics)
    # Oceananigans' Press-indexed tridiagonal solver asks the lower
    # diagonal for row k as `a[k - 1]`.
    code_lower_for_row(k, dynamics) = get_coefficient(2, 2, k - 1, grid, AcousticTridiagLower(), nothing, direction,
                                                      θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, nothing, dynamics)

    expected_lower(k, qᵈ) = qᵈ * (- δτᵐ⁺^2 * C(k - 1) * θ_face(k - 1) / Δz^2 +
                                   δτᵐ⁺^2 * g / (2Δz)) -
                            dᵐ⁺ / Δz^2
    expected_diag(k, qᵈ) = 1 + qᵈ * δτᵐ⁺^2 * θ_face(k) * (C(k) + C(k - 1)) / Δz^2 +
                               2dᵐ⁺ / Δz^2
    expected_upper(k, qᵈ) = qᵈ * (- δτᵐ⁺^2 * C(k) * θ_face(k + 1) / Δz^2 -
                                   δτᵐ⁺^2 * g / (2Δz)) -
                            dᵐ⁺ / Δz^2

    for (dynamics, qᵈ) in weightings
        @test code_diag(1, dynamics) == 1
        @test code_upper(1, dynamics) == 0

        for k in 2:Nz
            @test code_lower_for_row(k, dynamics) ≈ expected_lower(k, qᵈ)
            @test code_diag(k, dynamics) ≈ expected_diag(k, qᵈ)
        end

        for k in 2:Nz-1
            @test code_upper(k, dynamics) ≈ expected_upper(k, qᵈ)
        end
    end
end

#####
##### Test AcousticSubstepper construction
#####

for arch in arches

    @testset "AcousticSubstepper construction [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))

        @testset "Default construction (adaptive substeps)" begin
            damping = ThermalDivergenceDamping()
            sponge = UpperSponge()
            @test damping.coefficient isa FT
            @test sponge.damping_rate isa FT
            @test sponge.depth isa FT

            td = SplitExplicitTimeDiscretization()
            @test td.forward_weight isa FT
            @test td.damping.coefficient isa FT
            acoustic = AcousticSubstepper(grid, td)
            @test acoustic.substeps === nothing  # adaptive by default
            @test acoustic.forward_weight ≈ FT(0.65)  # off-centered CN, ε = 2ω - 1 = 0.3
            # Default damping is ThermalDivergenceDamping (the proven config; isolating whether the
            # baroclinic-wave blow-up is the damping form or the recip/per-stage substep changes).
            @test acoustic.damping isa ThermalDivergenceDamping
            @test acoustic.damping.coefficient ≈ FT(0.1)
            @test acoustic.linearization_potential_temperature isa Oceananigans.Fields.Field
        end

        @testset "Custom parameters" begin
            length_scale = Float64(250)
            sponge_rate = Float64(0.3)
            sponge_depth = Float64(1200)
            td = SplitExplicitTimeDiscretization(substeps=10,
                                                 forward_weight=0.55,
                                                 damping=ThermalDivergenceDamping(coefficient=0.2,
                                                                                   length_scale=length_scale),
                                                 sponge=UpperSponge(damping_rate=sponge_rate,
                                                                    depth=sponge_depth))
            @test td.forward_weight isa FT
            @test td.damping.coefficient isa FT
            @test td.damping.length_scale isa FT
            @test td.sponge.damping_rate isa FT
            @test td.sponge.depth isa FT
            acoustic = AcousticSubstepper(grid, td)
            @test acoustic.substeps == 10
            @test acoustic.forward_weight ≈ FT(0.55)
            @test acoustic.damping isa ThermalDivergenceDamping
            @test acoustic.damping.coefficient ≈ FT(0.2)
            @test acoustic.damping.length_scale ≈ FT(length_scale)
            @test acoustic.sponge isa UpperSponge
            @test acoustic.sponge.damping_rate ≈ FT(sponge_rate)
            @test acoustic.sponge.depth ≈ FT(sponge_depth)
        end

        @testset "Horizontal damping-scale diffusivities" begin
            # The per-direction diffusivities κˣ, κʸ carry the 1/Δτ factor at call
            # time (Δτ is deliberately kept out of the scale structs so a traced
            # substep size never lands in a struct field). Exercise the accessors
            # directly — they are otherwise only hit inside the damping kernel, so a
            # wrong field name or missing 1/Δτ would slip through construction tests.
            Δτ = FT(2)
            Δ  = FT(25)  # min(Δx, Δy) on this 4×4 grid over a 100 m extent

            # Fixed length scale ⇒ γ = α ℓ² / Δτ, uniform in x and y.
            ℓ = FT(250)
            fixed_damping = ThermalDivergenceDamping(coefficient=0.2, length_scale=ℓ)
            fixed_scale = horizontal_damping_scale(fixed_damping, fixed_damping.coefficient)
            @test fixed_scale isa FixedHorizontalDampingScale
            @test fixed_scale.coefficient ≈ FT(0.2) * ℓ^2
            @allowscalar begin
                @test κˣ(2, 2, 4, grid, fixed_scale, Δτ) ≈ FT(0.2) * ℓ^2 / Δτ
                @test κʸ(2, 2, 4, grid, fixed_scale, Δτ) ≈ FT(0.2) * ℓ^2 / Δτ
            end

            # Default (no length scale) ⇒ mesh-local γ = α min(Δx, Δy)² / Δτ.
            local_damping = ThermalDivergenceDamping(coefficient=0.2)
            local_scale = horizontal_damping_scale(local_damping, local_damping.coefficient)
            @test local_scale isa LocalHorizontalDampingScale
            @allowscalar begin
                @test κˣ(2, 2, 4, grid, local_scale, Δτ) ≈ FT(0.2) * Δ^2 / Δτ
                @test κʸ(2, 2, 4, grid, local_scale, Δτ) ≈ FT(0.2) * Δ^2 / Δτ
            end

            # A Flat direction gets a no-op scale that damps nothing.
            @allowscalar begin
                @test κˣ(2, 2, 4, grid, NoHorizontalDampingScale(), Δτ) == 0
                @test κʸ(2, 2, 4, grid, NoHorizontalDampingScale(), Δτ) == 0
            end
        end

        @testset "Invalid damping parameters" begin
            @test_throws ArgumentError SplitExplicitTimeDiscretization(
                damping=(ThermalDivergenceDamping(), NoDivergenceDamping()))
        end
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### Test adaptive substep computation
    #####

    @testset "compute_acoustic_substeps [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        constants = ThermodynamicConstants()
        ν = 0.5  # default `acoustic_cfl` (ERF/WRF target)

        @testset "1 km grid, Δt=12" begin
            grid = RectilinearGrid(arch; size=(100, 6, 10), halo=(5, 5, 5),
                                   x=(0, 100kilometers), y=(0, 6kilometers), z=(0, 10kilometers))
            # Δx = 1000 m, cᵃᶜ ≈ 347 m/s, acoustic_cfl = 0.5 (ERF/WRF target)
            # N = ceil(12 * 347 / (0.5 * 1000)) = ceil(8.33) = 9
            N = compute_acoustic_substeps(grid, 12, constants, ν)
            @test N isa Int
            @test N ≥ 1
            @test N == ceil(Int, 12 * sqrt(1.4 * 287.0 * 300) / (ν * 1000))
        end

        @testset "Flat y-topology" begin
            grid = RectilinearGrid(arch; size=(100, 10), halo=(5, 5),
                                   x=(0, 100kilometers), z=(0, 10kilometers),
                                   topology=(Periodic, Flat, Bounded))
            # Should use only Δx, not Δy
            N = compute_acoustic_substeps(grid, 12, constants, ν)
            N_expected = ceil(Int, 12 * sqrt(1.4 * 287.0 * 300) / (ν * 1000))
            @test N == N_expected
        end

        @testset "acoustic_cfl scales N as 1/ν" begin
            grid = RectilinearGrid(arch; size=(100, 6, 10), halo=(5, 5, 5),
                                   x=(0, 100kilometers), y=(0, 6kilometers), z=(0, 10kilometers))
            N_default = compute_acoustic_substeps(grid, 12, constants, 0.5)
            N_strict  = compute_acoustic_substeps(grid, 12, constants, 0.25)
            N_loose   = compute_acoustic_substeps(grid, 12, constants, 1.0)
            # Halving ν doubles the substep count; doubling ν halves it
            # (within ceil rounding).
            @test N_strict == ceil(Int, 12 * sqrt(1.4 * 287.0 * 300) / (0.25 * 1000))
            @test N_loose  == ceil(Int, 12 * sqrt(1.4 * 287.0 * 300) / (1.0  * 1000))
            @test N_strict > N_default > N_loose
        end

        @testset "Backward Δt yields same substep count" begin
            grid = RectilinearGrid(arch; size=(100, 6, 10), halo=(5, 5, 5),
                                   x=(0, 100kilometers), y=(0, 6kilometers), z=(0, 10kilometers))
            N_fwd = compute_acoustic_substeps(grid, +12, constants, ν)
            N_bwd = compute_acoustic_substeps(grid, -12, constants, ν)
            @test N_fwd ≥ 1
            @test N_bwd == N_fwd
        end

        @testset "Substepper caches the minimum horizontal spacing" begin
            # Δx = 1000 m, Δy = 500 m
            grid = RectilinearGrid(arch; size=(100, 6, 10), halo=(5, 5, 5),
                                   x=(0, 100kilometers), y=(0, 3kilometers), z=(0, 10kilometers))
            Δx_min = minimum_horizontal_spacing(grid)
            @test Δx_min isa FT
            @test Δx_min == 500

            substepper = AcousticSubstepper(grid, SplitExplicitTimeDiscretization())
            @test substepper.minimum_horizontal_spacing === Δx_min
            @test compute_acoustic_substeps(Δx_min, 12, constants, ν) ==
                  compute_acoustic_substeps(grid, 12, constants, ν)

            flat_grid = RectilinearGrid(arch; size=(100, 10), halo=(5, 5),
                                        x=(0, 100kilometers), z=(0, 10kilometers),
                                        topology=(Periodic, Flat, Bounded))
            @test minimum_horizontal_spacing(flat_grid) == 1000
        end
        Oceananigans.defaults.FloatType = old_FT
    end

    @testset "Long stages take at least two adaptive substeps [$(arch)]" begin
        constants = ThermodynamicConstants()
        Δx_min = 5016.0 # the 5 km tropical-cyclone grid where a single 6.3 s substep went unstable
        Δt = 11.25
        distribution = ProportionalSubsteps()

        # SSPMIS43's first stage covers 0.56 Δt: the CFL count alone gives one substep.
        @test compute_acoustic_substeps(Δx_min, 0.56 * Δt, constants, 0.5) == 1
        Nτ, Δτ = stage_substep_count_and_size(distribution, 0.56, Δt, Δx_min, constants, 0.5, nothing)
        @test Nτ == 2
        @test Δτ ≈ 0.56 * Δt / 2

        # Uniform substep sizes cover a stage of irrational length exactly.
        for distribution in (ConstantSubstepSize(), MonolithicFirstStage()), d in (0.1069817871491099, 0.3484439652915416, 1/3, 1/2, 1)
            Nτ, Δτ = stage_substep_count_and_size(distribution, d, Δt, Δx_min, constants, 0.5, nothing)
            @test Nτ * Δτ ≈ d * Δt
        end

        # Stages covering at most half of Δt keep the CFL count.
        @test first(stage_substep_count_and_size(distribution, 1/2, Δt, Δx_min, constants, 0.5, nothing)) == 1
        @test first(stage_substep_count_and_size(distribution, 0.139, Δt, Δx_min, constants, 0.5, nothing)) == 1

        # A fixed substep count is the user's choice and is not raised.
        @test first(stage_substep_count_and_size(distribution, 0.56, Δt, Δx_min, constants, 0.5, 1)) == 1
    end

    @testset "acoustic_cfl plumbed to AcousticSubstepper [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        td_default = SplitExplicitTimeDiscretization()
        td_strict  = SplitExplicitTimeDiscretization(; acoustic_cfl = 0.25)
        @test td_default.acoustic_cfl == FT(0.5)
        @test td_strict.acoustic_cfl  == FT(0.25)

        # Rejects nonpositive values.
        @test_throws ArgumentError SplitExplicitTimeDiscretization(; acoustic_cfl = 0)
        @test_throws ArgumentError SplitExplicitTimeDiscretization(; acoustic_cfl = -0.1)

        # Round-trips through the substepper.
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Periodic, Periodic, Bounded))
        sub = AcousticSubstepper(grid, td_strict)
        @test sub.acoustic_cfl == FT(0.25)
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### Test time stepper construction
    #####

    @testset "AcousticRungeKutta3 construction [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization())
        model = AtmosphereModel(grid;
                                dynamics)

        @test model.timestepper isa AcousticRungeKutta3
        @test model.timestepper.substepper isa AcousticSubstepper
        @test model.timestepper.β₁ ≈ FT(1//3)
        @test model.timestepper.β₂ ≈ FT(1//2)
        @test model.timestepper.β₃ ≈ FT(1)
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### Test that default time stepper for split-explicit is AcousticRungeKutta3 (WS-RK3)
    #####

    @testset "Default time stepper for SplitExplicitTimeDiscretization [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization())
        model = AtmosphereModel(grid; dynamics)

        @test model.timestepper isa AcousticRungeKutta3
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### Test acoustic divergence damping (Klemp 2018)
    #####

    @testset "Acoustic divergence damping [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 8kilometers))

        # Exercise the divergence-damping path with the typed AcousticDampingStrategy.
        td = SplitExplicitTimeDiscretization(substeps=8,
                                             damping=ThermalDivergenceDamping(coefficient=FT(0.5)))
        dynamics = CompressibleDynamics(td; reference_potential_temperature=300)
        model = AtmosphereModel(grid; advection=WENO(), dynamics)

        ref = model.dynamics.reference_state
        set!(model; θ=300, u=0, qᵗ=0, ρ=ref.density)

        simulation = Simulation(model; Δt=6, stop_iteration=3, verbose=false)
        run!(simulation)

        @test model.clock.iteration == 3
        @test !any(isnan, parent(model.dynamics.dry_density))
        Oceananigans.defaults.FloatType = old_FT
    end

    # On a periodic or bounded horizontal grid the substep kernels difference the perturbations with
    # topology-aware operators, so the substep loop reads no horizontal halo of the fields it writes
    # (and only the discarded boundary rows of the vertical right-hand side read their vertical halos).
    # Poisoned halos must therefore not reach the interior.
    @testset "Acoustic substep reads no unfilled halo [$(arch), $(FT), $(TX), $(Damping)]" for FT in as_test_float_types(arch),
                                                                                         TX in (Periodic, Bounded),
                                                                                         Damping in (ThermalDivergenceDamping, DirectDivergenceDamping)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5), topology=(TX, Periodic, Bounded),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 8kilometers))

        damping = Damping(coefficient=FT(0.1))
        td = SplitExplicitTimeDiscretization(; substeps=8, damping)
        dynamics = CompressibleDynamics(td; reference_potential_temperature=300)
        model = AtmosphereModel(grid; advection=WENO(), dynamics)
        θᵢ(x, y, z) = 300 + 2 * exp(-((x - 4kilometers)^2 + (y - 4kilometers)^2 + (z - 4kilometers)^2) / (1kilometers)^2)
        set!(model; θ=θᵢ, qᵗ=0, ρ=model.dynamics.reference_state.density)
        time_step!(model, 6)

        # The perturbations and slow tendencies of the last stage are a valid substep state.
        substepper = model.timestepper.substepper
        for field in (substepper.density_perturbation,
                      substepper.density_potential_temperature_perturbation,
                      substepper.previous_density_potential_temperature_perturbation,
                      substepper.momentum_perturbation.u,
                      substepper.momentum_perturbation.v)
            values = copy(interior(field))
            fill!(parent(field), NaN)
            copyto!(interior(field), values)
        end

        Δτ = FT(1//2)
        ω = FT(substepper.forward_weight)
        stage = (; Δτ, δτᵐ⁺ = ω * Δτ, δτˢ⁻ = (1 - ω) * Δτ, Gˢρᵡ = model.timestepper.Gⁿ.ρθ, U⁰ = model.timestepper.U⁰,
                 forcing_interval = 2Δτ)
        factor_vertical_solver!(substepper, grid, model.dynamics, model.thermodynamic_constants, stage.δτᵐ⁺)
        acoustic_substep_loop!(2, model, substepper, stage, nothing)

        for field in (substepper.density_perturbation,
                      substepper.density_potential_temperature_perturbation,
                      substepper.momentum_perturbation...)
            @test all(isfinite, Array(interior(field)))
        end
        @test maximum(abs, interior(substepper.momentum_perturbation.w)) > 0
        Oceananigans.defaults.FloatType = old_FT
    end

    # Breeze's column sweeps carry the Thomas recurrence in registers; they must reproduce the
    # Oceananigans solve bit for bit, zero off-diagonals (masked products) included.
    @testset "Column Thomas sweeps reproduce BatchedTridiagonalSolver [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        grid = RectilinearGrid(arch, FT; size=(4, 3, 9), x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Periodic, Periodic, Bounded))
        Nx, Ny, Nz = size(grid)
        wave(α, β, γ) = on_architecture(arch, FT[sin(α * i + β * j + γ * k) for i in 1:Nx, j in 1:Ny, k in 1:Nz])
        lower = on_architecture(arch, FT[ifelse(k == 4, 0, -(3 + sin(i + 2j + 3k)) / 10) for i in 1:Nx, j in 1:Ny, k in 1:Nz])
        upper = wave(2, 1, 5) ./ 4 .- FT(1//2)
        diagonal = wave(3, 5, 1) ./ 5 .+ 2
        rhs = wave(1, 3, 2)

        solver = BatchedTridiagonalSolver(grid; lower_diagonal=lower, diagonal, upper_diagonal=upper)
        reference = similar(rhs)
        solve!(reference, solver, rhs)
        reference = Array(reference)

        in_place = copy(rhs)
        solve!(in_place, solver, in_place)
        @test Array(in_place) == reference

        # Several right-hand sides per column thread
        other_rhs = (wave(2, 2, 1), wave(1, 1, 4))
        other_references = map(other_rhs) do f
            ϕ = similar(f)
            solve!(ϕ, solver, f)
            Array(ϕ)
        end
        no_arguments(shared, specific, ϕ) = ()
        scratch = (similar(rhs), similar(rhs), similar(rhs))
        batch = (copy(rhs), copy(other_rhs[1]), copy(other_rhs[2]))
        solve_tridiagonal_columns_in_place!(batch, solver, scratch, no_arguments, nothing,
                                            (nothing, nothing, nothing))
        @test Array(batch[1]) == reference
        @test Array(batch[2]) == other_references[1]
        @test Array(batch[3]) == other_references[2]
    end

    @testset "Shared-factorization implicit_steps_in_place! reproduces implicit_step! [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        Nz = 9
        z_faces = [200 * (0.2 * (k / Nz) + 0.8 * (k / Nz)^2) for k in 0:Nz]
        grid = RectilinearGrid(arch, FT; size=(4, 3, Nz), halo=(3, 3, 3), x=(0, 80), y=(0, 60), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))
        Δt = FT(8)
        clock = Clock{FT}(time = zero(FT))
        solver = implicit_diffusion_solver(VerticallyImplicitTimeDiscretization(), grid)
        scratch = ntuple(_ -> similar(solver.t), 4)

        fill_wave!(f, α, β, γ, offset, scale) = begin
            dims = size(parent(f))
            arr = FT[offset + scale * sin(α * i + β * j + γ * k) for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
            copyto!(parent(f), on_architecture(arch, arr))
            return f
        end

        ρ⁻  = fill_wave!(CenterField(grid), 1, 2, 1, FT(1.1), FT(0.1))
        ρᵈ⁺ = fill_wave!(CenterField(grid), 2, 1, 2, FT(1.0), FT(0.08))
        ρᵈ⁻ = fill_wave!(CenterField(grid), 1, 1, 3, FT(1.0), FT(0.08))
        ρ_stage = StageEndDensity(ρ⁻, ρᵈ⁺, ρᵈ⁻)

        wᵗ = fill_wave!(ZFaceField(grid), 1, 2, 2, FT(5), FT(8))
        wⁱ = fill_wave!(ZFaceField(grid), 2, 1, 1, FT(-4), FT(2))
        wʳ = fill_wave!(ZFaceField(grid), 1, 3, 1, FT(-6), FT(2))
        w_ice  = (; w = OutflowEnabledVelocity(SumOfArrays{2}(wᵗ, wⁱ)))
        w_rain = (; w = OutflowEnabledVelocity(SumOfArrays{2}(wᵗ, wʳ)))
        w_base = (; w = wᵗ)

        aiva = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.3))
        aiva.Δt[] = Δt
        op = implicit_step_scheme(WENO(FT; order=5, time_discretization=aiva))
        op_bounded = implicit_step_scheme(WENO(FT; order=5, bounds=(zero(FT), FT(Inf)), time_discretization=aiva))

        closure = TKEBasedTurbulenceClosure(FT)
        scalar_names = (:c1, :c2, :c3, :c4, :c5, :c6, :c7, :c8, :c9, :ρe)
        closure_fields = build_closure_fields(grid, clock, scalar_names, NamedTuple(), closure)
        fill_wave!(closure_fields.Kᶜ, 1, 1, 2, FT(8), FT(3))
        fill_wave!(closure_fields.Kᵉ, 2, 1, 1, FT(6), FT(2))
        fill_wave!(closure_fields.Lᵉ, 1, 2, 1, FT(-0.04), FT(0.02))

        explicit_bcs = (
            FieldBoundaryConditions(grid, (Center(), Center(), Center())),
            FieldBoundaryConditions(grid, (Center(), Center(), Center()); bottom = ValueBoundaryCondition(FT(1.5))),
            FieldBoundaryConditions(grid, (Center(), Center(), Center()); top = GradientBoundaryCondition(FT(0.2))),
            FieldBoundaryConditions(grid, (Center(), Center(), Center()); bottom = FluxBoundaryCondition(FT(-0.3))),
        )
        imex_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center());
                                           bottom = IMEXFluxBoundaryCondition(zero(FT), FT(-0.02)))

        # 7 shared-operator scalars (split 6 + 1 across shared_column_solve_batch_size, with the 1-element
        # remainder packed into singles), 1 IMEX-BC scalar (isolated), 1 unique sedimentation scalar, and TKE.
        batched_fields = ntuple(10) do n
            bcs = n == 8 ? imex_bcs : explicit_bcs[mod1(n, length(explicit_bcs))]
            fill_wave!(CenterField(grid; boundary_conditions = bcs), n, 2, 3, FT(1.5), FT(0.4))
        end
        initial_values = map(f -> Array(interior(f)), batched_fields)
        clone_fields(fs) = map(fs) do f
            g = CenterField(grid; boundary_conditions = f.boundary_conditions)
            copyto!(parent(g), parent(f))
            return g
        end
        reference_fields = clone_fields(batched_fields)
        vector_fields    = clone_fields(batched_fields)

        make_requests(fs) = (
            (fs[1], Val(1), op, w_ice), (fs[2], Val(2), op_bounded, w_ice), (fs[3], Val(3), op, w_ice),
            (fs[4], Val(4), op_bounded, w_ice), (fs[5], Val(5), op, w_ice), (fs[6], Val(6), op, w_ice),
            (fs[7], Val(7), op, w_ice), (fs[8], Val(8), op, w_ice), (fs[9], Val(9), op, w_rain),
            (fs[10], Val(10), op, w_base),
        )

        # Operator key collapses identical operators (including distinct WENO bounds sharing cfl/Δt/w)
        # and separates every differing operator component.
        reqs = make_requests(batched_fields)
        key1 = implicit_operator_key(closure, closure_fields, reqs[1]...)
        @test implicit_operator_key(closure, closure_fields, reqs[2]...) === key1
        @test implicit_operator_key(closure, closure_fields, reqs[7]...) === key1
        @test implicit_operator_key(closure, closure_fields, reqs[8]...) !== key1
        @test implicit_operator_key(closure, closure_fields, reqs[9]...) !== key1
        @test implicit_operator_key(closure, closure_fields, reqs[10]...) !== key1

        op_split_density = implicit_step_scheme(WENO(FT; order=5, time_discretization=aiva), ρᵈ⁺)
        @test implicit_operator_key(closure, closure_fields, batched_fields[1], Val(1), op_split_density, w_ice) !== key1

        aiva_other_cfl = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.6))
        aiva_other_cfl.Δt[] = Δt
        op_other_cfl = implicit_step_scheme(WENO(FT; order=5, time_discretization=aiva_other_cfl))
        @test implicit_operator_key(closure, closure_fields, batched_fields[1], Val(1), op_other_cfl, w_ice) !== key1

        aiva_other_dt = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.3))
        aiva_other_dt.Δt[] = FT(4)
        op_other_dt = implicit_step_scheme(WENO(FT; order=5, time_discretization=aiva_other_dt))
        @test implicit_operator_key(closure, closure_fields, batched_fields[1], Val(1), op_other_dt, w_ice) !== key1

        custom_key = implicit_operator_key(closure, closure_fields, batched_fields[1], Val(1), CustomImplicitAdvection(), w_ice)
        no_adv_key = implicit_operator_key(closure, closure_fields, batched_fields[1], Val(1), nothing, w_ice)
        @test custom_key !== no_adv_key

        for (ϕ, id, scheme, vel) in make_requests(reference_fields)
            implicit_step!(ϕ, solver, closure, closure_fields, id, clock, NamedTuple(), Δt, scheme, vel, ρ_stage)
        end
        implicit_steps_in_place!(reqs, solver, scratch, closure, closure_fields, clock, NamedTuple(), Δt, ρ_stage)

        for n in 1:10
            a = Array(interior(batched_fields[n]))
            b = Array(interior(reference_fields[n]))
            @test maximum(abs, a .- initial_values[n]) > FT(1e-2)
            @test a == b
        end

        # Vector requests and single-scratch (`batch_size == 1`) both reproduce `implicit_step!` bitwise.
        implicit_steps_in_place!(collect(make_requests(vector_fields)), solver, (solver.t,),
                                 closure, closure_fields, clock, NamedTuple(), Δt, ρ_stage)
        for n in 1:10
            @test Array(interior(vector_fields[n])) == Array(interior(reference_fields[n]))
        end

        # ScalarDiffusivity (shared vs distinct κ), closure tuple (ScalarDiffusivity, TKE), and ZFaceField.
        κ_map = (c1 = FT(4), c2 = FT(4), c3 = FT(9), c4 = FT(4), c5 = FT(4),
                 c6 = FT(4), c7 = FT(4), c8 = FT(4), c9 = FT(4), ρe = FT(4))
        vsd = with_tracers(scalar_names, VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), FT; ν = FT(3), κ = κ_map))
        tuple_closure = (vsd, closure)
        tuple_cf = build_closure_fields(grid, clock, scalar_names, NamedTuple(), tuple_closure)
        copyto!(parent(tuple_cf[2].Kᶜ), parent(closure_fields.Kᶜ))
        copyto!(parent(tuple_cf[2].Kᵉ), parent(closure_fields.Kᵉ))
        copyto!(parent(tuple_cf[2].Lᵉ), parent(closure_fields.Lᵉ))

        c_batch = ntuple(n -> fill_wave!(CenterField(grid), n, 1, 2, FT(1.5), FT(0.3)), 3)
        c_ref   = clone_fields(c_batch)
        w_batch = ntuple(n -> fill_wave!(ZFaceField(grid), n, 2, 1, FT(0.5), FT(0.2)), 2)
        w_ref   = map(w_batch) do f
            g = ZFaceField(grid)
            copyto!(parent(g), parent(f))
            return g
        end

        @test implicit_operator_key(vsd, nothing, c_batch[1], Val(1), op, w_ice) ===
              implicit_operator_key(vsd, nothing, c_batch[2], Val(2), op, w_ice)
        @test implicit_operator_key(vsd, nothing, c_batch[1], Val(1), op, w_ice) !==
              implicit_operator_key(vsd, nothing, c_batch[3], Val(3), op, w_ice)
        @test implicit_operator_key(tuple_closure, tuple_cf, c_batch[1], Val(1), op, w_ice) ===
              implicit_operator_key(tuple_closure, tuple_cf, c_batch[2], Val(2), op, w_ice)
        @test implicit_operator_key(tuple_closure, tuple_cf, c_batch[1], Val(1), op, w_ice) !==
              implicit_operator_key(tuple_closure, tuple_cf, c_batch[3], Val(3), op, w_ice)
        @test implicit_operator_key(tuple_closure, tuple_cf, w_batch[1], nothing, op, w_base) ===
              implicit_operator_key(tuple_closure, tuple_cf, w_batch[2], nothing, op, w_base)
        @test implicit_operator_key(tuple_closure, tuple_cf, w_batch[1], nothing, op, w_base) !==
              implicit_operator_key(tuple_closure, tuple_cf, c_batch[1], Val(1), op, w_base)

        mixed_requests(cs, wfs) = ((cs[1], Val(1), op, w_ice), (cs[2], Val(2), op, w_ice),
                                   (cs[3], Val(3), op, w_ice),
                                   (wfs[1], nothing, op, w_base), (wfs[2], nothing, op, w_base))
        for (ϕ, id, scheme, vel) in mixed_requests(c_ref, w_ref)
            implicit_step!(ϕ, solver, tuple_closure, tuple_cf, id, clock, NamedTuple(), Δt, scheme, vel, ρ_stage)
        end
        implicit_steps_in_place!(mixed_requests(c_batch, w_batch), solver, scratch,
                                 tuple_closure, tuple_cf, clock, NamedTuple(), Δt, ρ_stage)
        for n in 1:3
            @test Array(interior(c_batch[n])) == Array(interior(c_ref[n]))
        end
        for n in 1:2
            @test Array(interior(w_batch[n])) == Array(interior(w_ref[n]))
        end

        # Lazy RK3RHS fusion reproduces explicit `u = u⁰ + Δt G` followed by `implicit_step!` bitwise
        # across 6+1 shared-operator chunk splits, multi-column single batches, in-place aliasing,
        # heterogeneous field-data types, and >64 request tuples.
        u0s = clone_fields(batched_fields)
        Gs = ntuple(n -> fill_wave!(CenterField(grid), n + 10, 3, 1, FT(0.05), FT(0.02)), 10)
        rk3_ref = ntuple(10) do n
            f = CenterField(grid; boundary_conditions = u0s[n].boundary_conditions)
            parent(f) .= parent(u0s[n]) .+ Δt .* parent(Gs[n])
            return f
        end
        rk3_fused = ntuple(n -> CenterField(grid; boundary_conditions = u0s[n].boundary_conditions), 10)
        # Scalar 8 carries an IMEX BC and is updated explicitly before the solve.
        parent(rk3_fused[8]) .= parent(u0s[8]) .+ Δt .* parent(Gs[8])

        for (ϕ, id, scheme, vel) in make_requests(rk3_ref)
            implicit_step!(ϕ, solver, closure, closure_fields, id, clock, NamedTuple(), Δt, scheme, vel, ρ_stage)
        end

        fused_reqs = (
            (rk3_fused[1], Val(1), op, w_ice, RK3RHS(u0s[1], Gs[1], Δt)),
            (rk3_fused[2], Val(2), op_bounded, w_ice, RK3RHS(u0s[2], Gs[2], Δt)),
            (rk3_fused[3], Val(3), op, w_ice, RK3RHS(u0s[3], Gs[3], Δt)),
            (rk3_fused[4], Val(4), op_bounded, w_ice, RK3RHS(u0s[4], Gs[4], Δt)),
            (rk3_fused[5], Val(5), op, w_ice, RK3RHS(u0s[5], Gs[5], Δt)),
            (rk3_fused[6], Val(6), op, w_ice, RK3RHS(u0s[6], Gs[6], Δt)),
            (rk3_fused[7], Val(7), op, w_ice, RK3RHS(u0s[7], Gs[7], Δt)),
            (rk3_fused[8], Val(8), op, w_ice),
            (rk3_fused[9], Val(9), op, w_rain, RK3RHS(u0s[9], Gs[9], Δt)),
            (rk3_fused[10], Val(10), op, w_base, RK3RHS(u0s[10], Gs[10], Δt)),
        )
        implicit_steps_in_place!(fused_reqs, solver, scratch, closure, closure_fields, clock, NamedTuple(), Δt, ρ_stage)
        for n in 1:10
            @test Array(interior(rk3_fused[n])) == Array(interior(rk3_ref[n]))
        end

        # 7-field shared group (6 + 1 chunk split) and in-place aliasing `u⁰ === ϕ`.
        seven_u0s = ntuple(n -> fill_wave!(CenterField(grid), n + 20, 2, 1, FT(0.4), FT(0.1)), 7)
        seven_Gs = ntuple(n -> fill_wave!(CenterField(grid), n + 30, 1, 2, FT(0.05), FT(0.02)), 7)
        seven_ref = ntuple(7) do n
            f = CenterField(grid)
            parent(f) .= parent(seven_u0s[n]) .+ Δt .* parent(seven_Gs[n])
            implicit_step!(f, solver, vsd, nothing, Val(1), clock, NamedTuple(), Δt, op, w_ice, ρ_stage)
            return f
        end
        seven_fused = ntuple(_ -> CenterField(grid), 7)
        seven_reqs = ntuple(n -> (seven_fused[n], Val(1), op, w_ice, RK3RHS(seven_u0s[n], seven_Gs[n], Δt)), 7)
        implicit_steps_in_place!(seven_reqs, solver, scratch, vsd, nothing, clock, NamedTuple(), Δt, ρ_stage)
        seven_aliased = clone_fields(seven_u0s)
        seven_alias_reqs = ntuple(n -> (seven_aliased[n], Val(1), op, w_ice, RK3RHS(seven_aliased[n], seven_Gs[n], Δt)), 7)
        implicit_steps_in_place!(seven_alias_reqs, solver, scratch, vsd, nothing, clock, NamedTuple(), Δt, ρ_stage)
        for n in 1:7
            @test Array(interior(seven_fused[n])) == Array(interior(seven_ref[n]))
            @test Array(interior(seven_aliased[n])) == Array(interior(seven_ref[n]))
        end

        # Heterogeneous `field_data` types sharing an operator key must not alias in a shared group.
        full_ref = fill_wave!(CenterField(grid), 41, 1, 1, FT(0.5), FT(0.1))
        windowed_ref = fill_wave!(CenterField(grid; indices = (1:size(grid, 1), 1:size(grid, 2), :)), 42, 2, 1, FT(0.8), FT(0.2))
        full_batched = CenterField(grid)
        windowed_batched = CenterField(grid; indices = (1:size(grid, 1), 1:size(grid, 2), :))
        copyto!(parent(full_batched), parent(full_ref))
        copyto!(parent(windowed_batched), parent(windowed_ref))
        implicit_step!(full_ref, solver, vsd, nothing, Val(1), clock, NamedTuple(), Δt, op, w_ice, ρ_stage)
        implicit_step!(windowed_ref, solver, vsd, nothing, Val(1), clock, NamedTuple(), Δt, op, w_ice, ρ_stage)
        implicit_steps_in_place!(((full_batched, Val(1), op, w_ice), (windowed_batched, Val(1), op, w_ice)),
                                 solver, scratch, vsd, nothing, clock, NamedTuple(), Δt, ρ_stage)
        @test Array(interior(full_batched)) == Array(interior(full_ref))
        @test Array(interior(windowed_batched)) == Array(interior(windowed_ref))

        # Request tuples exceeding 64 entries solve all entries without dropping index 65.
        many_fields = ntuple(n -> fill_wave!(CenterField(grid), n, 1, 1, FT(0.5), FT(0.05)), 65)
        ref_65 = CenterField(grid)
        copyto!(parent(ref_65), parent(many_fields[65]))
        implicit_step!(ref_65, solver, vsd, nothing, Val(1), clock, NamedTuple(), Δt, op, w_ice, ρ_stage)
        many_reqs = ntuple(n -> (many_fields[n], Val(1), op, w_ice), 65)
        implicit_steps_in_place!(many_reqs, solver, scratch, vsd, nothing, clock, NamedTuple(), Δt, ρ_stage)
        @test Array(interior(many_fields[65])) == Array(interior(ref_65))

        # End-to-end `scalar_substep!` / `time_step!` covers RoundToNearest (fused + IMEX BC + explicit-only),
        # StochasticRounding, and MIS Stage 2 (`StageStartState`), matching explicit update + `implicit_step!` bitwise.
        model_grid = RectilinearGrid(arch, FT; size = (4, 4, 8), halo = (3, 3, 3),
                                     x = (0, 4e3), y = (0, 4e3), z = (0, 4e3),
                                     topology = (Periodic, Periodic, Bounded))
        imex_bc = FieldBoundaryConditions(bottom = IMEXFluxBoundaryCondition(zero(FT), FT(-0.02)))
        aiva_m = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.5))
        aiva_adv = UpwindBiased(FT; order = 1, time_discretization = aiva_m)
        model_rk3 = AtmosphereModel(model_grid;
                                    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                                    reference_potential_temperature = 300),
                                    momentum_advection = Centered(),
                                    scalar_advection = (; ρθ = aiva_adv, ρqᵛ = aiva_adv,
                                                          ρa = aiva_adv, ρb = aiva_adv, ρc = Centered()),
                                    tracers = (:ρa, :ρb, :ρc),
                                    boundary_conditions = (; ρb = imex_bc))
        set!(model_rk3; θ = 300, ρ = model_rk3.dynamics.reference_state.density,
             u = FT(1), w = (x, y, z) -> FT(0.2) * sin(FT(π) * z / FT(4e3)),
             ρa = (x, y, z) -> FT(0.02) + FT(0.01) * sin(FT(π) * z / FT(4e3)),
             ρb = (x, y, z) -> FT(0.03) + FT(0.01) * cos(FT(π) * z / FT(4e3)),
             ρc = (x, y, z) -> FT(0.04) + FT(0.01) * sin(FT(2π) * z / FT(4e3)))
        time_step!(model_rk3, FT(1))
        for name in (:ρa, :ρb, :ρc)
            @test all(isfinite, Array(interior(model_rk3.tracers[name])))
        end

        # Verify `scalar_substep!` with `RoundToNearest` matches explicit RK3 + `implicit_step!` bitwise
        # for a fused `RK3RHS` scalar (`ρa`), an IMEX-BC scalar (`ρb`), and an explicit-only scalar (`ρc`).
        Δt_sub = FT(0.5)
        for name in (:ρa, :ρb, :ρc)
            fill_wave!(model_rk3.timestepper.Gⁿ[name], 3, 1, 1, FT(0.02), FT(0.01))
        end
        u0_ref = NamedTuple{(:ρa, :ρb, :ρc)}(map(n -> copy(Array(interior(model_rk3.timestepper.U⁰[n]))), (:ρa, :ρb, :ρc)))
        G_ref  = NamedTuple{(:ρa, :ρb, :ρc)}(map(n -> copy(Array(interior(model_rk3.timestepper.Gⁿ[n]))), (:ρa, :ρb, :ρc)))
        # Build bitwise oracle for `ρa` and `ρb`: explicit RK3 update followed by `implicit_step!`.
        ρ_imp = Breeze.TimeSteppers.scalar_implicit_density(model_rk3)
        vels = Breeze.TimeSteppers.tendency_transport_velocities(model_rk3)
        aiva_m.Δt[] = Δt_sub
        oracle = NamedTuple{(:ρa, :ρb)}(map((:ρa, :ρb)) do name
            f_ref = CenterField(model_grid; boundary_conditions = model_rk3.tracers[name].boundary_conditions)
            parent(f_ref) .= parent(model_rk3.timestepper.U⁰[name]) .+ Δt_sub .* parent(model_rk3.timestepper.Gⁿ[name])
            sch = implicit_step_scheme(model_rk3.advection[name])
            vel = Breeze.AtmosphereModels.implicit_advection_velocities(model_rk3.dynamics, vels, name,
                                                                        model_rk3.microphysics, model_rk3.microphysical_fields)
            idx = Breeze.AtmosphereModels.closure_scalar_index(model_rk3, name)
            implicit_step!(f_ref, model_rk3.timestepper.implicit_solver, model_rk3.closure, model_rk3.closure_fields,
                           idx, model_rk3.clock, fields(model_rk3), Δt_sub, sch, vel, ρ_imp)
            return Array(interior(f_ref))
        end)
        scalar_substep!(model_rk3, Δt_sub, Δt_sub, RoundToNearest())
        @test Array(interior(model_rk3.tracers.ρa)) == oracle.ρa
        @test Array(interior(model_rk3.tracers.ρb)) == oracle.ρb
        @test Array(interior(model_rk3.tracers.ρc)) == u0_ref.ρc .+ Δt_sub .* G_ref.ρc

        # StochasticRounding and MIS Stage 2 (`StageStartState`) take the non-fused explicit path cleanly.
        scalar_substep!(model_rk3, Δt_sub, Δt_sub, StochasticRounding())
        @test all(isfinite, Array(interior(model_rk3.tracers.ρa)))
        model_mis = AtmosphereModel(model_grid;
                                    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                                    reference_potential_temperature = 300),
                                    advection = aiva_adv,
                                    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν = FT(1), κ = FT(1)),
                                    tracers = (:ρa, :ρb),
                                    boundary_conditions = (; ρb = imex_bc),
                                    timestepper = :MultirateInfinitesimalStep)
        set!(model_mis; θ = 300, ρ = model_mis.dynamics.reference_state.density,
             u = FT(1), w = (x, y, z) -> FT(0.2) * sin(FT(π) * z / FT(4e3)),
             ρa = (x, y, z) -> FT(0.02) + FT(0.01) * sin(FT(π) * z / FT(4e3)),
             ρb = (x, y, z) -> FT(0.03) + FT(0.01) * cos(FT(π) * z / FT(4e3)))
        time_step!(model_mis, FT(1))
        @test all(isfinite, Array(interior(model_mis.tracers.ρa)))
        @test all(isfinite, Array(interior(model_mis.tracers.ρb)))
    end

    # A closure holds numbers of the default precision unless it is told otherwise, so a grid of the other precision meets both in one
    # kernel. (On the processor: a GPU solves these columns in local memory, with another sweep.)
    @testset "Columns solved together take a closure of another precision [$Nz levels, $FT]" for Nz in (9, 2, 1), FT in (Float32, Float64)
        other_FT = FT === Float32 ? Float64 : Float32
        grid = RectilinearGrid(CPU(), FT; size=(4, 3, Nz), halo=(3, 3, 1), x=(0, 80), y=(0, 60), z=(0, 200),
                               topology=(Periodic, Periodic, Bounded))
        solver = implicit_diffusion_solver(VerticallyImplicitTimeDiscretization(), grid)
        scratch = ntuple(_ -> similar(solver.t), 4)
        closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), other_FT; ν = 1, κ = 1)
        clock, Δt, scheme = Clock{FT}(time = zero(FT)), FT(8), implicit_step_scheme(nothing)
        # (a flux through the bottom that depends on the field, because without it a column with one level has nothing to solve)
        drag = FieldBoundaryConditions(grid, (Center(), Center(), Center()); bottom = IMEXFluxBoundaryCondition(zero(FT), FT(-2)))
        centers = ntuple(_ -> grid -> CenterField(grid; boundary_conditions = drag), 3)
        for kinds in (centers, (XFaceField, YFaceField, ZFaceField))
            waves() = ntuple(3) do n
                field = kinds[n](grid)
                set!(field, (x, y, z) -> (1 + sin(n * x / 20 + y / 15 + z / 30) / 10) / 2)
            end
            together, by_hand, alone = waves(), waves(), waves()
            foreach(alone) do field
                implicit_step!(field, solver, closure, nothing, Val(1), clock, NamedTuple(), Δt, scheme, nothing, nothing)
            end
            implicit_steps_in_place!(map(field -> (field, Val(1), scheme, nothing), together), solver, scratch, closure, nothing,
                                     clock, NamedTuple(), Δt, nothing)
            # The kernel itself, because columns with one level don't reach it through `implicit_steps_in_place!`
            shared = (; closure, closure_fields = nothing, Δt, clock, model_fields = NamedTuple(), density = nothing)
            columns = map(field -> implicit_step_column(field, Val(1), scheme, nothing), by_hand)
            launch!(CPU(), grid, :xy, _solve_density_weighted_columns_in_place_z!, by_hand, nothing, scratch[1:3], grid,
                    solver.parameters, implicit_step_arguments, shared, columns)
            for n in 1:3
                @test interior(together[n]) == interior(alone[n])
                @test interior(by_hand[n]) == interior(alone[n])
                @test all(isfinite, interior(alone[n])) && (interior(alone[n]) != interior(waves()[n]) || Nz == 1 && kinds !== centers)
            end
        end
    end

    # `_solve_vertical_momentum!` evaluates the vertical RHS on the fly during the forward Thomas
    # sweep while overwriting `(ρw)′` in place. With `damp_vertical=true` (`dˢ⁻ ≠ 0`), `∂z²(ρw)′`
    # reads `(ρw)′` at faces k−1, k, k+1, so the fused sweep must keep prior `(ρw)′` values in
    # registers to match an explicit operator assembly + `solve!` and satisfy `A * (ρw)′ = rhs`.
    # A processor has no local memory for the sweeps. Here it gets some, in groups of one column
    @inline diffusivity_of_level(i, j, k, grid, args...) = 5 + k
    @testset "One sweep for tracers that differ in their fall [$(arch), $(FT), $Nz levels]" for FT in (arch isa CPU ? as_test_float_types(arch) : ()), Nz in (9, 4)
        Nx, Ny = 6, 4
        grid = RectilinearGrid(arch, FT; size=(Nx, Ny, Nz), halo=(3, 3, 3), x=(0, 120), y=(0, 80), z=(0, 180), topology=(Periodic, Periodic, Bounded))
        Δt = FT(8)
        clock = Clock{FT}(time = zero(FT))
        solver = implicit_diffusion_solver(VerticallyImplicitTimeDiscretization(), grid)
        some_field(from, to) = (f = CenterField(grid); parent(f) .= from .+ (to - from) .* rand.(FT); f)
        names = (:c1, :c2, :c3, :c4, :c5, :ρe)
        closure = TKEBasedTurbulenceClosure(FT)
        closure_fields = build_closure_fields(grid, clock, names, NamedTuple(), closure)
        foreach(K -> parent(K) .= 5 .+ rand.(FT), (closure_fields.Kᶜ, closure_fields.Kᵉ))
        density = StageEndDensity(some_field(FT(1), FT(1.1)), some_field(FT(1), FT(1.1)), some_field(FT(1), FT(1.1)))

        # The limit is 0.3 * 20 m / 8 s = 0.75 m/s. The wind stays below it, and four tracers fall faster in a few cells
        limit = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.3))
        limit.Δt[] = Δt
        scheme = implicit_step_scheme(WENO(FT; order=5, time_discretization=limit))
        wind = ZFaceField(grid)
        parent(wind) .= FT(0.2) .* (rand.(FT) .- FT(0.5))
        falls = ntuple(_ -> ZFaceField(grid), 4)
        falling(w) = (; w = OutflowEnabledVelocity(SumOfArrays{2}(wind, w)))
        velocities = ((; w = wind), map(falling, falls)..., (; w = wind))
        function fall_fast_at!(places...)
            foreach(w -> parent(w) .= 0, falls)
            foreach(((n, i, j, k),) -> falls[n][i, j, k] = -3, places)
        end

        # The fastest falls of each line of 32 cells, as the kernel of the fall speeds leaves them (`F210`). `scale` below one plants a fault
        function bounds_of_falls(scale = 1)
            words = LineWords{1}(CPU(), grid)
            for k in 1:(Nz + 1), j in 1:Ny
                store_line_word!(words, Val(1), 1, j, k, pack_bounds(map(w -> FT(scale) * maximum(abs(w[i, j, k]) for i in 1:Nx), falls)))
            end
            return FastestFalls{4, 1}(words), falls
        end

        starts, tendencies = ntuple(_ -> some_field(FT(-1), FT(2)), 6), ntuple(_ -> some_field(FT(-0.1), FT(0.1)), 6)
        function solutions(bounds = nothing; in_place = false, aliased = false, windowed = false, velocities = velocities, closure = closure, closure_fields = closure_fields, number_type = FT)
            fields = map(start -> (f = CenterField(grid, number_type); parent(f) .= aliased || in_place ? parent(start) : NaN; f), starts)
            # a field whose array has another type than the others
            windowed && (fields = Base.setindex(fields, CenterField(grid; indices = (1:Nx, 1:Ny, :)), 1))
            requests = ntuple(6) do n
                request = (fields[n], Val(n), scheme, velocities[n])
                return in_place ? request : (request..., RK3RHS(aliased ? fields[n] : starts[n], tendencies[n], Δt))
            end
            # (the marks go to the first scratch array, and nothing may change behind its end)
            guarded = fill(FT(7), length(solver.t) + 6Nx * Ny)
            GC.@preserve guarded begin
                scratch = (unsafe_wrap(Array, pointer(guarded), size(solver.t)), ntuple(_ -> fill!(similar(solver.t), 7), 3)...)
                Base.invokelatest(implicit_steps_in_place!, requests, solver, scratch, closure, closure_fields, clock, NamedTuple(), Δt, density, bounds)
                marks = copy(first(scratch))
            end
            @test all(==(7), guarded[length(solver.t)+1:end])
            return map(f -> Array(interior(f)), fields), marks
        end
        same_bits(a, b) = all(map((x, y) -> all(isequal.(x, y)), a, b))      # NaN equals NaN, and 0 isn't -0

        equations = Breeze.CompressibleEquations
        @eval Oceananigans.Solvers column_scratch_width(::CPU, grid, slots, Nz = size(grid, 3)) = 1
        together(on) = equations.SHARES_SWEEP_WITHOUT_ADVECTION[] = on
        # `marked`: columns with a mark in the first five fields, which have a diffusivity in common, and `marked_alone` in the sixth
        function compare(; marked, marked_alone = 0, sharing = 5, options...)
            together(false); today, scratch_of_today = solutions(; options...)
            together(true)
            for switches in ("", "F209", "F213", "F209,F213"), bounds in (nothing, bounds_of_falls())
                new, marks = withenv(() -> solutions(bounds; options...), "AEOLUS_INFRA_ENABLE" => switches)
                @test same_bits(new, today)
                count_marks(levels) = (count(==(1), marks[:, :, levels]), count(==(0), marks[:, :, levels]))
                # `nothing`: no marks were made
                @test isnothing(marked) ? isequal(marks, scratch_of_today) : count_marks(1:sharing) == (marked, sharing * Nx * Ny - marked)
                isnothing(marked) || sharing == 6 || @test occursin("F213", switches) ? count_marks(6:6) == (marked_alone, Nx * Ny - marked_alone) : all(==(7), marks[:, :, 6])
            end
        end
        try
            if Nz < 6      # each of the six fields would need a level for its marks
                fall_fast_at!((1, 2, 3, 4))
                compare(marked = nothing)
            else
                fall_fast_at!((1, 2, 3, 4), (2, 5, 1, 7), (2, 5, 1, 6), (4, 6, 4, 2))
                compare(marked = 3)                                   # the second one twice in a column
                together(true)
                @test_logs (:debug, "One sweep without implicit advection") min_level=Base.CoreLogging.Debug match_mode=:any solutions()
                # one question for all fields: each of the four falls has its bound, and a bound that is too small is noticed
                for switches in ("", "F209,F213,F214")
                    logs, _ = withenv(() -> collect_test_logs(() -> solutions(bounds_of_falls()); min_level=Base.CoreLogging.Debug), "AEOLUS_INFRA_ENABLE" => switches)
                    question = only(filter(log -> log.message == "Marks from the fastest falls", logs)).kwargs
                    @test question[:one_wind] && question[:same_limit] && question[:falling] == question[:bounded] == 4
                    @test !same_bits(first(withenv(() -> solutions(bounds_of_falls(0.1)), "AEOLUS_INFRA_ENABLE" => switches)), first(solutions()))
                end
                fall_fast_at!((1, 1, 1, 1))                           # only through the ground
                compare(marked = 1)
                fall_fast_at!((2, 4, 2, Nz + 1))                      # only through the lid
                compare(marked = 1)
                fall_fast_at!()
                compare(marked = 0)
                falls[3][3, 3, 3] = NaN
                compare(marked = 1)
                # new speeds between two solves, as from `set!` between two steps
                fall_fast_at!((1, 2, 2, 5))
                compare(marked = 1)
                compare(marked = 1, windowed = true)
                wind[1, 2, 5] = 2
                compare(marked = 6, marked_alone = 1)                 # the column (1, 2) in all five
                # Without diffusion at a face, the velocity decides the sign of an entry, and that the sign of a zero in the solution
                fall_fast_at!()
                parent(wind) .= FT(-0.1)
                foreach(I -> closure_fields.Kᶜ[I...] = 0, ((3, 1, 4), (5, 3, Nz)))
                foreach((starts..., tendencies...)) do f
                    parent(f)[:, :, 1:2:end] .= -zero(FT)
                end
                compare(marked = 10)
                closure_fields.Kᵉ[2, 2, 5] = 0
                compare(marked = 10, marked_alone = 1)
                closure_fields.Kᵉ[2, 2, 5] = NaN      # a doubt for the sweep that asks once, and no zero for the other one
                together(false); today, _ = solutions()
                together(true)
                for (switches, marked_alone) in (("F213", 0), ("F209,F213", 1))
                    new, marks = withenv(solutions, "AEOLUS_INFRA_ENABLE" => switches)
                    @test same_bits(new, today) && count(==(1), marks[:, :, 6]) == marked_alone
                end
                # the second solve would read what the first one has written, so nothing changes for these
                compare(marked = nothing, aliased = true)
                compare(marked = nothing, in_place = true)
                # What a sweep in local memory can't solve is solved as before: with a diffusivity that Oceananigans doesn't know to be independent of
                # the solution, also if only one field has it, and with another type of number than the grid's. (Six falls, so that no two fields have
                # the same system)
                six_falls = Base.setindex(velocities, falling(ZFaceField(grid)), 6)
                of_one_field = NamedTuple{names}((ntuple(_ -> FT(5), 5)..., some_field(FT(5), FT(6))))
                for (κ, options) in ((some_field(FT(5), FT(6)), (;)), (of_one_field, (;)), (diffusivity_of_level, (; discrete_form = true, loc = (Center, Center, Face))), (FT(5), (;)))
                    diffusion = with_tracers(names, VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), FT; κ, ν = 5, options...))
                    compare(marked = κ isa Number ? 0 : nothing, sharing = 6, velocities = six_falls, closure = diffusion, closure_fields = build_closure_fields(grid, clock, names, NamedTuple(), diffusion))
                end
                compare(marked = nothing, number_type = FT === Float64 ? Float32 : Float64)
                # Two with one fall have one matrix. With `F214` they get marks and a sweep without the fall, which divides like the solve that it replaces.
                # `marked`: all marks with `F214`, and with `F213`, too
                function compare_one_matrix(velocities; marked)
                    together(false); today, _ = solutions(; velocities)
                    together(true)
                    for switches in ("F214", "F213,F214", "F209,F214", "F209,F213,F214"), bounds in (nothing, bounds_of_falls())
                        new, marks = withenv(() -> solutions(bounds; velocities), "AEOLUS_INFRA_ENABLE" => switches)
                        @test same_bits(new, today)
                        @test count(==(1), marks) == marked[occursin("F213", switches) ? 2 : 1]
                    end
                end
                foreach(K -> parent(K) .= 5 .+ rand.(FT), (closure_fields.Kᶜ, closure_fields.Kᵉ))
                # fields 3 and 4 have `falls[2]`. Of the other four, one would be alone in a batch, so nobody else gets marks
                one_pair = Base.setindex(velocities, velocities[3], 4)
                fall_fast_at!((2, 5, 1, 7), (4, 6, 4, 2), (1, 1, 1, 3))
                compare_one_matrix(one_pair; marked = (2, 2))
                # 2 and 3 have `falls[1]`, 4 and 5 `falls[3]`. The first and the last are alone, and take part with `F213`
                two_pairs = Base.setindex(Base.setindex(velocities, velocities[2], 3), velocities[4], 5)
                fall_fast_at!((1, 2, 2, 5), (3, 2, 2, 5), (3, 4, 4, 1))
                compare_one_matrix(two_pairs; marked = (6, 6))
                fall_fast_at!()
                closure_fields.Kᶜ[3, 1, 4] = 0                        # a zero beside the diagonal for the first five
                compare_one_matrix(one_pair; marked = (2, 2))
                compare_one_matrix(two_pairs; marked = (4, 5))
                # two with the same fall are solved together before, and of the four that are left one would be alone in a batch
                @test_logs (:warn, r"NOT solved with one sweep") match_mode=:any compare(marked = nothing, velocities = Base.setindex(velocities, velocities[4], 5))
            end
        finally
            together(false)
            Base.delete_method(which(Oceananigans.Solvers.column_scratch_width, Tuple{CPU, Any, Any, Any}))
            Base.delete_method(which(Oceananigans.Solvers.column_scratch_width, Tuple{CPU, Any, Any}))
        end
    end

    @testset "Fused vertical solve matches explicit RHS + solve [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        z_faces = FT[0, 500, 1200, 2100, 3200, 4500, 6000, 7800, 10000]
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=z_faces)

        damping = ThermalDivergenceDamping(coefficient=FT(0.05), damp_vertical=true)
        sponge = UpperSponge(depth=FT(3000), damping_rate=FT(0.02))
        td = SplitExplicitTimeDiscretization(substeps=4; damping, sponge)
        dynamics = CompressibleDynamics(td; reference_potential_temperature=300)
        model = AtmosphereModel(grid; dynamics)
        set!(model; θ=300, u=0, ρ=model.dynamics.reference_state.density)

        substepper = model.timestepper.substepper

        # `dˢ⁻ ≠ 0` makes any in-place read-after-write hazard on `(ρw)′` immediately observable.
        ω = FT(substepper.forward_weight)
        dᵐ⁺, dˢ⁻ = implicit_damping_factors(substepper.damping, ω, grid, FT)
        @test dˢ⁻ != 0

        Δτ = FT(1.5)
        δτᵐ⁺ = ω * Δτ
        δτˢ⁻ = (1 - ω) * Δτ
        g = FT(model.thermodynamic_constants.gravitational_acceleration)
        prepare_acoustic_cache!(substepper, model)
        factor_vertical_solver!(substepper, grid, model.dynamics, model.thermodynamic_constants, δτᵐ⁺)

        # Seed non-trivial perturbations so every RHS term (PGF, buoyancy, vertical damping, sponge) is active.
        set!(substepper.density_perturbation, (x, y, z) -> FT(1e-3) * sinpi(2x / 8kilometers) * cospi(z / 10000))
        set!(substepper.density_predictor, (x, y, z) -> FT(1.2e-3) * cospi(2y / 8kilometers) * sinpi(z / 10000))
        set!(substepper.density_potential_temperature_perturbation, (x, y, z) -> FT(0.2) * sinpi(2x / 8kilometers) * sinpi(z / 10000))
        set!(substepper.density_potential_temperature_predictor, (x, y, z) -> FT(0.25) * cospi(2y / 8kilometers) * cospi(z / 10000))
        set!(substepper.slow_vertical_momentum_tendency, (x, y, z) -> FT(1e-2) * sinpi(z / 10000))
        set!(substepper.momentum_perturbation.w, (x, y, z) -> FT(0.3) * sinpi(z / 10000) * (1 + FT(0.2) * sinpi(2x / 8kilometers)))

        # Independently assemble the explicit face-level RHS from the discrete vertical operators
        Nx, Ny, Nz = size(grid)
        Δzᶜ = diff(z_faces)
        zᶜ = (z_faces[1:end-1] .+ z_faces[2:end]) ./ 2
        Δzᶠ = diff(zᶜ)
        ρ′ = Array(interior(substepper.density_perturbation))
        ρ′★ = Array(interior(substepper.density_predictor))
        ρθ′ = Array(interior(substepper.density_potential_temperature_perturbation))
        ρθ′★ = Array(interior(substepper.density_potential_temperature_predictor))
        ρw′ = Array(interior(substepper.momentum_perturbation.w))
        C = Array(interior(substepper.linearization_pressure_coefficient))
        Gˢρw = Array(interior(substepper.slow_vertical_momentum_tendency))
        γ = Array(interior(substepper.sponge.damping_profile))
        fw = substepper.vertical_momentum_tendency_factor
        half = one(FT) / 2

        source_values = zeros(FT, Nx, Ny, Nz + 1)
        for j in 1:Ny, i in 1:Nx, k in 2:Nz
            ∂zP★ = (C[i, j, k] * ρθ′★[i, j, k] - C[i, j, k - 1] * ρθ′★[i, j, k - 1]) * inv(Δzᶠ[k - 1])
            ∂zPˢ⁻ = (C[i, j, k] * ρθ′[i, j, k] - C[i, j, k - 1] * ρθ′[i, j, k - 1]) * inv(Δzᶠ[k - 1])
            Gρwᵖ = δτˢ⁻ * ∂zPˢ⁻ + δτᵐ⁺ * ∂zP★
            Gρwᵇ = g * (δτˢ⁻ * half * (ρ′[i, j, k - 1] + ρ′[i, j, k]) +
                        δτᵐ⁺ * half * (ρ′★[i, j, k - 1] + ρ′★[i, j, k]))
            ∂z⁺ = (ρw′[i, j, k + 1] - ρw′[i, j, k]) * inv(Δzᶜ[k])
            ∂z⁻ = (ρw′[i, j, k] - ρw′[i, j, k - 1]) * inv(Δzᶜ[k - 1])
            Gρwᵈ = - dˢ⁻ * (∂z⁺ - ∂z⁻) * inv(Δzᶠ[k - 1])
            Gρwˢ = abs(δτˢ⁻) * γ[1, 1, k] * ρw′[i, j, k]
            source_values[i, j, k] = ρw′[i, j, k] + Δτ * fw * Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ
        end

        source_term = ZFaceField(grid)
        interior(source_term) .= on_architecture(arch, source_values)
        ρw′₀ = ZFaceField(grid)
        solve!(ρw′₀, substepper.vertical_solver, source_term)

        solver = substepper.vertical_solver
        ρw′_before = Array(parent(substepper.momentum_perturbation.w))
        launch!(architecture(grid), grid, :xy,
                _solve_vertical_momentum!,
                substepper.momentum_perturbation.w,
                substepper.density_predictor,
                substepper.density_potential_temperature_predictor,
                substepper.density_perturbation,
                substepper.density_potential_temperature_perturbation,
                solver.factors.a, solver.factors.β, solver.t,
                grid, model.dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
                substepper.linearization_pressure_coefficient, g, dˢ⁻,
                substepper.vertical_momentum_tendency_factor,
                substepper.slow_vertical_momentum_tendency,
                substepper.sponge)

        solved = Array(interior(substepper.momentum_perturbation.w))
        if arch isa CPU
            @test solved == Array(interior(ρw′₀))
        else
            @test isapprox(solved, Array(interior(ρw′₀)); rtol=8eps(FT), atol=8eps(FT))
        end

        # Fused Step C + Step D reproduces separate `_solve_vertical_momentum!` + `_post_solve_recovery!` bitwise.
        ρ′_ref  = deepcopy(substepper.density_perturbation)
        ρθ′_ref = deepcopy(substepper.density_potential_temperature_perturbation)
        ρw′_fused = deepcopy(substepper.momentum_perturbation.w)
        avg_w_ref = ZFaceField(grid); fill!(avg_w_ref, FT(-7))
        avg_w_fused = ZFaceField(grid); fill!(avg_w_fused, FT(-7))
        ρ′_fused = deepcopy(substepper.density_perturbation)
        ρθ′_fused = deepcopy(substepper.density_potential_temperature_perturbation)
        ρθ′_before = deepcopy(ρθ′_fused)
        ρθ′_next = deepcopy(ρθ′_fused)

        launch!(architecture(grid), grid, :xyz, _post_solve_recovery!,
                ρ′_ref, ρθ′_ref, substepper.momentum_perturbation.w,
                substepper.momentum_perturbation.u, substepper.momentum_perturbation.v,
                substepper.density_predictor, substepper.density_potential_temperature_predictor,
                avg_w_ref, grid, model.dynamics, δτᵐ⁺, substepper.linearization_potential_temperature, true)

        # Reset ρw′ to its pre-solve values before running the fused kernel.
        copyto!(parent(ρw′_fused), on_architecture(arch, ρw′_before))
        launch!(architecture(grid), grid, :xy, _solve_vertical_momentum_and_recover!,
                ρ′_fused, ρθ′_fused, ρθ′_next, ρw′_fused, avg_w_fused,
                substepper.density_predictor, substepper.density_potential_temperature_predictor,
                solver.factors.a, solver.factors.β, solver.t,
                grid, model.dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
                substepper.linearization_potential_temperature,
                substepper.linearization_pressure_coefficient, g, dˢ⁻,
                substepper.vertical_momentum_tendency_factor,
                substepper.slow_vertical_momentum_tendency,
                substepper.sponge, true)

        @test Array(interior(ρw′_fused)) == Array(interior(substepper.momentum_perturbation.w))
        @test Array(interior(ρ′_fused))  == Array(interior(ρ′_ref))
        @test Array(interior(ρθ′_next)) == Array(interior(ρθ′_ref))
        @test Array(interior(ρθ′_fused)) == Array(interior(ρθ′_before)) # the value before this substep, for its damping
        @test Array(interior(avg_w_fused))[:, :, 1:Nz] == Array(interior(avg_w_ref))[:, :, 1:Nz]

        # Independently verify the tridiagonal linear-system residual A * (ρw)′ ≈ rhs on an interior column
        i₀, j₀ = 3, 4
        θᴸ = substepper.linearization_potential_temperature
        Cᴸ = substepper.linearization_pressure_coefficient
        params = (θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, substepper.sponge, model.dynamics)
        a = @allowscalar [get_coefficient(i₀, j₀, k, grid, AcousticTridiagLower(), nothing, ZDirection(), params...) for k in 1:Nz-1]
        b = @allowscalar [get_coefficient(i₀, j₀, k, grid, AcousticTridiagDiagonal(), nothing, ZDirection(), params...) for k in 1:Nz]
        c = @allowscalar [get_coefficient(i₀, j₀, k, grid, AcousticTridiagUpper(), nothing, ZDirection(), params...) for k in 1:Nz-1]
        x = solved[i₀, j₀, 1:Nz]
        Ax = [b[k] * x[k] + (k > 1 ? a[k - 1] * x[k - 1] : zero(FT)) + (k < Nz ? c[k] * x[k + 1] : zero(FT)) for k in 1:Nz]
        @test isapprox(Ax, source_values[i₀, j₀, 1:Nz]; rtol=16eps(FT), atol=16eps(FT))
        @test !any(isnan, Array(parent(substepper.momentum_perturbation.w)))
        Oceananigans.defaults.FloatType = old_FT
    end

    @testset "Fused adaptive-implicit Step B matches explicit predictor + solve [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        z_faces = FT[0, 500, 1200, 2100, 3200, 4500, 6000, 7800, 10000]
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=z_faces)

        advection = WENO(FT; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5)))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=4);
                                        reference_potential_temperature=300)
        model = AtmosphereModel(grid; dynamics, advection)
        set!(model; θ=(x, y, z) -> FT(300) + FT(5) * sinpi(z / 10000),
                    u=FT(1), w=(x, y, z) -> FT(400) * sinpi(z / 10000),
                    ρ=model.dynamics.reference_state.density)

        assert_fused_implicit_predictor_parity(model, advection, FT(1.5))
        Oceananigans.defaults.FloatType = old_FT
    end

    @testset "Direct DirectDivergenceDamping [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT

        # Construction + propagation through the split-explicit time discretization.
        @test DirectDivergenceDamping().coefficient isa FT
        td0 = SplitExplicitTimeDiscretization(damping=DirectDivergenceDamping(coefficient=0.2))
        @test td0.damping isa DirectDivergenceDamping
        @test td0.damping.coefficient ≈ FT(0.2)

        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 8kilometers))

        # Direct 3-D divergence damping: forms ∇·(ρ𝐮)′ explicitly rather than via the (ρθ)′ proxy.
        td = SplitExplicitTimeDiscretization(substeps=8, damping=DirectDivergenceDamping(coefficient=FT(0.5)))
        dynamics = CompressibleDynamics(td; reference_potential_temperature=300)
        model = AtmosphereModel(grid; advection=WENO(), dynamics)

        ref = model.dynamics.reference_state
        # Seed a horizontally divergent momentum perturbation for the damping to act on.
        set!(model; θ=300, u=(x, y, z) -> FT(0.1) * sinpi(2x / 8kilometers), qᵗ=0, ρ=ref.density)

        simulation = Simulation(model; Δt=6, stop_iteration=3, verbose=false)
        run!(simulation)

        @test model.clock.iteration == 3
        @test !any(isnan, parent(model.momentum.ρu))
        @test !any(isnan, parent(model.dynamics.dry_density))
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### Test acoustic upper sponge
    #####

    @testset "UpperSponge coefficients [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 100), y=(0, 100), z=(0, 8000))

        damping_rate = FT(0.2)
        depth = FT(2000)
        δτᵐ⁺ = FT(3)
        δτˢ⁻ = FT(2)
        old_ρw = ZFaceField(grid)
        set!(old_ρw, FT(4))

        # The substep kernels read a precomputed γ profile, so the helpers need the materialized
        # form the `AcousticSubstepper` constructor would build.
        sponge = materialize_sponge(grid, UpperSponge(damping_rate=damping_rate, depth=depth, ramp=LinearRamp()))

        bottom_diag, lid_diag, lid_rhs = @allowscalar begin
            sponge_term_diag(1, 1, 1, grid, sponge, δτᵐ⁺),
            sponge_term_diag(1, 1, grid.Nz + 1, grid, sponge, δτᵐ⁺),
            sponge_rhs(1, 1, grid.Nz + 1, grid, sponge, δτˢ⁻, old_ρw)
        end

        @test bottom_diag == 0
        @test lid_diag ≈ δτᵐ⁺ * damping_rate
        @test lid_rhs ≈ δτˢ⁻ * damping_rate * FT(4)
        @test sponge_term_diag(1, 1, grid.Nz + 1, grid, nothing, δτᵐ⁺) == 0
        @test @allowscalar sponge_rhs(1, 1, grid.Nz + 1, grid, nothing, δτˢ⁻, old_ρw) == 0
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### `GaussianRamp` is deliberately NOT clamped at the layer base: its weak tail below the
    ##### nominal layer is what keeps a long mountain-wave integration from retaining a far-field
    ##### residual. The clamped ramps must stay clamped.
    #####

    @testset "Sponge ramp shapes [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        Oceananigans.defaults.FloatType = FT
        H = FT(20000)
        depth = FT(5000)

        for ramp in (CubicRamp(), Sin2Ramp(), LinearRamp())
            @test ramp(H, H, depth) ≈ 1                     # full strength at the lid
            @test ramp(H - depth, H, depth) == 0            # exactly zero at the base
            @test ramp(H - 2depth, H, depth) == 0            # and clamped below it
        end

        gaussian = GaussianRamp()
        @test gaussian(H, H, depth) ≈ 1
        @test gaussian(H - depth, H, depth) ≈ exp(-one(FT))  # e⁻¹ one depth down, not zero
        @test 0 < gaussian(H - 2depth, H, depth) < FT(0.02)  # weak, but a real tail
        @test gaussian(H - 3depth, H, depth) > 0
        # Monotone increasing toward the lid, like the others.
        @test gaussian(H - depth, H, depth) > gaussian(H - 2depth, H, depth)
    end

    #####
    ##### The sponge must damp the TOTAL vertical momentum ρw = ρwᴸ + (ρw)′, not only the acoustic
    ##### perturbation. `(ρw)′` measures the change over an RK stage, so a sponge that sees only the
    ##### perturbation leaves a quasi-steady gravity wave untouched — the absorbing layer becomes a
    ##### no-op and upgoing waves reflect off the lid. The stage-entry half of the damping therefore
    ##### rides in the slow tendency Gˢρw; check that it is there, and that it vanishes at rest.
    #####

    @testset "UpperSponge damps stage-entry ρw via Gˢρw [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 16), halo=(5, 5, 5),
                               x=(0, 1kilometers), y=(0, 1kilometers), z=(0, 8kilometers),
                               topology=(Periodic, Periodic, Bounded))

        damping_rate = FT(0.2)
        depth = FT(4kilometers)
        ramp = LinearRamp()
        sponge = UpperSponge(; damping_rate, depth, ramp)   # skeleton, for the discretization below
        materialized = materialize_sponge(grid, sponge)     # what the kernels actually see
        ρw_value = FT(3)

        ρwᴸ = ZFaceField(grid)
        set!(ρwᴸ, ρw_value)

        @allowscalar begin
            @test sponge_slow_tendency(1, 1, 1, grid, materialized, ρwᴸ, 1) == 0                # below the layer
            @test sponge_slow_tendency(1, 1, grid.Nz + 1, grid, materialized, ρwᴸ, 1) ≈ -damping_rate * ρw_value
            @test sponge_slow_tendency(1, 1, grid.Nz + 1, grid, nothing, ρwᴸ, 1) == 0
            # `Gˢρw` is scaled by the signed Δτ, so backward integration flips the sign here to
            # stay dissipative rather than amplifying.
            @test sponge_slow_tendency(1, 1, grid.Nz + 1, grid, materialized, ρwᴸ, -1) ≈ damping_rate * ρw_value
        end

        # The precomputed profile must reproduce the ramp exactly at every face it is read at.
        # This is a height-coordinate grid, so the reference coordinate `r` is just `z`.
        @allowscalar begin
            face_z = znodes(grid, Face())
            @test all(materialized.damping_profile[1, 1, k] ≈ damping_rate * ramp(face_z[k], grid.Lz, depth)
                      for k in 1:(size(grid, 3) + 1))
        end

        # Assemble Gˢρw with and without the sponge from an otherwise identical state: the
        # difference must be exactly the Rayleigh damping of the stage-entry momentum.
        function balanced_model(sponge)
            td = SplitExplicitTimeDiscretization(; substeps=4, sponge)
            model = AtmosphereModel(grid; dynamics=CompressibleDynamics(td; reference_potential_temperature=300))
            set!(model; θ=300, u=0, qᵗ=0, ρ=model.dynamics.reference_state.density)
            return model
        end

        function assembled_slow_tendency(model, ρw)
            set!(model.momentum.ρw, ρw)
            substepper = model.timestepper.substepper
            assemble_slow_vertical_momentum_tendency!(substepper, model, 1)
            return Array(interior(substepper.slow_vertical_momentum_tendency, 1, 1, :))
        end

        sponge_model = balanced_model(sponge)
        unsponged_model = balanced_model(nothing)

        Gˢρw_sponge = assembled_slow_tendency(sponge_model, ρw_value)
        Gˢρw_none = assembled_slow_tendency(unsponged_model, ρw_value)

        # Faces 2:Nz are the assembled interior (face 1 is pinned by the `k > 1` gate; the lid face
        # Nz+1 lies outside the `:xyz` launch and is pinned in the tridiag RHS).
        z_faces = znodes(grid, Face())
        damped_faces = 0
        for k in 2:size(grid, 3)
            γ = damping_rate * ramp(z_faces[k], grid.Lz, depth)
            @test Gˢρw_sponge[k] - Gˢρw_none[k] ≈ -γ * ρw_value atol=1e-4 * damping_rate * ρw_value
            γ > 0 && (damped_faces += 1)
        end
        @test damped_faces ≥ 4  # the layer really covers part of the column

        # At rest (ρwᴸ = 0) the sponge contributes nothing, so a balanced state stays balanced.
        @test assembled_slow_tendency(sponge_model, 0) ≈ assembled_slow_tendency(unsponged_model, 0)
    end

    #####
    ##### A `mask` extends the same implicit damping horizontally (e.g. over a nested model's lateral
    ##### relaxation zone): γ = rate × max(ramp(z), mask(x, y, z)).
    #####

    @testset "Masked UpperSponge damping profile [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 6, 8), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 4kilometers), z=(0, 8kilometers),
                               topology=(Bounded, Periodic, Bounded))
        damping_rate = FT(0.2)
        depth = FT(2kilometers)
        wall_mask(x, y, z) = x < 2000 ? one(x) : zero(x)
        sponge = materialize_sponge(grid, UpperSponge(; damping_rate, depth, ramp=LinearRamp(), mask=wall_mask))
        γ = Array(interior(sponge.damping_profile))
        @test size(γ) == (8, 6, 9)
        @test all(γ[1:2, :, 1] .≈ damping_rate)             # inside the mask, all the way down
        @test all(γ[3:8, :, 1] .== 0)                       # outside the mask and below the lid layer
        @test all(γ[3:8, :, 9] .≈ damping_rate)             # the lid layer is unchanged
        @test sponge.mask === nothing                       # the closure stays on the host

        # On a terrain-following LatitudeLongitudeGrid the mask sees (λ, φ, z) in degrees.
        z_faces = Breeze.TerrainFollowingDiscretization.TerrainFollowingVerticalDiscretization(
            collect(range(0, 8kilometers, length=9)); formulation=Breeze.TerrainFollowingDiscretization.LinearDecay())
        ll = LatitudeLongitudeGrid(arch; size=(16, 16, 8), halo=(5, 5, 5), longitude=(-1, 1), latitude=(-1, 1),
                                   z=z_faces, topology=(Bounded, Bounded, Bounded))
        Breeze.TerrainFollowingDiscretization.materialize_terrain!(ll, (λ, φ) -> 200 * exp(-(λ^2 + φ^2) / 0.1))
        west_wall(λ, φ, z) = λ < -0.75 ? one(λ) : zero(λ)
        ll_sponge = materialize_sponge(ll, UpperSponge(; damping_rate, depth, ramp=LinearRamp(), mask=west_wall))
        γˡˡ = Array(interior(ll_sponge.damping_profile))
        @test all(γˡˡ[1:2, :, 1] .≈ damping_rate)
        @test all(γˡˡ[3:16, :, 1] .== 0)
        @test all(γˡˡ[:, :, 9] .≈ damping_rate)
    end

    #####
    ##### Implicit damping is unconditionally stable: a damping rate far above 2.5/Δt (the explicit
    ##### RK3 limit) must still monotonically drain ρw instead of blowing up.
    #####

    @testset "UpperSponge is stable for rate × Δt ≫ 1 [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 16), halo=(5, 5, 5),
                               x=(0, 80kilometers), y=(0, 80kilometers), z=(0, 8kilometers),
                               topology=(Periodic, Periodic, Bounded))

        function maximum_w_after(sponge; Δt = 20, steps = 5)
            td = SplitExplicitTimeDiscretization(; sponge)
            model = AtmosphereModel(grid; dynamics=CompressibleDynamics(td; reference_potential_temperature=300))
            set!(model; θ=300, qᵗ=0, ρ=model.dynamics.reference_state.density,
                 w=(x, y, z) -> sin(π * z / 8000) * sin(2π * x / 80000))
            for _ in 1:steps
                time_step!(model, Δt)
            end
            return maximum(abs, interior(model.velocities.w))
        end

        everywhere(x, y, z) = one(x)
        # rate × Δt = 20, eight times the explicit RK3 limit of ≈2.5
        w_sponge = maximum_w_after(UpperSponge(; damping_rate=1, depth=1kilometers, mask=everywhere))
        w_free = maximum_w_after(nothing)
        @test isfinite(w_sponge)
        @test w_sponge < FT(0.05)       # from max|w| ≈ 0.92
        @test w_sponge < w_free / 5
    end

    #####
    ##### Test explicit time stepping default
    #####

    @testset "Default time stepper for ExplicitTimeStepping [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))

        dynamics = CompressibleDynamics(ExplicitTimeStepping())
        model = AtmosphereModel(grid; dynamics)

        @test model.timestepper isa SSPRungeKutta3
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### CompressibleDynamics show methods
    #####

    @testset "CompressibleDynamics show methods" begin
        old_FT = Oceananigans.defaults.FloatType
        # Pre-materialization
        dynamics = CompressibleDynamics()
        s = sprint(show, dynamics)
        @test occursin("CompressibleDynamics", s)
        @test occursin("ExplicitTimeStepping", s)
        @test occursin("not materialized", s)

        # With split-explicit
        td = SplitExplicitTimeDiscretization(substeps=8)
        dynamics2 = CompressibleDynamics(td; reference_potential_temperature=300)
        s2 = sprint(show, dynamics2)
        @test occursin("SplitExplicitTimeDiscretization", s2)
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### ExnerReferenceState construction and show
    #####

    @testset "ExnerReferenceState [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 10000),
                               topology=(Periodic, Periodic, Bounded))
        constants = ThermodynamicConstants(FT)

        @testset "Construction and basic properties" begin
            ref = ExnerReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
            @test ref isa ExnerReferenceState
            @test eltype(ref) == FT
            @test ref.base_pressure == FT(101325)
            @test ref.surface_potential_temperature == FT(300)

            # Pressure should decrease monotonically
            for k in 2:grid.Nz
                pᵏ = @allowscalar ref.pressure[1, 1, k]
                pᵏ⁻¹ = @allowscalar ref.pressure[1, 1, k-1]
                @test pᵏ < pᵏ⁻¹
            end
        end

        @testset "show/summary" begin
            ref = ExnerReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
            s = sprint(show, ref)
            @test occursin("ExnerReferenceState", s)
            @test occursin("p₀", s)
        end

        @testset "surface_density" begin
            ref = ExnerReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
            ρ₀ = surface_density(ref)
            @test ρ₀ > 0
            @test ρ₀ isa FT
        end

        @testset "Function-valued θ₀" begin
            g = constants.gravitational_acceleration
            θ_func(z) = FT(300) * exp(FT(1e-4) * z / g)
            ref = ExnerReferenceState(grid, constants; base_pressure=100000, potential_temperature=θ_func)
            @test ref isa ExnerReferenceState

            # Pressure should still decrease monotonically
            for k in 2:grid.Nz
                pᵏ = @allowscalar ref.pressure[1, 1, k]
                pᵏ⁻¹ = @allowscalar ref.pressure[1, 1, k-1]
                @test pᵏ < pᵏ⁻¹
            end
        end
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### SlowDynamics
    #####

    @testset "SlowDynamics [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 100), y=(0, 100), z=(0, 1000))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature=300)
        model = AtmosphereModel(grid; advection=WENO(), dynamics)
        ref = model.dynamics.reference_state
        set!(model; θ=300, u=0, qᵗ=0, ρ=ref.density)

        @testset "SlowDynamics" begin
            slow = SlowDynamics(model.dynamics)
            @test x_pressure_gradient(1, 1, 1, grid, slow) == 0
            @test y_pressure_gradient(1, 1, 1, grid, slow) == 0
            @test z_pressure_gradient(1, 1, 1, grid, slow) == 0
            @test buoyancy_forceᶜᶜᶜ(1, 1, 1, grid, slow) == 0
            @test continuity_density(slow) === model.dynamics.dry_density
        end
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### CompressibleDynamics without reference state (ExplicitTimeStepping)
    #####

    @testset "CompressibleDynamics without reference state [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 4000), y=(0, 4000), z=(0, 4000))

        # Explicitly disable the reference (the default now builds one on every grid) to exercise
        # the full-pressure PGF/buoyancy path.
        dynamics = CompressibleDynamics(; reference_state=nothing)
        model = AtmosphereModel(grid; advection=WENO(), dynamics)

        set!(model; θ=300, u=0, qᵗ=0, ρ=FT(1.2))
        simulation = Simulation(model; Δt=0.1, stop_iteration=3, verbose=false)
        run!(simulation)

        @test model.clock.iteration == 3
        @test !any(isnan, parent(model.dynamics.dry_density))
        @test model.dynamics.reference_state === nothing
        Oceananigans.defaults.FloatType = old_FT
    end

end

#####
##### The linearized pressure coefficient is the slope of the equation of state
#####

# Cᴸ must be the slope ∂p/∂(ρθ), at fixed dry density and composition, of the equation of state the
# core closes with: finite differences of p = ρ Rᵐ T through the core's own inversion, in dry and
# moist cells, for every temperature solver. In cloud the adjustment diagnoses the partition, and
# the pressure the core re-diagnoses is the adjusted one: there Cᴸ is its slope along the loop's
# flux, so that compressing every density and ρθ together, at fixed θ and mixing ratios, changes p
# by Cᴸ (θᴸ + Λᴴ) ρᵈ′. That is less than at a held partition, because the compressed air evaporates
# condensate.
# Every temperature solver compiles a model of its own. The converged Newton solver, the default and
# the only one whose sensitivities are those at the root, and the closed-form inversion (`nothing`)
# run by default; the sensitivities of every solver are checked pointwise in "Density inversion
# sensitivity" of `liquid_ice_potential_temperature.jl`.
linearization_solvers(FT) = test_sweep((NewtonSolver(FT), temperature_solver_variants(FT)[1:end-1]...); representatives = 2)

@testset "Linearized pressure coefficient is the slope of the equation of state [$FT, $(nameof(typeof(κ̂))), $(summary(temperature_solver))]" for FT in test_float_types(),
        κ̂ in (VaporEquivalentExponent(), DryExponent()),
        temperature_solver in linearization_solvers(FT)
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch, FT; size = (6, 6, 6), halo = (5, 5, 5),
                           x = (0, 2e3), y = (0, 2e3), z = (0, 3e3),
                           topology = (Periodic, Periodic, Bounded))
    constants = ThermodynamicConstants(FT)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    base_pressure = 1e5, standard_pressure = 1e5,
                                    reference_potential_temperature = z -> 300)
    formulation = LiquidIcePotentialTemperatureFormulation(; exner_exponent = κ̂, temperature_solver)
    model = AtmosphereModel(grid; dynamics, formulation, thermodynamic_constants = constants,
                            microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()))

    # Dry below 1 km, unsaturated vapor to 2 km, and enough water to condense above.
    qᵗ(x, y, z) = ifelse(z < 1e3, 0.0, ifelse(z < 2e3, 0.005, 0.03))
    set!(model; ρ = model.dynamics.reference_state.density, θ = 300, qᵗ)
    prepare_acoustic_cache!(model.timestepper.substepper, model)

    Cᴸ = Array(interior(model.timestepper.substepper.linearization_pressure_coefficient))
    Λᴴ = Array(interior(model.timestepper.substepper.fixed_composition_sensitivity))
    ρᵈ = Array(interior(model.dynamics.dry_density))
    ρ  = Array(interior(model.dynamics.total_density))
    ρθ = Array(interior(model.formulation.potential_temperature_density))
    p  = Array(interior(model.dynamics.pressure))
    qᵛ = Array(interior(model.microphysical_fields.qᵛ))
    qˡ = Array(interior(model.microphysical_fields.qˡ))
    @test maximum(qˡ) > 1e-4  # the top layer condensed
    @test minimum(qᵛ) == 0    # the bottom layer is dry

    pˢᵗ = FT(standard_pressure(model.dynamics))
    Rᵈ  = dry_air_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    κᵈ  = Rᵈ / cᵖᵈ
    ε    = FT == Float64 ? FT(1e-4) : FT(1e-2)
    rtol = FT == Float64 ? FT(2e-4) : FT(3e-3)
    solver = model.formulation.temperature_solver

    # The adjustment of the finite differences, converged further than the model's.
    adjustment = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium(),
                                      solver = SecantSolver(FT; reltol = 0, abstol = FT == Float64 ? 1e-11 : 1e-4, maxiter = 100))

    for I in CartesianIndices(ρθ)
        q = MoistureMassFractions(qᵛ[I], qˡ[I], zero(FT))
        θ = ρθ[I] / ρᵈ[I]

        # The pressure after adjustment of the cell's water, with θ scaled by 1 + a and every
        # density by 1 + s.
        function adjusted_pressure(a, s)
            𝒰 = LiquidIceDensityState(θ * (1 + a), MoistureMassFractions(qᵛ[I] + qˡ[I]), pˢᵗ, (1 + s) * ρ[I], solver, κ̂)
            return air_pressure(adjust_thermodynamic_state(𝒰, adjustment, constants), constants)
        end

        slope = (adjusted_pressure(ε, 0) - adjusted_pressure(-ε, 0)) / (2ε * θ * ρᵈ[I])

        held(θ′) = LiquidIceDensityState(θ′, q, pˢᵗ, ρ[I], solver, κ̂)
        held_slope = (air_pressure(held(θ * (1 + ε)), constants) -
                      air_pressure(held(θ * (1 - ε)), constants)) / (2ε * θ * ρᵈ[I])

        # Compress every partial density and ρθ by the same factor, at fixed θ and mixing ratios.
        compression_slope = (adjusted_pressure(0, ε) - adjusted_pressure(0, -ε)) / (2ε * ρᵈ[I])
        if qˡ[I] == 0
            @test Cᴸ[I] ≈ slope rtol = rtol
            @test Cᴸ[I] ≈ held_slope rtol = rtol
            @test Λᴴ[I] == 0
            @test Cᴸ[I] * θ ≈ compression_slope rtol = rtol
        else
            # The slope at the held partition overestimates the adjusted one, and the adjusted
            # compression by a tenth (NumericalEarth/Breeze.jl#1086).
            @test slope < FT(0.8) * held_slope
            @test FT(1.05) * compression_slope < held_slope * θ
            @test Cᴸ[I] < held_slope

            # The adjusted response is built from the sensitivities at the converged root of the
            # inversion.
            if temperature_solver === NewtonSolver(FT)
                @test Cᴸ[I] * (θ + Λᴴ[I]) ≈ compression_slope rtol = 5rtol
            end
        end

        if qᵛ[I] == 0
            @test Cᴸ[I] ≈ cᵖᵈ * Rᵈ / (cᵖᵈ - Rᵈ) * (p[I] / pˢᵗ)^κᵈ rtol = 100eps(FT)
        end
    end
    Oceananigans.defaults.FloatType = old_FT
end

@testset "Acoustic substep graph capture" begin
    FT = Float32
    old_FT = Oceananigans.defaults.FloatType
    old_capture = Breeze.CompressibleEquations.capture_acoustic_substeps()
    Oceananigans.defaults.FloatType = FT
    try
        # Public SplitExplicitTimeDiscretization docstring remains intact
        td_doc = string(@doc SplitExplicitTimeDiscretization)
        @test !occursin("No documentation found", td_doc)
        @test occursin("SplitExplicitTimeDiscretization", td_doc)

        # Environment flag parsing (case-insensitive)
        parse_env = Breeze.CompressibleEquations.parse_capture_env
        for truthy in ("true", "TRUE", "1", "yes", " Yes ")
            @test parse_env(truthy)
        end
        for falsy in ("false", "FALSE", "0", "no", "")
            @test !parse_env(falsy)
        end
        @test_throws ArgumentError parse_env("maybe")

        grid = RectilinearGrid(default_arch, FT; size = (8, 8, 8), halo = (4, 4, 4),
                               x = (0, 8_000), y = (0, 8_000), z = (0, 8_000),
                               topology = (Periodic, Periodic, Bounded))

        function build_model(grid; capture, substeps = nothing, timestepper = :AcousticRungeKutta3,
                             timestepper_kwargs = NamedTuple(), boundary_conditions = NamedTuple())
            Breeze.CompressibleEquations.capture_acoustic_substeps!(capture)
            td = SplitExplicitTimeDiscretization(FT; substeps)
            dynamics = CompressibleDynamics(td; reference_potential_temperature = FT(300))
            model = AtmosphereModel(grid; dynamics, timestepper, timestepper_kwargs,
                                    boundary_conditions,
                                    thermodynamic_constants = ThermodynamicConstants(FT))
            set_discrete_reference_state!(model)
            θ₀(x, y, z) = FT(300) + FT(1.5) * exp(-((x - FT(4_000))^2 + (y - FT(4_000))^2 + (z - FT(3_000))^2) / FT(2_000)^2)
            set!(model; θ = θ₀, u = FT(5))
            return model
        end

        function assert_bitwise_equal(captured, eager)
            for (name, field_eager) in pairs(Oceananigans.prognostic_fields(eager))
                field_captured = Oceananigans.prognostic_fields(captured)[name]
                @test all(Array(interior(field_captured)) .=== Array(interior(field_eager)))
            end
        end

        # Fixed substeps = 6 with one-shot varying Δt (2-hit admission avoids cache churn),
        # followed by repeated fixed Δt (captures and replays) and a second fixed Δt.
        eager = build_model(grid; capture = false, substeps = 6)
        captured = build_model(grid; capture = true, substeps = 6)

        @test isnothing(eager.timestepper.substepper.graph_cache)
        if Oceananigans.Utils.supports_graphs(default_arch)
            @test captured.timestepper.substepper.graph_cache isa Oceananigans.Utils.GraphCache
        else
            @test isnothing(captured.timestepper.substepper.graph_cache)
        end

        for Δt in (FT(1.5), FT(2.25), FT(3.0))
            time_step!(eager, Δt)
            time_step!(captured, Δt)
        end
        assert_bitwise_equal(captured, eager)
        Oceananigans.Utils.supports_graphs(default_arch) &&
            @test length(captured.timestepper.substepper.graph_cache) == 0

        for Δt in (FT(2), FT(2), FT(2), FT(3.5), FT(3.5), FT(3.5))
            time_step!(eager, Δt)
            time_step!(captured, Δt)
        end
        assert_bitwise_equal(captured, eager)
        Oceananigans.Utils.supports_graphs(default_arch) &&
            @test length(captured.timestepper.substepper.graph_cache) == 6

        # Time-dependent lateral open boundary conditions
        open_grid = RectilinearGrid(default_arch, FT; size = (8, 8, 8), halo = (4, 4, 4),
                                    x = (0, 8_000), y = (0, 8_000), z = (0, 8_000),
                                    topology = (Bounded, Periodic, Bounded))
        inflow_u(y, z, t) = convert(typeof(t), 2) + convert(typeof(t), 1//2) * sin(convert(typeof(t), 1//5) * t)
        inflow_ρ(y, z, t) = convert(typeof(t), 11//10) + convert(typeof(t), 1//1000) * cos(convert(typeof(t), 1//5) * t)
        open_bcs = (; ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(inflow_u),
                                                   east = NormalFlowBoundaryCondition(inflow_u)),
                      ρᵈ = FieldBoundaryConditions(west = ValueBoundaryCondition(inflow_ρ),
                                                   east = ValueBoundaryCondition(inflow_ρ)))
        eager_open = build_model(open_grid; capture = false, substeps = 6, boundary_conditions = open_bcs)
        captured_open = build_model(open_grid; capture = true, substeps = 6, boundary_conditions = open_bcs)
        for Δt in (FT(2), FT(2), FT(2), FT(2))
            time_step!(eager_open, Δt)
            time_step!(captured_open, Δt)
        end
        assert_bitwise_equal(captured_open, eager_open)

        # MultirateInfinitesimalStep (:ConvexLinearMIS6) + StochasticRounding on fixed Δt:
        # stage.U⁰ rounding keys must not thrash the cache (all 6 stages stay cached).
        mis_kwargs = (; coefficients = :ConvexLinearMIS6, rounding = StochasticRounding(seed = 42))
        eager_mis = build_model(grid; capture = false, substeps = 6,
                                timestepper = :MultirateInfinitesimalStep, timestepper_kwargs = mis_kwargs)
        captured_mis = build_model(grid; capture = true, substeps = 6,
                                   timestepper = :MultirateInfinitesimalStep, timestepper_kwargs = mis_kwargs)
        for _ in 1:4
            time_step!(eager_mis, FT(2))
            time_step!(captured_mis, FT(2))
        end
        assert_bitwise_equal(captured_mis, eager_mis)
        Oceananigans.Utils.supports_graphs(default_arch) &&
            @test length(captured_mis.timestepper.substepper.graph_cache) == 6
    finally
        Breeze.CompressibleEquations.capture_acoustic_substeps!(old_capture)
        Oceananigans.defaults.FloatType = old_FT
    end
end

@testset "Implicit step request tuple batching [$(default_arch), $(FT)]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT

    @test split_tuple((), Val(3)) === ((), ())
    @test split_tuple((1,), Val(3)) === ((1,), ())
    @test split_tuple((1, 2), Val(3)) === ((1, 2), ())
    @test split_tuple((1, 2, 3), Val(3)) === ((1, 2, 3), ())
    @test split_tuple((1, 2, 3, 4), Val(3)) === ((1, 2, 3), (4,))
    @test split_tuple((1, 2, 3, 4, 5, 6), Val(3)) === ((1, 2, 3), (4, 5, 6))
    @test split_tuple((1, 2, 3), Val(1)) === ((1,), (2, 3))
    @test split_tuple((1, 2, 3), Val(0)) === ((), (1, 2, 3))

    grid = RectilinearGrid(default_arch, FT; size=(4, 4, 4), extent=(1, 1, 1))
    solver = implicit_diffusion_solver(VerticallyImplicitTimeDiscretization(), grid)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=FT(0.2), κ=FT(0.2))
    closure_fields = nothing
    density = CenterField(grid)
    set!(density, one(FT))
    clock = Clock(grid)
    Δt = FT(0.1)

    f_explicit = CenterField(grid)
    f_implicit = CenterField(grid)
    implicit_advection = WENO(FT; time_discretization=AdaptiveVerticallyImplicitDiscretization(FT))
    mixed_requests = ((f_explicit, Val(1), nothing, nothing),
                      (f_implicit, Val(1), implicit_advection, nothing),
                      (f_explicit, Val(1), nothing, nothing))
    @test filter_implicit_requests(nothing, ()) === ()
    @test length(filter_implicit_requests(nothing, mixed_requests)) == 1
    @test first(first(filter_implicit_requests(nothing, mixed_requests))) === f_implicit
    @test length(filter_implicit_requests(closure, mixed_requests)) == 3

    make_fields(n) = ntuple(n) do m
        f = CenterField(grid)
        set!(f, (x, y, z) -> FT(m) + sin(FT(2π) * z) + FT(0.1) * m * cos(FT(2π) * x))
        return f
    end

    scratch_zero = ()
    scratch_one = (similar(solver.t),)
    scratch_three = (similar(solver.t), similar(solver.t), similar(solver.t))

    for n in (0, 1, 2, 3, 4, 6)
        ref_fields = make_fields(n)
        ref_requests = ntuple(m -> (ref_fields[m], Val(1), nothing, nothing), n)
        implicit_steps_in_place!(ref_requests, solver, scratch_one, closure, closure_fields,
                                 clock, (;), Δt, density)

        for scratch in (scratch_zero, scratch_three)
            test_fields = make_fields(n)
            test_requests = ntuple(m -> (test_fields[m], Val(1), nothing, nothing), n)
            implicit_steps_in_place!(test_requests, solver, scratch, closure, closure_fields,
                                     clock, (;), Δt, density)
            for m in 1:n
                @test Array(interior(test_fields[m])) == Array(interior(ref_fields[m]))
            end
        end
    end

    Oceananigans.defaults.FloatType = old_FT
end

@testset "Stage prologue fusion, tracer halos, and closure velocity refresh [$(default_arch), $(FT)]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    try
        grid = RectilinearGrid(default_arch, FT; size = (4, 4, 8), halo = (3, 3, 3),
                               x = (0, 4e3), y = (0, 4e3), z = (0, 4e3),
                               topology = (Periodic, Periodic, Bounded))
        constants = ThermodynamicConstants(FT)

        # 1. `linearization_temperature_and_sensitivity`: zero-θ cloudy cell has zero sensitivity
        #    (never negative), loose Newton matches exact inversion, and cloudy cells are bitwise exact.
        q_cloud = MoistureMassFractions(FT(0.01), FT(0.005), zero(FT))
        q_dry   = MoistureMassFractions(FT(0.01), zero(FT), zero(FT))
        for solver in (NewtonSolver(FT), NewtonSolver(FT; abstol = FT(1e-3), reltol = FT(1e-3), maxiter = 4))
            𝒰_zero = LiquidIceDensityState(zero(FT), q_cloud, FT(1e5), FT(1.1), solver, VaporEquivalentExponent())
            T_z, S_z = Breeze.CompressibleEquations.linearization_temperature_and_sensitivity(𝒰_zero, constants, zero(FT))
            T_zr, S_zr = Breeze.Thermodynamics.temperature_and_sensitivity(𝒰_zero, constants)
            @test S_z == 0
            @test T_z == T_zr && S_z == S_zr

            𝒰_cloud = LiquidIceDensityState(FT(300), q_cloud, FT(1e5), FT(1.1), solver, VaporEquivalentExponent())
            T_c_ref, S_c_ref = Breeze.Thermodynamics.temperature_and_sensitivity(𝒰_cloud, constants)
            T_c, S_c = Breeze.CompressibleEquations.linearization_temperature_and_sensitivity(𝒰_cloud, constants, T_c_ref)
            @test T_c == T_c_ref && S_c == S_c_ref

            𝒰_dry = LiquidIceDensityState(FT(300), q_dry, FT(1e5), FT(1.1), solver, VaporEquivalentExponent())
            T_d_ref, S_d_ref = Breeze.Thermodynamics.temperature_and_sensitivity(𝒰_dry, constants)
            T_d, S_d = Breeze.CompressibleEquations.linearization_temperature_and_sensitivity(𝒰_dry, constants, T_d_ref)
            @test T_d == T_d_ref
            @test S_d ≈ S_d_ref rtol = 2 * eps(FT)
        end

        # 2. `no_rewind = Val(true)` + folded `implicit_advection_base` matches separate
        #    `add_implicit_advection_tendency!` + `no_rewind = Val(false)` bitwise.
        aiva = Oceananigans.Advection.AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.5))
        adv = UpwindBiased(FT; order = 1, time_discretization = aiva)
        build_stage_model() = begin
            m = AtmosphereModel(grid;
                                dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                                reference_potential_temperature = 300),
                                advection = adv, tracers = (:ρa, :ρb),
                                microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()))
            set!(m; θ = (x, y, z) -> FT(300) + FT(1) * sin(FT(π) * z / FT(4e3)),
                 qᵗ = (x, y, z) -> FT(0.015),
                 ρ = m.dynamics.reference_state.density,
                 u = FT(2), w = (x, y, z) -> FT(1.5) * sin(FT(π) * z / FT(4e3)),
                 ρa = FT(0.5), ρb = FT(0.25))
            return m
        end
        m_ref = build_stage_model()
        m_opt = build_stage_model()
        for m in (m_ref, m_opt)
            Breeze.TimeSteppers.store_initial_state!(m)
            prepare_acoustic_cache!(m.timestepper.substepper, m)
            Breeze.TimeSteppers.cache_advecting_state!(m)
        end
        forcing_interval = FT(1)
        Breeze.TimeSteppers.add_implicit_advection_tendency!(m_ref)
        Breeze.CompressibleEquations.initialize_stage_perturbations!(m_ref.timestepper.substepper, m_ref,
                                                                     m_ref.timestepper.U⁰, forcing_interval;
                                                                     no_rewind = Val(false), implicit_advection_base = nothing)
        base = Breeze.TimeSteppers.folded_implicit_advection_base(m_opt.timestepper, m_opt, adv)
        Breeze.CompressibleEquations.initialize_stage_perturbations!(m_opt.timestepper.substepper, m_opt,
                                                                     m_opt.timestepper.U⁰, forcing_interval;
                                                                     no_rewind = Val(true), implicit_advection_base = base)
        s_ref, s_opt = m_ref.timestepper.substepper, m_opt.timestepper.substepper
        for (a, b) in ((s_opt.density_perturbation, s_ref.density_perturbation),
                       (s_opt.density_potential_temperature_perturbation, s_ref.density_potential_temperature_perturbation),
                       (s_opt.previous_density_potential_temperature_perturbation, s_ref.previous_density_potential_temperature_perturbation),
                       (s_opt.momentum_perturbation.u, s_ref.momentum_perturbation.u),
                       (s_opt.momentum_perturbation.v, s_ref.momentum_perturbation.v),
                       (s_opt.momentum_perturbation.w, s_ref.momentum_perturbation.w),
                       (s_opt.scaled_thermodynamic_tendency, s_ref.scaled_thermodynamic_tendency),
                       (s_opt.stage_end_moisture_content, s_ref.stage_end_moisture_content),
                       (m_opt.timestepper.Gⁿ.ρθ, m_ref.timestepper.Gⁿ.ρθ))
            @test Array(interior(a)) == Array(interior(b))
        end

        # The first substep of a stage reads, stores and damps nothing that it knows (`known_start`): the memory
        # of the perturbations may hold anything before a step, and a step that stores and reads them has the same bits.
        perturbations(s) = (s.density_perturbation, s.density_potential_temperature_perturbation,
                            s.previous_density_potential_temperature_perturbation,
                            s.momentum_perturbation.u, s.momentum_perturbation.v)
        forget_perturbations!(m) = foreach(ϕ -> fill!(parent(ϕ), NaN), perturbations(m.timestepper.substepper))
        function step_from_forgotten_perturbations(switched_off)
            m = build_stage_model()
            for _ in 1:2
                forget_perturbations!(m)
                withenv(() -> time_step!(m, FT(10)), "AEOLUS_INFRA_DISABLE" => switched_off)
            end
            return m
        end
        # Then (ρθ)′ and the value before it take turns in two memories (`takes_turns`), where `F16t` stores a copy.
        m_known, m_stored, m_copied = map(step_from_forgotten_perturbations, (nothing, "F29", "F16t"))
        for (a, b, c) in zip(map(Oceananigans.prognostic_fields, (m_known, m_stored, m_copied))...)
            @test all(isfinite, Array(interior(a)))
            @test isequal(Array(interior(a)), Array(interior(b)))
            @test isequal(Array(interior(a)), Array(interior(c)))
        end

        known_start(m) = Breeze.CompressibleEquations.known_start(m, nothing, Val(true))
        @test withenv(() -> known_start(m_known), "AEOLUS_INFRA_DISABLE" => "F29") === nothing
        forget_perturbations!(m_known)
        Breeze.CompressibleEquations.initialize_stage_perturbations!(m_known.timestepper.substepper, m_known,
                                                                     m_known.timestepper.U⁰, forcing_interval;
                                                                     no_rewind = Val(true), start = known_start(m_known))
        @test all(ϕ -> all(isnan, Array(interior(ϕ))), perturbations(m_known.timestepper.substepper))

        # 3. Fused full-parent tracer conversion preserves density units in periodic halos
        #    (`c[0] == c[Nx]`), stays bounded over many steps, and broadcasts 1D anelastic density.
        Nx, Ny, Nz = size(grid)
        for _ in 1:5
            time_step!(m_opt, FT(0.5))
        end
        @test Array(m_opt.tracers.ρa[0, 1:Ny, 1:Nz]) == Array(m_opt.tracers.ρa[Nx, 1:Ny, 1:Nz])
        @test Array(m_opt.tracers.ρb[0, 1:Ny, 1:Nz]) == Array(m_opt.tracers.ρb[Nx, 1:Ny, 1:Nz])
        @test maximum(abs, Array(parent(m_opt.tracers.ρa))) < FT(2)
        @test maximum(abs, Array(parent(m_opt.tracers.ρb))) < FT(1)

        m_ane = AtmosphereModel(grid; tracers = (:ρa, :ρb))
        set!(m_ane; θ = FT(300), ρa = FT(0.5), ρb = FT(0.25))
        time_step!(m_ane, FT(0.5))
        @test Array(m_ane.tracers.ρa[0, 1:Ny, 1:Nz]) == Array(m_ane.tracers.ρa[Nx, 1:Ny, 1:Nz])
        @test Array(m_ane.tracers.ρb[0, 1:Ny, 1:Nz]) == Array(m_ane.tracers.ρb[Nx, 1:Ny, 1:Nz])

        # 4. Closures that step prognostics from `model.velocities` (`LagrangianAveragedDynamicSmagorinsky`)
        #    refresh velocities after Stage 3 on `PreLoopScalarTendencies` and evolve `𝒥ᴸᴹ` / `𝒥ᴹᴹ`.
        closure_dyn = Oceananigans.TurbulenceClosures.DynamicSmagorinsky(FT)
        m_dyn = AtmosphereModel(grid;
                                dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                                reference_potential_temperature = 300),
                                closure = closure_dyn)
        set!(m_dyn; θ = (x, y, z) -> FT(300) + FT(0.5) * sin(FT(2π) * x / FT(4e3)),
             ρ = m_dyn.dynamics.reference_state.density,
             u = (x, y, z) -> FT(5) * sin(FT(π) * z / FT(4e3)),
             v = (x, y, z) -> FT(3) * cos(FT(2π) * y / FT(4e3)))
        initial_LM = copy(Array(interior(m_dyn.closure_fields.𝒥ᴸᴹ)))
        initial_MM = copy(Array(interior(m_dyn.closure_fields.𝒥ᴹᴹ)))
        time_step!(m_dyn, FT(0.5))
        @test all(isfinite, Array(interior(m_dyn.velocities.u)))
        @test all(isfinite, Array(interior(m_dyn.closure_fields.νₑ)))
        @test Array(interior(m_dyn.closure_fields.𝒥ᴸᴹ)) != initial_LM
        @test Array(interior(m_dyn.closure_fields.𝒥ᴹᴹ)) != initial_MM
    finally
        Oceananigans.defaults.FloatType = old_FT
    end
end

@testset "Linearization in the launch that initializes the perturbations [$(default_arch), $(FT)]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    try
        grid = RectilinearGrid(default_arch, FT; size = (4, 4, 8), halo = (3, 3, 3),
                               x = (0, 4e3), y = (0, 4e3), z = (0, 4e3),
                               topology = (Periodic, Periodic, Bounded))

        linearization(s) = (s.linearization_potential_temperature, s.linearization_pressure_coefficient,
                            s.fixed_composition_sensitivity)
        forget_linearization!(model) = foreach(c -> fill!(parent(c), NaN), linearization(model.timestepper.substepper))

        # Cloud in one half of the domain. After a step, U⁰ differs from the state.
        function step_cloudy_model(callbacks = ())
            model = AtmosphereModel(grid;
                                    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                                    reference_potential_temperature = 300),
                                    microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()))
            set!(model; θ = (x, y, z) -> FT(300) + sin(FT(π) * z / FT(4e3)), qᵗ = (x, y, z) -> FT(0.03) * (x < 2e3),
                 ρ = model.dynamics.reference_state.density, u = FT(2))
            time_step!(model, FT(0.5); callbacks)
            return model
        end

        joined, separate = step_cloudy_model(), step_cloudy_model()
        qˡ = Array(interior(joined.microphysical_fields.qˡ))
        @test any(>(0), qˡ) && any(==(0), qˡ)

        for no_rewind in (Val(true), Val(false))
            for (model, linearize) in ((joined, Val(true)), (separate, Val(false)))
                (; substepper, U⁰) = model.timestepper
                forget_linearization!(model)
                linearize === Val(false) && prepare_acoustic_cache!(substepper, model)
                Breeze.CompressibleEquations.initialize_stage_perturbations!(substepper, model, U⁰, FT(0.5); no_rewind, linearize)
            end
            written(s) = (linearization(s)..., s.density_perturbation, s.density_potential_temperature_perturbation,
                          s.previous_density_potential_temperature_perturbation, s.momentum_perturbation...,
                          s.time_averaged_velocities.w, s.scaled_thermodynamic_tendency, s.stage_end_moisture_content)
            for (a, b) in zip(written(joined.timestepper.substepper), written(separate.timestepper.substepper))
                @test all(isfinite, Array(interior(a)))
                @test isequal(Array(parent(a)), Array(parent(b)))
            end
        end

        # A stage reads no linearization of the stage before.
        forgetful = step_cloudy_model((Callback(forget_linearization!; callsite = Oceananigans.UpdateStateCallsite()),))
        expected = step_cloudy_model()
        for (a, b) in zip(Oceananigans.prognostic_fields(forgetful), Oceananigans.prognostic_fields(expected))
            @test Array(interior(a)) == Array(interior(b))
        end
    finally
        Oceananigans.defaults.FloatType = old_FT
    end
end

@testset "Fused adaptive-implicit Step B edge cases [$(default_arch), $(FT)]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    try
        aiva = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(0.5))
        advection = UpwindBiased(FT; order = 1, time_discretization = aiva)
        td = SplitExplicitTimeDiscretization(substeps = 4)

        # Nz == 1 and Nz == 2
        for Nz in (1, 2)
            grid = RectilinearGrid(default_arch, FT; size = (4, 4, Nz), halo = (3, 3, 3),
                                   x = (0, FT(4000)), y = (0, FT(4000)), z = (0, FT(2000)),
                                   topology = (Periodic, Periodic, Bounded))
            model = AtmosphereModel(grid; dynamics = CompressibleDynamics(td; reference_potential_temperature = 300),
                                    advection)
            set!(model; θ = FT(300), u = FT(2), w = (x, y, z) -> FT(400) * sinpi(z / FT(2000)),
                 ρ = model.dynamics.reference_state.density)
            assert_fused_implicit_predictor_parity(model, advection, FT(1.5); require_offdiag = (Nz >= 2))
        end

        # Columns that are explicit as a whole, below a level, above one, or nowhere. A solve in all of them has the same bits, also on a GPU
        cgrid = RectilinearGrid(default_arch, FT; size = (8, 4, 8), halo = (3, 3, 3),
                                x = (0, 8), y = (0, 4), z = (0, FT(8000)), topology = (Periodic, Periodic, Bounded))
        cmodels = map(("", "F36")) do disabled
            cmodel = withenv("AEOLUS_INFRA_DISABLE" => disabled) do
                AtmosphereModel(cgrid; dynamics = CompressibleDynamics(td; reference_potential_temperature = 300), advection)
            end
            set!(cmodel; θ = FT(300), ρ = cmodel.dynamics.reference_state.density,
                 w = (x, y, z) -> FT(400) * (y > 1) * ((2 < x < 4) * (z > 5500) - (4 < x < 6) * (z < 2500) + (x > 6)) * (0 < z < 8000))
            assert_fused_implicit_predictor_parity(cmodel, advection, FT(1.5))
            cmodel
        end
        some, all_columns = map(cmodel -> cmodel.timestepper.substepper, cmodels)
        @test isequal(Array(interior(some.density_potential_temperature_predictor)), Array(interior(all_columns.density_potential_temperature_predictor)))
        factored(substepper) = .!any(isnan, Array(substepper.implicit_advection_solver.factors.β); dims = 3)[:, :, 1]
        @test default_arch isa GPU || factored(some) == [x > 2 && y > 1 for x in 1:8, y in 1:4]
        @test all(factored(all_columns))

        # Open lateral boundary conditions (Bounded x/y with NormalFlowBoundaryCondition)
        ogrid = RectilinearGrid(default_arch, FT; size = (6, 6, 4), halo = (3, 3, 3),
                                x = (0, FT(6000)), y = (0, FT(6000)), z = (0, FT(4000)),
                                topology = (Bounded, Bounded, Bounded))
        obcs = (ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(2)),
                                             east = NormalFlowBoundaryCondition(FT(3))),
                ρv = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(FT(4)),
                                             north = NormalFlowBoundaryCondition(FT(5))))
        omodel = AtmosphereModel(ogrid; dynamics = CompressibleDynamics(td; reference_potential_temperature = 300),
                                 advection, boundary_conditions = obcs)
        set!(omodel; θ = FT(300), u = FT(1), w = (x, y, z) -> FT(400) * sinpi(z / FT(4000)),
             ρ = omodel.dynamics.reference_state.density)
        assert_fused_implicit_predictor_parity(omodel, advection, FT(1.5))
        # Outer bounded faces of ū/v̄ lie outside 1:Nx / 1:Ny and keep their sentinel value.
        @test all(==(FT(-11)), Array(interior(omodel.timestepper.substepper.time_averaged_velocities.u))[end, :, :])
        @test all(==(FT(9)),   Array(interior(omodel.timestepper.substepper.time_averaged_velocities.v))[:, end, :])

        # Terrain-following vertical coordinate
        zf = Breeze.TerrainFollowingDiscretization.TerrainFollowingVerticalDiscretization(
            collect(range(zero(FT), FT(4000), length = 7));
            formulation = Breeze.TerrainFollowingDiscretization.LinearDecay())
        tgrid = RectilinearGrid(default_arch, FT; size = (6, 6, 6), halo = (3, 3, 3),
                                x = (0, FT(6000)), y = (0, FT(6000)), z = zf,
                                topology = (Periodic, Periodic, Bounded))
        Breeze.TerrainFollowingDiscretization.materialize_terrain!(
            tgrid, (x, y) -> FT(200) * exp(-((x - FT(3000))^2 + (y - FT(3000))^2) / FT(1500)^2))
        tmodel = AtmosphereModel(tgrid; dynamics = CompressibleDynamics(td; reference_potential_temperature = 300),
                                 advection)
        set!(tmodel; θ = FT(300), u = FT(1), w = (x, y, z) -> FT(400) * sinpi(z / FT(4000)),
             ρ = tmodel.dynamics.reference_state.density)
        assert_fused_implicit_predictor_parity(tmodel, advection, FT(1.5))
    finally
        Oceananigans.defaults.FloatType = old_FT
    end
end

@testset "Autonomous full-step device graph capture [$(FT)]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    old_time_step_capture = Breeze.TimeSteppers.capture_time_step()
    old_acoustic_capture = Breeze.CompressibleEquations.capture_acoustic_substeps()
    Oceananigans.defaults.FloatType = FT
    try
        @test_throws ArgumentError Breeze.CompressibleEquations.parse_capture_env("maybe", "BREEZE_CAPTURE_TIME_STEP")

        grid = RectilinearGrid(default_arch, FT; size = (8, 8, 8), halo = (5, 5, 5),
                               x = (0, 16_000), y = (0, 16_000), z = (0, 8_000),
                               topology = (Periodic, Periodic, Bounded))

        vertical_discretization = Oceananigans.Advection.AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//2))
        default_advection = WENO(FT; order = 5, time_discretization = vertical_discretization)
        coriolis = FPlane(FT; f = FT(5e-5))
        default_closure = TKEBasedTurbulenceClosure(FT)
        sponge = Relaxation(rate = FT(1//30), mask = GaussianMask{:z}(center = FT(7_000), width = FT(1_000)))
        surface_temperature = FT(301)
        drag_coefficient = FT(15//10_000)
        bulk_bcs = (
            ρu = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = drag_coefficient, gustiness = one(FT), surface_temperature = surface_temperature)),
            ρv = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = drag_coefficient, gustiness = one(FT), surface_temperature = surface_temperature)),
            ρE = FieldBoundaryConditions(bottom = BulkSensibleHeatFlux(coefficient = drag_coefficient, gustiness = one(FT), surface_temperature = surface_temperature)),
            ρqᵗ = FieldBoundaryConditions(bottom = BulkVaporFlux(coefficient = drag_coefficient, gustiness = one(FT), surface_temperature = surface_temperature)),
        )

        function build_autonomous_model(; capture,
                                          acoustic_capture = false,
                                          advection = default_advection,
                                          boundary_conditions = bulk_bcs,
                                          forcing = (; ρw = sponge),
                                          closure = default_closure,
                                          clock = Clock(grid),
                                          timestepper_kwargs = NamedTuple())
            Breeze.CompressibleEquations.capture_acoustic_substeps!(acoustic_capture)
            Breeze.TimeSteppers.capture_time_step!(capture)
            td = SplitExplicitTimeDiscretization(FT; substeps = 6)
            dynamics = CompressibleDynamics(td; reference_potential_temperature = FT(300))
            model = AtmosphereModel(grid; dynamics, advection, coriolis, closure, forcing,
                                    boundary_conditions, clock, timestepper_kwargs,
                                    thermodynamic_constants = ThermodynamicConstants(FT))
            set_discrete_reference_state!(model)
            θ₀(x, y, z) = FT(300) + FT(3//2) * exp(-((x - FT(8_000))^2 + (y - FT(8_000))^2 + (z - FT(3_000))^2) / FT(3_000)^2)
            set!(model; θ = θ₀, u = FT(5), v = FT(-2), qᵗ = FT(1//100))
            return model
        end

        function assert_step_exact(captured, eager)
            @test captured.clock == eager.clock
            for (name, field_eager) in pairs(Oceananigans.prognostic_fields(eager))
                field_captured = Oceananigans.prognostic_fields(captured)[name]
                @test all(Array(interior(field_captured)) .=== Array(interior(field_eager)))
            end
        end

        eager = build_autonomous_model(; capture = false)
        captured = build_autonomous_model(; capture = true)
        Breeze.TimeSteppers.capture_time_step!(false)

        has_graphs = Oceananigans.Utils.supports_graphs(default_arch)
        @test isnothing(eager.timestepper.graph_cache)
        @test Breeze.TimeSteppers.is_autonomous_step(captured) == has_graphs
        if has_graphs
            @test captured.timestepper.graph_cache isa Oceananigans.Utils.GraphCache
            @test (@allocated Breeze.TimeSteppers.is_autonomous_step(captured)) == 0
        else
            @test isnothing(captured.timestepper.graph_cache)
        end

        # Step 1 eager, Step 2 capture, Steps 3-5 replay with 0 B allocation
        measure_time_step_allocations(model, Δt) = @allocated time_step!(model, Δt)
        for step in 1:5
            time_step!(eager, FT(4))
            if step == 5 && has_graphs
                allocs = measure_time_step_allocations(captured, FT(4))
                @test allocs == 0
            else
                time_step!(captured, FT(4))
            end
            if has_graphs
                @test length(captured.timestepper.graph_cache) == (step == 1 ? 0 : 1)
            end
        end
        assert_step_exact(captured, eager)

        # Mid-run Δt change (4 -> 3 -> 4) including transition steps must stay 0 ULP exact
        for Δt in (FT(3), FT(3), FT(3), FT(3), FT(4), FT(4), FT(4))
            time_step!(eager, Δt)
            time_step!(captured, Δt)
        end
        assert_step_exact(captured, eager)
        has_graphs && @test length(captured.timestepper.graph_cache) == 2

        # Clock{Float32} + non-dyadic Float64 Δt must match eager clock and fields bitwise (0 ULP)
        non_dyadic_step = Float64(3) / Float64(10)
        eager_float32_clock = build_autonomous_model(; capture = false, clock = Clock{Float32}(time = Float32(10)))
        captured_float32_clock = build_autonomous_model(; capture = true, clock = Clock{Float32}(time = Float32(10)))
        for _ in 1:6
            time_step!(eager_float32_clock, non_dyadic_step)
            time_step!(captured_float32_clock, non_dyadic_step)
        end
        assert_step_exact(captured_float32_clock, eager_float32_clock)
        has_graphs && @test length(captured_float32_clock.timestepper.graph_cache) >= 1

        # Calendar Clock{DateTime} must match eager clock and fields bitwise (0 ULP)
        eager_datetime_clock = build_autonomous_model(; capture = false, clock = Clock(time = DateTime(2020, 1, 1)))
        captured_datetime_clock = build_autonomous_model(; capture = true, clock = Clock(time = DateTime(2020, 1, 1)))
        for _ in 1:4
            time_step!(eager_datetime_clock, 6)
            time_step!(captured_datetime_clock, 6)
        end
        assert_step_exact(captured_datetime_clock, eager_datetime_clock)

        # Non-dyadic Float64 Δt without AIVA or stage-timestep microphysics must not thrash cache
        eager_explicit = build_autonomous_model(; capture = false, advection = WENO(FT; order = 5))
        captured_explicit = build_autonomous_model(; capture = true, advection = WENO(FT; order = 5))
        for _ in 1:6
            time_step!(eager_explicit, non_dyadic_step)
            time_step!(captured_explicit, non_dyadic_step)
        end
        assert_step_exact(captured_explicit, eager_explicit)
        has_graphs && @test length(captured_explicit.timestepper.graph_cache) == 1

        # Enabling both outer full-step and inner acoustic-substep capture must not leak inner graphs
        eager_both = build_autonomous_model(; capture = false, acoustic_capture = false)
        captured_both = build_autonomous_model(; capture = true, acoustic_capture = true)
        for _ in 1:4
            time_step!(eager_both, FT(4))
            time_step!(captured_both, FT(4))
        end
        assert_step_exact(captured_both, eager_both)
        if has_graphs
            @test length(captured_both.timestepper.graph_cache) == 1
            @test length(captured_both.timestepper.substepper.graph_cache) == 0
        end

        # TimeStepCallsite callbacks do not run inside time_step! and remain autonomous;
        # UpdateStateCallsite and TendencyCallsite callbacks disable full-step capture.
        time_step_callback = Callback(m -> nothing; callsite = Oceananigans.TimeStepCallsite())
        update_state_callback = Callback(m -> nothing; callsite = Oceananigans.UpdateStateCallsite())
        tendency_callback = Callback(m -> nothing; callsite = Oceananigans.TendencyCallsite())
        @test Breeze.TimeSteppers.is_autonomous_step(captured, (time_step_callback,)) == has_graphs
        @test !Breeze.TimeSteppers.is_autonomous_step(captured, (update_state_callback,))
        @test !Breeze.TimeSteppers.is_autonomous_step(captured, (tendency_callback,))

        # Non-autonomous configurations: is_autonomous_step is false and fallback matches eager identically
        # 1. StochasticRounding
        eager_stochastic = build_autonomous_model(; capture = false, timestepper_kwargs = (; rounding = StochasticRounding(seed = 42)))
        captured_stochastic = build_autonomous_model(; capture = true, timestepper_kwargs = (; rounding = StochasticRounding(seed = 42)))
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_stochastic)
        for _ in 1:3
            time_step!(eager_stochastic, FT(4))
            time_step!(captured_stochastic, FT(4))
        end
        assert_step_exact(captured_stochastic, eager_stochastic)
        has_graphs && @test length(captured_stochastic.timestepper.graph_cache) == 0

        # 2. Time-dependent forcing
        forcing_amplitude = FT(1e-5)
        time_dependent_forcing = (; ρw = Forcing((x, y, z, t) -> forcing_amplitude * sin(t)))
        eager_forcing = build_autonomous_model(; capture = false, forcing = time_dependent_forcing)
        captured_forcing = build_autonomous_model(; capture = true, forcing = time_dependent_forcing)
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_forcing)
        for _ in 1:3
            time_step!(eager_forcing, FT(4))
            time_step!(captured_forcing, FT(4))
        end
        assert_step_exact(captured_forcing, eager_forcing)
        has_graphs && @test length(captured_forcing.timestepper.graph_cache) == 0

        # 3. Time-dependent flux boundary condition
        time_dependent_bcs = (; ρqᵗ = FieldBoundaryConditions(bottom = FluxBoundaryCondition((x, y, t) -> forcing_amplitude * sin(t))))
        eager_boundary = build_autonomous_model(; capture = false, boundary_conditions = time_dependent_bcs)
        captured_boundary = build_autonomous_model(; capture = true, boundary_conditions = time_dependent_bcs)
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_boundary)
        for _ in 1:3
            time_step!(eager_boundary, FT(4))
            time_step!(captured_boundary, FT(4))
        end
        assert_step_exact(captured_boundary, eager_boundary)
        has_graphs && @test length(captured_boundary.timestepper.graph_cache) == 0

        # 4. Bulk boundary conditions: PolynomialCoefficient is autonomous; time-dependent SST,
        # FilteredSurfaceVelocities, and custom coefficient/gustiness are non-autonomous.
        polynomial_bulk_bcs = (
            ρu = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = PolynomialCoefficient(FT), surface_temperature = surface_temperature)),
            ρv = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = PolynomialCoefficient(FT), surface_temperature = surface_temperature)),
        )
        captured_polynomial_bulk = build_autonomous_model(; capture = true, boundary_conditions = polynomial_bulk_bcs)
        @test Breeze.TimeSteppers.is_autonomous_step(captured_polynomial_bulk) == has_graphs

        time_dependent_bulk_bcs = (; ρu = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = drag_coefficient, surface_temperature = (x, y, t) -> surface_temperature + sin(t))))
        captured_time_dependent_bulk = build_autonomous_model(; capture = true, boundary_conditions = time_dependent_bulk_bcs)
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_time_dependent_bulk)

        filtered_velocities = FilteredSurfaceVelocities(grid; filter_timescale = FT(60))
        filtered_bcs = (; ρu = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = drag_coefficient, surface_temperature = surface_temperature, filtered_velocities = filtered_velocities)))
        captured_filtered = build_autonomous_model(; capture = true, boundary_conditions = filtered_bcs)
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_filtered)

        non_autonomous_bulk_coefficient = Breeze.BoundaryConditions.BulkDragFunction(
            coefficient = (args...) -> drag_coefficient, gustiness = one(FT), surface_temperature = surface_temperature)
        @test !Breeze.TimeSteppers.is_autonomous_bc_condition(non_autonomous_bulk_coefficient)
        unit_gustiness = one(FT)
        non_autonomous_bulk_gustiness = Breeze.BoundaryConditions.BulkDragFunction(
            coefficient = drag_coefficient, gustiness = (args...) -> unit_gustiness, surface_temperature = surface_temperature)
        @test !Breeze.TimeSteppers.is_autonomous_bc_condition(non_autonomous_bulk_gustiness)

        # 5. FieldTimeSeries forcing and FunctionField in ScalarDiffusivity, BoundaryCondition, and Relaxation mask
        time_series_forcing = FieldTimeSeries{Center, Center, Center}(grid, [zero(FT), FT(10), FT(20)])
        set!(time_series_forcing[1], zero(FT))
        set!(time_series_forcing[2], forcing_amplitude)
        set!(time_series_forcing[3], 2 * forcing_amplitude)
        captured_time_series = build_autonomous_model(; capture = true, forcing = (; ρθ = time_series_forcing))
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_time_series)

        diffusivity_scale = FT(1e-2)
        time_dependent_function_field = Oceananigans.Fields.FunctionField{Center, Center, Center}(
            (x, y, z, t) -> diffusivity_scale * (one(t) + sin(t)), grid; clock = Clock(time = zero(FT)))
        captured_function_field_diffusivity = build_autonomous_model(; capture = true,
            closure = Oceananigans.TurbulenceClosures.ScalarDiffusivity(FT; ν = time_dependent_function_field))
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_function_field_diffusivity)

        time_dependent_surface_field = Oceananigans.Fields.FunctionField{Center, Center, Nothing}(
            (x, y, t) -> forcing_amplitude * sin(t), grid; clock = Clock(time = zero(FT)))
        @test !Breeze.TimeSteppers.is_autonomous_bc_condition(time_dependent_surface_field)
        @test !Breeze.TimeSteppers.is_autonomous_bc(FluxBoundaryCondition(time_dependent_surface_field))

        function_field_mask_sponge = Relaxation(rate = FT(1//30), mask = time_dependent_function_field)
        captured_function_field_mask = build_autonomous_model(; capture = true, forcing = (; ρw = function_field_mask_sponge))
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_function_field_mask)

        custom_mask_sponge = Relaxation(rate = FT(1//30), mask = (x, y, z) -> one(x))
        captured_custom_mask = build_autonomous_model(; capture = true, forcing = (; ρw = custom_mask_sponge))
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_custom_mask)

        # 6. Closures and DefaultBoundaryCondition: DynamicSmagorinsky, non-autonomous AMD, Smagorinsky(Pr=...),
        # and DefaultBoundaryCondition wrapping a time-dependent boundary condition.
        captured_dynamic = build_autonomous_model(; capture = true, closure = DynamicSmagorinsky())
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_dynamic)

        captured_amd_default = build_autonomous_model(; capture = true, closure = AnisotropicMinimumDissipation(FT))
        @test Breeze.TimeSteppers.is_autonomous_step(captured_amd_default) == has_graphs

        poincare_constant = FT(1//3)
        captured_amd_function = build_autonomous_model(; capture = true, closure = AnisotropicMinimumDissipation(FT; Cν = (x, y, z) -> poincare_constant))
        @test !Breeze.TimeSteppers.is_autonomous_step(captured_amd_function)

        captured_smagorinsky_default = build_autonomous_model(; capture = true, closure = SmagorinskyLilly(FT))
        @test Breeze.TimeSteppers.is_autonomous_step(captured_smagorinsky_default) == has_graphs

        non_autonomous_smagorinsky = Oceananigans.TurbulenceClosures.Smagorinskys.Smagorinsky{
            Oceananigans.TurbulenceClosures.ExplicitTimeDiscretization}(FT(16//100), (; ρqᵗ = (x, y, z) -> one(x)))
        @test !Breeze.TimeSteppers.is_autonomous_closure(non_autonomous_smagorinsky)

        time_dependent_default_bc = Oceananigans.BoundaryConditions.DefaultBoundaryCondition(
            FluxBoundaryCondition((x, y, t) -> forcing_amplitude * sin(t)))
        @test !Breeze.TimeSteppers.is_autonomous_bc(time_dependent_default_bc)
        @test Breeze.TimeSteppers.is_autonomous_bc(Oceananigans.BoundaryConditions.DefaultBoundaryCondition(FluxBoundaryCondition(zero(FT))))
    finally
        Breeze.TimeSteppers.capture_time_step!(old_time_step_capture)
        Breeze.CompressibleEquations.capture_acoustic_substeps!(old_acoustic_capture)
        Oceananigans.defaults.FloatType = old_FT
    end
end
