include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Oceananigans
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, FluxBoundaryCondition
using Oceananigans.TimeSteppers: compute_flux_bc_tendencies!, update_state!
using Test

@testset "Advection scheme configuration [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))
    constants = ThermodynamicConstants()

    p₀ = FT(101325)
    θ₀ = FT(300)
    reference_state = ReferenceState(grid, constants, base_pressure=p₀, potential_temperature=θ₀)
    dynamics = AnelasticDynamics(reference_state)

    # Every configuration builds both formulations, but time-steps only one of them: they alternate,
    # so each formulation is stepped under three advection configurations and each configuration
    # once, without compiling the time step twelve times.

    @testset "Default advection schemes" begin
        static_energy_model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics,
                                              formulation=:StaticEnergy)
        potential_temperature_model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics,
                                                      formulation=:LiquidIcePotentialTemperature)

        @test static_energy_model.advection.ρs isa Centered
        @test potential_temperature_model.advection.ρθ isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa Centered
            @test model.advection.ρqᵛ isa Centered
        end
        time_step!(static_energy_model, 1)
    end

    @testset "Unified advection parameter" begin
        static_energy_model = AtmosphereModel(grid; thermodynamic_constants=constants,
                                              dynamics, formulation=:StaticEnergy, advection=WENO())

        potential_temperature_model= AtmosphereModel(grid; thermodynamic_constants=constants,
                                                     dynamics, formulation=:LiquidIcePotentialTemperature, advection=WENO())

        @test static_energy_model.advection.ρs isa WENO
        @test potential_temperature_model.advection.ρθ isa WENO

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa WENO
            @test model.advection.ρqᵛ isa WENO
        end
        time_step!(potential_temperature_model, 1)
    end

    @testset "Separate momentum and tracer advection" begin
        kw = (thermodynamic_constants=constants, momentum_advection = WENO(), scalar_advection = Centered(order=2))
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa Centered
        @test potential_temperature_model.advection.ρθ isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa WENO
            @test model.advection.ρqᵛ isa Centered
        end
        time_step!(static_energy_model, 1)
    end

    @testset "FluxFormAdvection for momentum and tracers" begin
        advection = FluxFormAdvection(WENO(), WENO(), Centered(order=2))
        kw = (; thermodynamic_constants=constants, advection)
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa FluxFormAdvection
        @test static_energy_model.advection.ρs.x isa WENO
        @test static_energy_model.advection.ρs.y isa WENO
        @test static_energy_model.advection.ρs.z isa Centered

        @test potential_temperature_model.advection.ρθ isa FluxFormAdvection
        @test potential_temperature_model.advection.ρθ.x isa WENO
        @test potential_temperature_model.advection.ρθ.y isa WENO
        @test potential_temperature_model.advection.ρθ.z isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa FluxFormAdvection
            @test model.advection.ρqᵛ isa FluxFormAdvection
            @test model.advection.ρqᵛ.x isa WENO
            @test model.advection.ρqᵛ.y isa WENO
            @test model.advection.ρqᵛ.z isa Centered
        end
        time_step!(potential_temperature_model, 1)
    end

    @testset "Tracer advection with user tracers" begin
        kw = (thermodynamic_constants=constants, tracers = :c, scalar_advection = UpwindBiased(order=1))
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa UpwindBiased
        @test potential_temperature_model.advection.ρθ isa UpwindBiased

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa Centered
            @test model.advection.ρqᵛ isa UpwindBiased
            @test model.advection.c isa UpwindBiased
        end
        time_step!(static_energy_model, 1)
    end

    @testset "Mixed configuration with tracers" begin
        scalar_advection = (; c=Centered(order=2), ρqᵛ=WENO())
        kw = (thermodynamic_constants=constants, tracers = :c, momentum_advection = WENO(), scalar_advection)
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa Centered
        @test potential_temperature_model.advection.ρθ isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa WENO
            @test model.advection.ρqᵛ isa WENO
            @test model.advection.c isa Centered
        end
        time_step!(potential_temperature_model, 1)
    end

    @testset "Streaming momentum WENO5 parity with Coriolis, forcing, and flux BCs" begin
        tolerance = FT === Float64 ? 1e-12 : 1f-5
        sentinel = FT(777)
        ρu_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(-5//100)))
        ρv_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(3//100)))
        horizontal_forcing_amplitude = FT(1e-3)
        vertical_forcing_amplitude = FT(5e-4)
        horizontal_wavenumber = FT(2π / 1000)
        vertical_wavenumber = FT(π / 1000)
        forcing = (; ρu = Forcing((x, y, z, t) -> horizontal_forcing_amplitude * sin(horizontal_wavenumber * x)),
                     ρv = Forcing((x, y, z, t) -> -horizontal_forcing_amplitude * cos(horizontal_wavenumber * y)),
                     ρw = Forcing((x, y, z, t) -> vertical_forcing_amplitude * sin(vertical_wavenumber * z)))

        function build_model()
            model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics,
                                    momentum_advection = WENO(FT; order=5),
                                    coriolis = FPlane(FT; f=FT(1e-4)),
                                    closure = ScalarDiffusivity(FT; ν=FT(1e-2), κ=FT(1e-2)),
                                    boundary_conditions = (; ρu=ρu_bcs, ρv=ρv_bcs),
                                    forcing)
            set!(model;
                 u = (x, y, z) -> FT(5) + FT(3) * sin(2π * x / 1000) * cos(2π * y / 1000) * cos(π * z / 1000),
                 v = (x, y, z) -> -FT(4) + FT(5//2) * cos(2π * x / 1000) * sin(2π * y / 1000) * cos(π * z / 1000),
                 w = (x, y, z) -> FT(10) * sin(π * z / 1000) * sin(2π * x / 1000) * cos(2π * y / 1000),
                 θ = (x, y, z) -> θ₀ + FT(2) * sin(2π * x / 1000) * sin(π * z / 1000))
            for name in (:ρu, :ρv, :ρw)
                fill!(model.timestepper.Gⁿ[name], sentinel)
            end
            update_state!(model; compute_tendencies=true)
            compute_flux_bc_tendencies!(model)
            return model
        end

        baseline = withenv("OCEANANIGANS_WENO5_Z_STREAMING" => "0", "OCEANANIGANS_WENO5_CP_ASYNC" => "0") do
            build_model()
        end

        Nx, Ny, Nz = size(grid)
        for (streaming_env, async_env) in (("1", "0"), ("0", "1"), ("1", "1"))
            candidate = withenv("OCEANANIGANS_WENO5_Z_STREAMING" => streaming_env,
                                "OCEANANIGANS_WENO5_CP_ASYNC"    => async_env) do
                build_model()
            end
            for name in (:ρu, :ρv, :ρw)
                candidate_tendency = Array(interior(candidate.timestepper.Gⁿ[name]))
                baseline_tendency = Array(interior(baseline.timestepper.Gⁿ[name]))
                @test all(isfinite, candidate_tendency)
                @test !any(==(sentinel), candidate_tendency[1:Nx, 1:Ny, 1:Nz])
                @test isapprox(candidate_tendency, baseline_tendency; rtol=tolerance, atol=tolerance)
            end
        end
    end
end

@testset "Tracer halos stay finite where the total density is zero [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000),
                           halo=(5, 5, 5), topology=(Bounded, Bounded, Bounded))
    model = AtmosphereModel(grid; tracers=(:a,))
    set!(model; u = 1)
    set!(model.tracers.a, 1)

    ρ = Array(parent(Breeze.AtmosphereModels.total_density(model.dynamics)))
    @test any(iszero, ρ)   # the outer halo a mirror fill cannot reach

    time_step!(model, 1)
    @test !any(isnan, Array(parent(model.tracers.a)))
    @test all(isfinite, Array(interior(model.tracers.a)))
end

@testset "Paired scalar advection tendencies match per-scalar evaluation [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    # Nx = 32, Ny = 8 exercises the (32, 4) CUDA advection workgroup on GPU
    grid = RectilinearGrid(default_arch, FT; size=(32, 8, 12), halo=(5, 5, 5),
                           x=(0, 32_000), y=(0, 8_000), z=(0, 12_000),
                           topology=(Periodic, Periodic, Bounded))
    constants = ThermodynamicConstants(FT)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = TKEBasedTurbulenceClosure(FT)
    adaptive_implicit = Oceananigans.Advection.AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5))
    bounded_weno = WENO(FT; order=5, bounds=(zero(FT), FT(Inf)), time_discretization=adaptive_implicit)
    scalar_advection = (ρθ = WENO(FT; order=5, time_discretization=adaptive_implicit),
                        ρqᵛ = bounded_weno, ρa = bounded_weno, ρb = bounded_weno,
                        ρc = bounded_weno, ρd = bounded_weno, ρe = bounded_weno)
    forcing = (; ρc = Forcing((x, y, z, t, parameter) -> parameter; parameters=FT(1e-6)))
    boundary_conditions = (; ρd = FieldBoundaryConditions(bottom=ValueBoundaryCondition(FT(2e-3))))

    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, closure,
                            tracers=(:ρa, :ρb, :ρc, :ρd),
                            momentum_advection=WENO(FT; order=5, time_discretization=adaptive_implicit),
                            scalar_advection, forcing, boundary_conditions)

    set!(model; ρ=model.dynamics.reference_state.density, θ=300,
                u=(x, y, z) -> FT(15) * sin(FT(2π) * x / FT(32_000)),
                v=(x, y, z) -> FT(-12) * cos(FT(2π) * y / FT(8_000)),
                w=(x, y, z) -> FT(4) * sin(FT(π) * z / FT(12_000)),
                qᵛ=(x, y, z) -> FT(1e-2) * (FT(1) + FT(0.5) * sin(FT(4π) * x / FT(32_000)) * sin(FT(π) * z / FT(12_000))),
                ρa=(x, y, z) -> FT(1e-3) * max(zero(FT), sin(FT(4π) * x / FT(32_000))),
                ρb=(x, y, z) -> FT(2e-3) * max(zero(FT), cos(FT(2π) * y / FT(8_000))),
                ρc=(x, y, z) -> FT(5e-4) * (FT(1) + sin(FT(π) * z / FT(12_000))),
                ρd=(x, y, z) -> FT(5e-4) * (FT(1) + cos(FT(π) * z / FT(12_000))),
                ρe=(x, y, z) -> FT(0.1) * exp(-z / FT(3_000)))
    time_step!(model, FT(8))

    AM = Breeze.AtmosphereModels
    AM.tracer_density_to_specific!(model)
    model_fields = Oceananigans.fields(model)
    advecting_velocities = AM.transport_velocities(model)
    common_args = AM.scalar_tendency_arguments(model, model_fields, advecting_velocities)
    scalars = AM.specific_scalar_fields(model)
    all_names = (AM.moisture_prognostic_name(model.microphysics), keys(scalars)...)

    for kernel in (AM.compute_scalar_tendency!, AM.add_scalar_tendency!)
        # Seed Gⁿ with distinct values so `add_scalar_tendency!` tests accumulation
        for (scalar_index, name) in enumerate(all_names)
            fill!(parent(model.timestepper.Gⁿ[name]), FT(1e-7 * scalar_index))
        end

        reference_tendencies = Dict{Symbol, Array{FT, 3}}()
        for (scalar_index, name) in enumerate(all_names)
            G_reference = CenterField(grid)
            copyto!(parent(G_reference), parent(model.timestepper.Gⁿ[name]))
            field = scalar_index == 1 ? AM.specific_prognostic_moisture(model) : scalars[name]
            args = (field, Val(scalar_index + 1), Val(name), model.forcing[name], model.advection[name], common_args...)
            AM.launch_scalar_tendency!(kernel, default_arch, grid, Val(name), G_reference, args)
            reference_tendencies[name] = Array(interior(G_reference))
        end

        AM.compute_scalar_tendencies!(model, model_fields, advecting_velocities, kernel)

        for name in all_names
            got = Array(interior(model.timestepper.Gⁿ[name]))
            reference = reference_tendencies[name]
            scale = max(maximum(abs, reference), one(FT))
            @test isapprox(got, reference; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
        end
    end

    AM.tracer_specific_to_density!(model)
end

@testset "Velocity-grouped P3 batched advection and sparsity-grouped limiters [$FT]" for FT in test_float_types()
    grid = RectilinearGrid(default_arch, FT; size=(8, 8, 8), halo=(5, 5, 5),
                           x=(0, 16_000), y=(0, 16_000), z=(0, 16_000),
                           topology=(Periodic, Periodic, Bounded))
    constants = ThermodynamicConstants(FT)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    p3 = P3Microphysics(FT)
    closure = ScalarDiffusivity(VerticallyImplicitTimeDiscretization(), Oceananigans.TurbulenceClosures.VerticalFormulation(); ν=FT(1e-2), κ=FT(1e-2))
    adaptive_implicit = AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5))
    scalar_advection = WENO(FT; order=5, bounds=(zero(FT), FT(Inf)), time_discretization=adaptive_implicit)

    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants,
                            microphysics=p3, closure, tracers=:ρe,
                            momentum_advection=WENO(FT; order=5, time_discretization=adaptive_implicit),
                            scalar_advection)

    set!(model; ρ=model.dynamics.reference_state.density, θ=300,
                u=(x, y, z) -> FT(12) * sin(FT(2π) * x / FT(16_000)),
                v=(x, y, z) -> FT(-10) * cos(FT(2π) * y / FT(16_000)),
                w=(x, y, z) -> FT(3) * sin(FT(π) * z / FT(16_000)),
                qᵛ=(x, y, z) -> FT(0.012) * exp(-z / FT(3_000)),
                qᶜˡ=(x, y, z) -> (z > 2000 && z < 8000 && x < 8_000) ? FT(5e-4) : FT(0),
                qʳ=(x, y, z) -> (z < 6000 && x < 8_000) ? FT(6e-4) : FT(0),
                nʳ=(x, y, z) -> (z < 6000 && x < 8_000) ? FT(8e2) : FT(0),
                qⁱ=(x, y, z) -> (z > 6000 && z < 14000 && x < 10_000) ? FT(4e-4) : FT(0),
                nⁱ=(x, y, z) -> (z > 6000 && z < 14000 && x < 10_000) ? FT(1e4) : FT(0),
                qᶠ=(x, y, z) -> (z > 6000 && z < 14000 && x < 10_000) ? FT(1e-4) : FT(0),
                bᶠ=(x, y, z) -> (z > 6000 && z < 14000 && x < 10_000) ? FT(2e-7) : FT(0),
                qʷⁱ=(x, y, z) -> (z > 6000 && z < 10000 && x < 8_000) ? FT(5e-5) : FT(0),
                ρe=(x, y, z) -> FT(0.2) * exp(-z / FT(4_000)))
    time_step!(model, FT(5))

    AM = Breeze.AtmosphereModels

    # Verify grouped limiters + single batched bottom/top halo fill match per-scalar updates
    fields_map = AM.reconstructed_fields(model, model.advection)
    ref_limiters = Dict{Symbol, Array{FT, 3}}()
    for (name, scheme) in pairs(model.advection)
        field = fields_map[name]
        if scheme isa Oceananigans.Advection.BoundsPreservingWENO && !isnothing(field)
            fill!(parent(scheme.bounds.limiter), zero(FT))
            Oceananigans.Advection.update_bounds_preserving_limiter!(scheme, grid, field)
            ref_limiters[name] = Array(parent(scheme.bounds.limiter))
            fill!(parent(scheme.bounds.limiter), zero(FT))
        end
    end
    Oceananigans.Advection.update_advection!(model.advection, model)
    for (name, ref) in ref_limiters
        got = Array(parent(model.advection[name].bounds.limiter))
        @test got == ref
    end

    # Verify grouped scalar advection matches per-scalar `scalar_tendency` across all 10 P3 + TKE scalars
    AM.tracer_density_to_specific!(model)
    model_fields = Oceananigans.fields(model)
    advecting_velocities = AM.transport_velocities(model)
    common_args = AM.scalar_tendency_arguments(model, model_fields, advecting_velocities)
    scalars = AM.specific_scalar_fields(model)
    all_names = (AM.moisture_prognostic_name(model.microphysics), keys(scalars)...)

    for kernel in (AM.compute_scalar_tendency!, AM.add_scalar_tendency!)
        for (scalar_index, name) in enumerate(all_names)
            fill!(parent(model.timestepper.Gⁿ[name]), FT(1e-7 * scalar_index))
        end

        reference_tendencies = Dict{Symbol, Array{FT, 3}}()
        for (scalar_index, name) in enumerate(all_names)
            G_reference = CenterField(grid)
            copyto!(parent(G_reference), parent(model.timestepper.Gⁿ[name]))
            field = scalar_index == 1 ? AM.specific_prognostic_moisture(model) : scalars[name]
            args = (field, Val(scalar_index + 1), Val(name), model.forcing[name], model.advection[name], common_args...)
            AM.launch_scalar_tendency!(kernel, default_arch, grid, Val(name), G_reference, args)
            reference_tendencies[name] = Array(interior(G_reference))
        end

        # Launch only the grouped advective scalar tendencies (excluding fused P3 microphysics source)
        grouped_names = (map(Val, keys(scalars))..., Val(AM.moisture_prognostic_name(model.microphysics)))
        grouped_fields = (values(scalars)..., AM.specific_prognostic_moisture(model))
        AM.launch_grouped_scalar_tendencies!(grouped_names, grouped_fields, kernel, model, model_fields, advecting_velocities)

        for name in all_names
            got = Array(interior(model.timestepper.Gⁿ[name]))
            reference = reference_tendencies[name]
            scale = max(maximum(abs, reference), one(FT))
            @test isapprox(got, reference; rtol=64 * eps(FT), atol=64 * eps(FT) * scale)
        end
    end

    AM.tracer_specific_to_density!(model)
end
