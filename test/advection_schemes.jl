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
