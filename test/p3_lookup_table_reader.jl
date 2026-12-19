include(joinpath(@__DIR__, "setup.jl"))

using Test
using Pkg.Artifacts: ensure_artifact_installed
using Oceananigans
using Oceananigans.Utils: TabulatedFunction, TabulatedFunction1D
using Breeze.Microphysics.PredictedParticleProperties
using Breeze.Microphysics.PredictedParticleProperties:
    evaluate_at,
    ice_terminal_velocities,
    p3_ice_table_arrays,
    pin_p3_l2,
    pin_p3_l2!,
    prepare_interpolation,
    rain_terminal_velocities

@testset "Rime-density-indexed table transforms" begin
    # Tables that return whichever argument the rime-density index occupies: the last of
    # four for the ice tables, the last of five for the ice-rain tables. The wrappers
    # place the index at different slots, so both need exercising.
    unit_axis = (0.0, 1.0)
    index_axis = (1.0, 5.0)
    table_4d = TabulatedFunction((x1, x2, x3, x4) -> Float64(x4), CPU(), Float64;
                                 range=(unit_axis, unit_axis, unit_axis, index_axis),
                                 points=(2, 2, 2, 5))
    table_5d = TabulatedFunction((x1, x2, x3, x4, x5) -> Float64(x5), CPU(), Float64;
                                 range=(unit_axis, unit_axis, unit_axis, unit_axis,
                                 index_axis),
                                 points=(2, 2, 2, 2, 5))
    wrapped_4d = RimeDensityIndexedTable4D(table_4d)
    wrapped_5d = RimeDensityIndexedTable5D(table_5d)

    # The tabulated rime densities {50, 250, 450, 650, 900} kg/m³ map onto their indices
    # 1..5, and 150 kg/m³ lands halfway between the first two.
    for (rime_density, index) in ((50.0, 1.0), (250.0, 2.0), (450.0, 3.0),
                                 (650.0, 4.0), (900.0, 5.0), (150.0, 1.5))
        @test wrapped_4d(0.5, 0.5, 0.5, rime_density) ≈ index
        @test wrapped_5d(0.5, 0.5, 0.5, 0.5, rime_density) ≈ index
    end

    # Process code reads these tables through the prepared-index path, which applies the
    # transform on its own rather than by way of the call operator above.
    prepared_4d = prepare_interpolation(wrapped_4d, 0.5, 0.5, 0.5, 150.0)
    prepared_5d = prepare_interpolation(wrapped_5d, 0.5, 0.5, 0.5, 0.5, 150.0)
    @test evaluate_at(wrapped_4d, prepared_4d) ≈ 1.5
    @test evaluate_at(wrapped_5d, prepared_5d) ≈ 1.5
end

const _lookup_table_dir = ensure_artifact_installed("P3_lookup_tables", joinpath(dirname(@__DIR__), "Artifacts.toml"))

@testset "Read P3 lookup tables (2momI)" begin
    p3 = read_lookup_tables(_lookup_table_dir; FT=Float64)

    @test p3.ice.lambda_limiter isa IceLambdaLimiter
    @test p3.ice.ice_rain isa IceRainCollection
    @test p3.process_rates.liquid_water_density == 1000

    @test p3.ice.fall_speed.mass_weighted isa RimeDensityIndexedTable4D
    @test p3.ice.deposition.ventilation isa RimeDensityIndexedTable4D
    @test p3.ice.ice_rain.mass isa RimeDensityIndexedTable5D
    @test size(p3.ice.fall_speed.mass_weighted.table.table) == (50, 4, 4, 5)
    @test size(p3.ice.ice_rain.mass.table.table) == (50, 30, 4, 4, 5)

    # Spot-check the first row of 2momI (i_rhor=1, i_Fr=1, i_Fl=1, i_Qnorm=1), where the
    # table gives uns = 0.15624E-03 and ums = 0.35587E-03. Every coordinate below sits on
    # its axis origin -- ρᶠ = 50 kg/m³ is index 1 -- so the interpolation weights are 1 and
    # 0 and the stored entry comes back unrounded. Reading the origin off the axis rather
    # than writing a number below it keeps that true if the tabulated range moves.
    log_m_first = p3.ice.fall_speed.number_weighted.table.range[1][1]
    uns = p3.ice.fall_speed.number_weighted(log_m_first, 0.0, 0.0, 50.0)
    ums = p3.ice.fall_speed.mass_weighted(log_m_first, 0.0, 0.0, 50.0)
    @test uns == 0.15624e-03
    @test ums == 0.35587e-03

    # Rain 1D tables should be populated
    @test p3.rain.velocity_mass isa TabulatedFunction
    @test p3.rain.velocity_number isa TabulatedFunction
    @test p3.rain.evaporation isa TabulatedFunction
end

@testset "Rain tables are computed, not read from file" begin
    p3 = read_lookup_tables(_lookup_table_dir)

    @test p3.rain.velocity_mass isa TabulatedFunction1D
    @test p3.rain.velocity_number isa TabulatedFunction1D

    log_lambda = 3.5
    @test p3.rain.velocity_mass(log_lambda) > 0
end

# The rain quadrature runs before a scheme exists, so `read_lookup_tables` hands it the
# resolved `process_rates.floors`. Nothing else would catch that handoff being dropped:
# at the default divisor (1e-30) the floor cannot bind, so the tables would look correct.
@testset "Configured floors reach the rain tabulation" begin
    FT = Float64

    # The mass-weighted denominator is ∫D³exp(-λD)dD ≈ 6/λ⁴, about 6e-22 at the top of
    # the tabulated range. A divisor above that binds; the default cannot. The resulting
    # velocities are unphysical on purpose: this asserts plumbing, not physics.
    raised = NumericalFloors(FT; divisor = 1e-15)
    raised_p3 = PredictedParticlePropertiesMicrophysics(
        FT; process_rates = ProcessRate(FT; floors = raised))
    default_p3 = PredictedParticlePropertiesMicrophysics(FT)

    @test raised_p3.process_rates.floors.divisor == FT(1e-15)

    # Low λ: the integral is far above either floor, so the tables must agree.
    @test raised_p3.rain.velocity_mass(FT(2.5)) == default_p3.rain.velocity_mass(FT(2.5))

    # High λ: the mass-weighted denominator (≈ 6/λ⁴ ≈ 6e-22 here) falls below the raised
    # floor, so that velocity has to drop.
    @test raised_p3.rain.velocity_mass(FT(5.5)) < default_p3.rain.velocity_mass(FT(5.5))

    # The number-weighted denominator is ∫exp(-λD)dD ≈ 1/λ ≈ 3e-6, still far above the
    # raised floor, so it must be untouched. Asserting the asymmetry catches a floor
    # applied where it does not belong.
    @test raised_p3.rain.velocity_number(FT(5.5)) == default_p3.rain.velocity_number(FT(5.5))
end

@testset "PredictedParticlePropertiesMicrophysics constructor with lookup tables" begin
    # Test constructor interface
    p3 = PredictedParticlePropertiesMicrophysics()
    @test p3 isa PredictedParticlePropertiesMicrophysics
    @test p3.ice.ice_rain.number isa RimeDensityIndexedTable5D
end

@testset "Process rates with table-loaded ice integrals" begin
    p3 = PredictedParticlePropertiesMicrophysics()

    FT = Float64
    qⁱ = FT(1e-4)    # ice mass mixing ratio
    nⁱ = FT(1e5)     # ice number
    qʳ = FT(1e-4)    # rain mass mixing ratio
    nʳ = FT(1e5)     # rain number
    Fᶠ = FT(0.5)     # rime fraction
    ρᶠ = FT(400.0)   # rime density
    Fˡ = FT(0.0)     # liquid fraction
    ρ  = FT(0.8)     # air density

    # Ice terminal velocities should be physical
    vⁱ = ice_terminal_velocities(p3, qⁱ, nⁱ, Fᶠ, ρᶠ, ρ; Fˡ)
    @test 0 < vⁱ.mass_weighted < 50
    @test 0 < vⁱ.number_weighted < 50

    # Rain terminal velocity
    vʳ = rain_terminal_velocities(p3, qʳ, nʳ, ρ)
    @test 0 < vʳ.mass_weighted < 20
    @test 0 < vʳ.number_weighted < 20
end

@testset "P3 L2 cache persistence and contiguous GPU table slab" begin
    original_pin = pin_p3_l2()
    try
        @test pin_p3_l2!(false) === false
        @test pin_p3_l2() === false
        @test pin_p3_l2!(true) === true
        @test pin_p3_l2() === true

        # Strict BREEZE_PIN_P3_L2 environment variable parsing
        for val in (nothing, "", "  ", "0", "false", "FALSE", " No ", "off")
            withenv("BREEZE_PIN_P3_L2" => val) do
                @test Breeze.parse_p3_l2_pin_env() === false
            end
        end
        for val in ("1", "true", "TRUE", " Yes ", "on")
            withenv("BREEZE_PIN_P3_L2" => val) do
                @test Breeze.parse_p3_l2_pin_env() === true
            end
        end
        for bad in ("ture", "2", "maybe")
            withenv("BREEZE_PIN_P3_L2" => bad) do
                @test_throws ArgumentError Breeze.parse_p3_l2_pin_env()
            end
        end

        if default_arch isa GPU
            for (FT, expected_bytes) in ((Float32, 1_296_000), (Float64, 2_592_000))
                p3_cpu = read_lookup_tables(_lookup_table_dir; FT, arch = CPU())
                p3_gpu = Oceananigans.Architectures.on_architecture(default_arch, p3_cpu)

                gpu_arrays = p3_ice_table_arrays(p3_gpu.ice)
                cpu_arrays = p3_ice_table_arrays(p3_cpu.ice)
                @test length(gpu_arrays) == 23
                @test all(a -> a isa CUDA.CuArray{FT}, gpu_arrays)

                low = minimum(a -> UInt(pointer(a)), gpu_arrays)
                high = maximum(a -> UInt(pointer(a)) + UInt(sizeof(a)), gpu_arrays)
                @test Int(high - low) == sum(sizeof, gpu_arrays) == expected_bytes

                # Sliced GPU tables must survive GC, CUDA.reclaim(), and same-size overwrite
                # after the temporary backing slab leaves scope.
                GC.gc(true)
                CUDA.reclaim()
                CUDA.synchronize()
                poison = CUDA.fill(FT(-999), sum(length, gpu_arrays))
                CUDA.synchronize()

                for (ca, ga) in zip(cpu_arrays, gpu_arrays)
                    @test Array(ga) == ca
                end
                CUDA.unsafe_free!(poison)

                # Unmaterialized skeleton and GPU->CPU roundtrip both stay valid
                skeleton_gpu = Oceananigans.Architectures.on_architecture(default_arch, IceParticles(FT))
                @test skeleton_gpu isa IceParticles{FT}
                p3_roundtrip = Oceananigans.Architectures.on_architecture(CPU(), p3_gpu)
                @test all(a -> a isa Array{FT}, p3_ice_table_arrays(p3_roundtrip.ice))
            end
        end

        # End-to-end AtmosphereModel stepping with BREEZE_PIN_P3_L2 disabled vs enabled
        # must remain bitwise identical on both CPU and GPU.
        FT = Float32
        function run_p3_steps(pin_enabled::Bool)
            grid = RectilinearGrid(default_arch, FT; size = (2, 2, 2), extent = (2000, 2000, 2000))
            constants = Breeze.ThermodynamicConstants(FT)
            reference_state = Breeze.ReferenceState(grid, constants; base_pressure = FT(101325),
                                                    potential_temperature = FT(270))
            dynamics = Breeze.PrescribedDynamics(reference_state)
            microphysics = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants = constants)
            model = Breeze.AtmosphereModel(grid; dynamics, thermodynamic_constants = constants, microphysics)
            set!(model; θ = FT(270), qᵛ = FT(0.008), ρqᶜˡ = FT(5e-4), ρqʳ = FT(2e-4), ρnʳ = FT(1e3),
                        ρqⁱ = FT(3e-4), ρnⁱ = FT(5e4), ρqᶠ = FT(1e-4), ρbᶠ = FT(2e-7))
            pin_p3_l2!(pin_enabled)
            for _ in 1:2
                time_step!(model, FT(1))
            end
            fields = Oceananigans.prognostic_fields(model)
            return NamedTuple{keys(fields)}(map(f -> Array(interior(f)), values(fields)))
        end

        state_unpinned = run_p3_steps(false)
        state_pinned = run_p3_steps(true)
        for name in keys(state_unpinned)
            @test state_pinned[name] == state_unpinned[name]
        end
    finally
        pin_p3_l2!(original_pin)
    end
end
