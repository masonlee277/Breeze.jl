include(joinpath(@__DIR__, "setup.jl"))

using Test
using Pkg.Artifacts: ensure_artifact_installed
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Utils: TabulatedFunction, TabulatedFunction1D, launch!, prepare_interpolation
using Oceananigans.Utils.KernelAbstractions: @kernel, @index
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.Thermodynamics: MoistureMassFractions, StaticEnergyState, ThermodynamicConstants, with_temperature
using Breeze.Microphysics.PredictedParticleProperties
using Breeze.Microphysics.PredictedParticleProperties:
    TABLE_1_COLUMN_NAMES,
    TABLE_2_COLUMN_NAMES,
    compute_p3_process_rates,
    ice_integrals_axes,
    ice_terminal_velocities,
    make_lookup_table,
    p3_ice_table_arrays,
    p3_kernel_microphysics,
    p3_process_properties,
    parse_lookup_table_file,
    pin_p3_l2,
    pin_p3_l2!,
    rain_ice_collection_axes,
    rain_terminal_velocities,
    tabulate_rain_from_quadrature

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
    @test wrapped_4d(prepared_4d) ≈ 1.5
    @test wrapped_5d(prepared_5d) ≈ 1.5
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

@testset "Rain tables build on default_arch [$FT]" for FT in test_float_types()
    rain_cpu = tabulate_rain_from_quadrature(RainDrops(FT), CPU(), FT)
    rain_arch = tabulate_rain_from_quadrature(RainDrops(FT), default_arch, FT)

    @test Array(rain_arch.velocity_mass.table) ≈ Array(rain_cpu.velocity_mass.table)
    @test Array(rain_arch.velocity_number.table) ≈ Array(rain_cpu.velocity_number.table)
    @test Array(rain_arch.evaporation.table) ≈ Array(rain_cpu.evaporation.table)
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

@testset "Packed ice tables match scalar tables" begin
    for FT in (Float32, Float64)
        rtol = 2eps(FT)
        p3 = read_lookup_tables(_lookup_table_dir; FT)
        ice = p3.ice
        packed = ice.packed

        if FT === Float32
            @test sizeof(ice) <= 256
            @test sizeof(p3_kernel_microphysics(p3).ice) <= 256
        end

        for log_m in FT.((-16, -15, -10.3, -6.2, -3, -2)),
            Fᶠ in FT.((0, 0.35, 1)),
            Fˡ in FT.((0, 0.25, 1)),
            ρᶠ in FT.((50, 320, 725, 900))
            prep = prepare_interpolation(ice.deposition.ventilation, log_m, Fᶠ, Fˡ, ρᶠ)
            diag_expected = (ice.lambda_limiter.small_q(prep),
                             ice.lambda_limiter.large_q(prep),
                             ice.bulk.mean_density(prep),
                             zero(FT))
            @test all(isapprox.(packed.diagnostic(prep), diag_expected; rtol))

            vent_expected = (ice.deposition.ventilation(prep),
                             ice.deposition.enhanced_ventilation(prep))
            @test all(isapprox.(packed.ventilation(prep), vent_expected; rtol))

            melt_expected = (ice.deposition.small_ice_ventilation_constant(prep),
                             ice.deposition.small_ice_ventilation_reynolds(prep),
                             ice.deposition.large_ice_ventilation_constant(prep),
                             ice.deposition.large_ice_ventilation_reynolds(prep))
            @test all(isapprox.(packed.melting(prep), melt_expected; rtol))

            proc_expected = (ice.collection.aggregation(prep),
                             ice.collection.cloud_collection(prep),
                             ice.fall_speed.mass_weighted(prep),
                             ice.bulk.shedding(prep))
            @test all(isapprox.(packed.process(prep), proc_expected; rtol))

            fs_expected = (ice.fall_speed.mass_weighted(prep),
                           ice.fall_speed.number_weighted(prep))
            @test all(isapprox.(packed.fall_speed(prep), fs_expected; rtol))
        end

        for log_m in FT.((-15, -9.4, -3)),
            log_λ in FT.((2, 3.7, 5.5)),
            Fᶠ in FT.((0, 0.5, 1)),
            Fˡ in FT.((0, 0.4, 1)),
            ρᶠ in FT.((50, 450, 900))
            prep = prepare_interpolation(ice.ice_rain.mass, log_m, log_λ, Fᶠ, Fˡ, ρᶠ)
            ir_expected = (ice.ice_rain.mass(prep), ice.ice_rain.number(prep))
            @test all(isapprox.(packed.rain_ice(prep), ir_expected; rtol))
        end

        # End-to-end equivalence: stripped packed kernel scheme matches unpacked scalar scheme
        p3_packed = p3_kernel_microphysics(p3)
        unpacked_ice = IceParticles(
            ice.minimum_rime_density, ice.maximum_rime_density, ice.maximum_shape_parameter,
            ice.reference_air_density, ice.maximum_mean_diameter, ice.minimum_mean_diameter,
            ice.table_1, ice.table_2, nothing)
        p3_unpacked = PredictedParticlePropertiesMicrophysics(
            p3.minimum_mass_mixing_ratio, p3.minimum_number_mixing_ratio,
            unpacked_ice, p3.rain, p3.cloud, p3.process_rates,
            p3.precipitation_boundary_condition, p3.negative_moisture_correction,
            p3.aerosol, p3.warm_rain_scheme, p3.condensation)

        constants = ThermodynamicConstants(FT)
        ρ = FT(0.95)
        ℳ = P3MicrophysicalState(
            FT(6e-4), FT(1e8), FT(4e-4), FT(2e4),
            FT(5e-4), FT(4e4), FT(2e-4), FT(2e-4 / 450), FT(8e-5),
            FT(0), FT(0), FT(1.5))

        for T in (FT(260), FT(278))
            q = MoistureMassFractions(FT(0.006), ℳ.qᶜˡ + ℳ.qʳ + ℳ.qʷⁱ, ℳ.qⁱ)
            𝒰 = with_temperature(StaticEnergyState(zero(FT), q, zero(FT), FT(8.5e4)), T, constants)

            props_pk = p3_process_properties(p3_packed, ρ, ℳ)
            props_sc = p3_process_properties(p3_unpacked, ρ, ℳ)
            for name in fieldnames(typeof(props_pk))
                @test getfield(props_pk, name) ≈ getfield(props_sc, name) rtol=rtol
            end

            rates_pk = compute_p3_process_rates(p3_packed, ρ, ℳ, 𝒰, constants, props_pk)
            rates_sc = compute_p3_process_rates(p3_unpacked, ρ, ℳ, 𝒰, constants, props_sc)
            for name in fieldnames(typeof(rates_pk))
                @test getfield(rates_pk, name) ≈ getfield(rates_sc, name) rtol=rtol
            end

            v_pk = ice_terminal_velocities(p3_packed, props_pk.qⁱ_total, props_pk.nⁱ,
                                           props_pk.Fᶠ, props_pk.ρᶠ, ρ; Fˡ = props_pk.Fˡ)
            v_sc = ice_terminal_velocities(p3_unpacked, props_sc.qⁱ_total, props_sc.nⁱ,
                                           props_sc.Fᶠ, props_sc.ρᶠ, ρ; Fˡ = props_sc.Fˡ)
            @test v_pk.mass_weighted ≈ v_sc.mass_weighted rtol=rtol
            @test v_pk.number_weighted ≈ v_sc.number_weighted rtol=rtol
        end
    end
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
            for (FT, expected_bytes) in ((Float32, 1_216_000), (Float64, 2_432_000))
                p3_cpu = read_lookup_tables(_lookup_table_dir; FT, arch = CPU())
                p3_gpu = Oceananigans.Architectures.on_architecture(default_arch, p3_cpu)

                gpu_arrays = p3_ice_table_arrays(p3_gpu.ice)
                cpu_arrays = p3_ice_table_arrays(p3_cpu.ice)
                @test length(gpu_arrays) == 1
                @test all(a -> a isa CUDA.CuArray, gpu_arrays)

                low = minimum(a -> UInt(pointer(a)), gpu_arrays)
                high = maximum(a -> UInt(pointer(a)) + UInt(sizeof(a)), gpu_arrays)
                @test Int(high - low) == sum(sizeof, gpu_arrays) == expected_bytes

                for (ca, ga) in zip(cpu_arrays, gpu_arrays)
                    @test Array(ga) == ca
                end

                # Unmaterialized skeleton and GPU->CPU roundtrip both stay valid
                skeleton_gpu = Oceananigans.Architectures.on_architecture(default_arch, IceParticles(FT))
                @test skeleton_gpu isa IceParticles{FT}
                p3_roundtrip = Oceananigans.Architectures.on_architecture(CPU(), p3_gpu)
                @test all(a -> a isa Array, p3_ice_table_arrays(p3_roundtrip.ice))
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

@kernel function _evaluate_packed_ice_tables!(out, p3, log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ)
    i = @index(Global)
    prep1 = prepare_interpolation(p3.ice.fall_speed.mass_weighted, log_m, Fᶠ, Fˡ, ρᶠ)
    prep2 = prepare_interpolation(p3.ice.ice_rain.mass, log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ)
    @inbounds begin
        out[i, 1] = p3.ice.fall_speed.mass_weighted(prep1)
        out[i, 2] = p3.ice.deposition.ventilation(prep1)
        out[i, 3] = p3.ice.bulk.mean_density(prep1)
        out[i, 4] = p3.ice.collection.aggregation(prep1)
        out[i, 5] = p3.ice.lambda_limiter.small_q(prep1)
        out[i, 6] = p3.ice.ice_rain.mass(prep2)
        out[i, 7] = p3.ice.ice_rain.number(prep2)
    end
end

@testset "Packed ice table views match standalone lookups across all columns [$FT]" for FT in test_float_types()
    table1_file = joinpath(_lookup_table_dir, "p3_lookupTable_1.dat-v6.9-2momI")
    raw1, raw2 = parse_lookup_table_file(table1_file, FT)
    p3 = read_lookup_tables(_lookup_table_dir; FT)

    table1_views = (
        number_weighted                = p3.ice.fall_speed.number_weighted,
        mass_weighted                  = p3.ice.fall_speed.mass_weighted,
        aggregation                    = p3.ice.collection.aggregation,
        cloud_collection               = p3.ice.collection.cloud_collection,
        ventilation                    = p3.ice.deposition.ventilation,
        effective_radius               = p3.ice.bulk.effective_radius,
        small_q                        = p3.ice.lambda_limiter.small_q,
        large_q                        = p3.ice.lambda_limiter.large_q,
        reflectivity                   = p3.ice.bulk.reflectivity,
        enhanced_ventilation           = p3.ice.deposition.enhanced_ventilation,
        mean_diameter                  = p3.ice.bulk.mean_diameter,
        mean_density                   = p3.ice.bulk.mean_density,
        slope_parameter                = p3.ice.bulk.slope,
        shape_parameter                = p3.ice.bulk.shape,
        small_ice_ventilation_constant = p3.ice.deposition.small_ice_ventilation_constant,
        small_ice_ventilation_reynolds = p3.ice.deposition.small_ice_ventilation_reynolds,
        large_ice_ventilation_constant = p3.ice.deposition.large_ice_ventilation_constant,
        large_ice_ventilation_reynolds = p3.ice.deposition.large_ice_ventilation_reynolds,
        shedding                       = p3.ice.bulk.shedding,
        cloud_aerosol_collection       = p3.ice.collection.cloud_aerosol_collection,
        ice_aerosol_collection         = p3.ice.collection.ice_aerosol_collection,
    )

    axes1 = ice_integrals_axes(FT)
    axes2 = rain_ice_collection_axes(FT)
    log_m, Fᶠ, Fˡ, ρᶠ = FT(-9.3), FT(0.35), FT(0.25), FT(475)
    log_λʳ = FT(3.4)

    for (column_index, name) in enumerate(TABLE_1_COLUMN_NAMES)
        standalone = RimeDensityIndexedTable4D(make_lookup_table(Array(raw1[column_index, :, :, :, :]), axes1, CPU()))
        packed = table1_views[name]
        @test packed(log_m, Fᶠ, Fˡ, ρᶠ) === standalone(log_m, Fᶠ, Fˡ, ρᶠ)
        @test packed(prepare_interpolation(packed, log_m, Fᶠ, Fˡ, ρᶠ)) ===
              standalone(log_m, Fᶠ, Fˡ, ρᶠ)
    end

    table2_views = (rain_number = p3.ice.ice_rain.number, rain_mass = p3.ice.ice_rain.mass)
    for (column_index, name) in enumerate(TABLE_2_COLUMN_NAMES)
        standalone = RimeDensityIndexedTable5D(make_lookup_table(Array(raw2[column_index, :, :, :, :, :]), axes2, CPU()))
        packed = table2_views[name]
        @test packed(log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ) === standalone(log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ)
        @test packed(prepare_interpolation(packed, log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ)) ===
              standalone(log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ)
    end

    # Non-Int Integer indexing (e.g., Int32 / traced integers) and bounds checking.
    @test p3.ice.fall_speed.mass_weighted.table.table[Int32(1), Int32(1), Int32(1), Int32(1)] ===
          p3.ice.fall_speed.mass_weighted.table.table[1, 1, 1, 1]
    @test p3.ice.ice_rain.mass.table.table[Int32(1), Int32(1), Int32(1), Int32(1), Int32(1)] ===
          p3.ice.ice_rain.mass.table.table[1, 1, 1, 1, 1]
    @test_throws BoundsError p3.ice.fall_speed.mass_weighted.table.table[51, 1, 1, 1]
    @test_throws BoundsError p3.ice.ice_rain.mass.table.table[51, 1, 1, 1, 1]

    # Device execution via `on_architecture(default_arch, p3)` matches host lookups.
    p3_dev = on_architecture(default_arch, p3)
    grid = RectilinearGrid(default_arch, FT; size = (2, 1, 1), extent = (1, 1, 1))
    out_dev = on_architecture(default_arch, zeros(FT, 2, 7))
    launch!(default_arch, grid, (2,), _evaluate_packed_ice_tables!, out_dev, p3_dev, log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ)
    out = Array(out_dev)
    expected = FT[
        p3.ice.fall_speed.mass_weighted(log_m, Fᶠ, Fˡ, ρᶠ),
        p3.ice.deposition.ventilation(log_m, Fᶠ, Fˡ, ρᶠ),
        p3.ice.bulk.mean_density(log_m, Fᶠ, Fˡ, ρᶠ),
        p3.ice.collection.aggregation(log_m, Fᶠ, Fˡ, ρᶠ),
        p3.ice.lambda_limiter.small_q(log_m, Fᶠ, Fˡ, ρᶠ),
        p3.ice.ice_rain.mass(log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ),
        p3.ice.ice_rain.number(log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ),
    ]
    for j in 1:7
        if default_arch isa CPU
            @test out[1, j] === expected[j]
            @test out[2, j] === expected[j]
        else
            @test isapprox(out[1, j], expected[j]; rtol = 8 * eps(FT))
            @test out[2, j] === out[1, j]
        end
    end

    # Direct `grid_moisture_fractions` matches the full microphysical state path to 0 ULP.
    cpu_grid = RectilinearGrid(CPU(), FT; size = (1, 1, 1), extent = (1, 1, 1))
    μ = AtmosphereModels.materialize_microphysical_fields(p3, cpu_grid, NamedTuple())
    ρ = FT(1.05)
    qᵛ = FT(0.012)
    set!(μ.ρqᶜˡ, FT(0.0012))
    set!(μ.ρqʳ, FT(0.0023))
    set!(μ.ρqⁱ, FT(0.0034))
    set!(μ.ρqʷⁱ, FT(0.0005))
    set!(μ.ρnʳ, FT(5e4))
    set!(μ.ρnⁱ, FT(1e5))
    set!(μ.ρqᶠ, FT(0.001))
    set!(μ.ρbᶠ, FT(0.001) / FT(400))
    prognostics = AtmosphereModels.extract_microphysical_prognostics(1, 1, 1, p3, μ)
    ℳ = AtmosphereModels.microphysical_state(p3, ρ, prognostics, nothing, (; u = zero(FT), v = zero(FT), w = zero(FT)))
    @test AtmosphereModels.grid_moisture_fractions(1, 1, 1, cpu_grid, p3, ρ, qᵛ, μ) ===
          AtmosphereModels.moisture_fractions(p3, ℳ, qᵛ)
end
