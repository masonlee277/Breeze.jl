include("setup.jl")

using Test: @testset, @test, @test_throws
using Oceananigans: Oceananigans, RectilinearGrid, Periodic, Bounded, CPU, Centered,
                    fields, prognostic_fields, interior, set!, time_step!
using Breeze: Breeze, AtmosphereModel, CompressibleDynamics, SplitExplicitTimeDiscretization,
              P3Microphysics, ThermodynamicConstants
using Breeze.AtmosphereModels: AtmosphereModels as AM
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticleProperties as P3Mod,
                                                       AerosolActivation, AerosolMode, P3FallSpeedResult
using Breeze.TimeSteppers: TimeSteppers as TS

function build_compressible_tracer_model(grid; post_loop_scalar_tendencies = false, advection = Centered(order = 2))
    FT = eltype(grid)
    constants = ThermodynamicConstants(FT)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps = 2))
    return AtmosphereModel(grid;
                           dynamics,
                           thermodynamic_constants = constants,
                           tracers = (:c1, :c2),
                           momentum_advection = advection,
                           scalar_advection = advection,
                           timestepper = :AcousticRungeKutta3,
                           timestepper_kwargs = (; post_loop_scalar_tendencies))
end

@testset "Breeze runtime hooks and sparse dispatch" begin
    @testset "Coupled P3 floor flush conservation and stratospheric threshold" begin
        constants = ThermodynamicConstants(Float64)

        for with_aerosol in (false, true)
            aerosol = with_aerosol ? AerosolActivation(AerosolMode(Float64)) : nothing
            p3 = P3Microphysics(Float64; thermodynamic_constants = constants, aerosol)
            q_floor = p3.minimum_mass_mixing_ratio

            # Test both tropospheric (ρ = 1.0 kg/m³) and stratospheric (ρ = 0.025 kg/m³) air
            for ρ in (1.0, 0.025)
                # 3 cells along x: (1) above q_floor, (2) below q_floor (all species), (3) clear air
                ρqᵛ  = fill(ρ * 1e-4, 3, 1, 1)
                ρqᶜˡ = zeros(3, 1, 1)
                ρnᶜˡ = zeros(3, 1, 1)
                ρqʳ  = zeros(3, 1, 1)
                ρnʳ  = zeros(3, 1, 1)
                ρqⁱ  = zeros(3, 1, 1)
                ρqʷⁱ = zeros(3, 1, 1)
                ρnⁱ  = zeros(3, 1, 1)
                ρqᶠ  = zeros(3, 1, 1)
                ρbᶠ  = zeros(3, 1, 1)

                # Cell 1: q = 2e-14 > 1e-14 kg/kg (at ρ = 0.025, ρq = 5e-16 < 1e-14 kg/m³ -> MUST NOT flush!)
                ρqᶜˡ[1, 1, 1] = ρ * (2.0 * q_floor)
                ρnᶜˡ[1, 1, 1] = 1e6
                ρqʳ[1, 1, 1]  = ρ * (2.0 * q_floor)
                ρnʳ[1, 1, 1]  = 1e3
                ρqⁱ[1, 1, 1]  = ρ * (1.2 * q_floor)
                ρqʷⁱ[1, 1, 1] = ρ * (1.0 * q_floor)
                ρnⁱ[1, 1, 1]  = 2e4
                ρqᶠ[1, 1, 1]  = ρ * (0.5 * q_floor)
                ρbᶠ[1, 1, 1]  = 1e-17

                # Cell 2: all species strictly below q_floor -> MUST flush to ρqᵛ and zero coupled moments
                ρqᶜˡ[2, 1, 1] = ρ * (0.5 * q_floor)
                ρnᶜˡ[2, 1, 1] = 5e5
                ρqʳ[2, 1, 1]  = ρ * (0.4 * q_floor)
                ρnʳ[2, 1, 1]  = 1e2
                ρqⁱ[2, 1, 1]  = ρ * (0.3 * q_floor)
                ρqʷⁱ[2, 1, 1] = ρ * (0.2 * q_floor)
                ρnⁱ[2, 1, 1]  = 2e3
                ρqᶠ[2, 1, 1]  = ρ * (0.1 * q_floor)
                ρbᶠ[2, 1, 1]  = 1e-18

                μ = with_aerosol ?
                    (; ρqᶜˡ, ρnᶜˡ, ρqʳ, ρnʳ, ρqⁱ, ρqʷⁱ, ρnⁱ, ρqᶠ, ρbᶠ) :
                    (; ρqᶜˡ, ρqʳ, ρnʳ, ρqⁱ, ρqʷⁱ, ρnⁱ, ρqᶠ, ρbᶠ)

                flushed_expected = ρqᶜˡ[2, 1, 1] + ρqʳ[2, 1, 1] + (ρqⁱ[2, 1, 1] + ρqʷⁱ[2, 1, 1])
                ρᵈ_cell2 = ρ - (ρqᵛ[2, 1, 1] + flushed_expected)
                total_before = ρᵈ_cell2 + ρqᵛ[2, 1, 1] + ρqᶜˡ[2, 1, 1] + ρqʳ[2, 1, 1] + ρqⁱ[2, 1, 1] + ρqʷⁱ[2, 1, 1]
                vapor_before = ρqᵛ[2, 1, 1]

                # Val(false) is a compile-time no-op
                AM.flush_p3_subfloor!(2, 1, 1, p3, μ, ρqᵛ, ρ, Val(false))
                @test ρqᶜˡ[2, 1, 1] == ρ * (0.5 * q_floor)
                @test ρqᵛ[2, 1, 1] == vapor_before

                # Val(true) flushes cell 2, preserves cell 1 (even when ρq < 1e-14 at ρ = 0.025!), and skips cell 3
                for i in 1:3
                    AM.flush_p3_subfloor!(i, 1, 1, p3, μ, ρqᵛ, ρ, Val(true))
                end

                # Cell 1 untouched (proves mixing-ratio threshold q < 1e-14, NOT ρq < 1e-14)
                @test ρqᶜˡ[1, 1, 1] == ρ * (2.0 * q_floor)
                @test ρqʳ[1, 1, 1]  == ρ * (2.0 * q_floor)
                @test ρnʳ[1, 1, 1]  == 1e3
                @test ρqⁱ[1, 1, 1]  == ρ * (1.2 * q_floor)
                @test ρqʷⁱ[1, 1, 1] == ρ * (1.0 * q_floor)
                @test ρnⁱ[1, 1, 1]  == 2e4
                with_aerosol && @test ρnᶜˡ[1, 1, 1] == 1e6

                # Cell 2 condensates and coupled moments zeroed
                @test ρqᶜˡ[2, 1, 1] == 0.0
                with_aerosol && @test ρnᶜˡ[2, 1, 1] == 0.0
                @test ρqʳ[2, 1, 1]  == 0.0
                @test ρnʳ[2, 1, 1]  == 0.0
                @test ρqⁱ[2, 1, 1]  == 0.0
                @test ρqʷⁱ[2, 1, 1] == 0.0
                @test ρnⁱ[2, 1, 1]  == 0.0
                @test ρqᶠ[2, 1, 1]  == 0.0
                @test ρbᶠ[2, 1, 1]  == 0.0

                # Exact 0-ULP total mass conservation (ρᵈ + ρqᵛ + Σρqᶜ)
                total_after = ρᵈ_cell2 + ρqᵛ[2, 1, 1] + ρqᶜˡ[2, 1, 1] + ρqʳ[2, 1, 1] + ρqⁱ[2, 1, 1] + ρqʷⁱ[2, 1, 1]
                @test total_after == total_before
                @test ρqᵛ[2, 1, 1] == vapor_before + flushed_expected

                # Cell 3 clear air untouched
                @test ρqᵛ[3, 1, 1] == ρ * 1e-4
            end
        end
    end

    @testset "Leftovers of water are zero [$FT]" for FT in (Float32, Float64)
        P3State = Breeze.Microphysics.PredictedParticleProperties
        largest = FT(P3State.LARGEST_LEFTOVER)
        cleared = [largest, -largest, prevfloat(largest), FT(1e-30), -nextfloat(zero(FT)), -zero(FT)]
        kept = [nextfloat(largest), -nextfloat(largest), FT(1e-20), FT(-3e-9), one(FT), FT(NaN), zero(FT)]
        values = [cleared; kept]
        names = (:ρqᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ)
        μ = NamedTuple{names}(ntuple(_ -> reshape(copy(values), :, 1, 1), 8))
        foreach(i -> P3State.clear_leftovers!(P3State.water_fields(μ), i, 1, 1), eachindex(values))
        for field in μ       # each for itself, and all others keep every bit
            @test all(x -> x === zero(FT), field[eachindex(cleared)])
            @test all(field[length(cleared)+1:end] .=== kept)
        end
    end

    @testset "VerticalTridiagonalKernels and compile hints" begin
        @test typeof(AM._solve_density_weighted_tridiagonal_z!) <: Breeze.VerticalTridiagonalKernels
        @test typeof(Breeze.CompressibleEquations._solve_density_weighted_columns_in_place_z!) <: Breeze.VerticalTridiagonalKernels
        @test typeof(Breeze.CompressibleEquations._solve_tridiagonal_columns_in_place_z!) <: Breeze.VerticalTridiagonalKernels
        @test typeof(Breeze.CompressibleEquations._build_and_solve_implicit_advection_predictors!) <: Breeze.VerticalTridiagonalKernels
        @test typeof(Breeze.CompressibleEquations._solve_vertical_momentum_and_recover!) <: Breeze.VerticalTridiagonalKernels
        @test Breeze.VerticalTridiagonalKernels <: Breeze.Float32FastMathKernels
        @test typeof(P3Mod._p3_warm_tendencies_sparse_warp_kernel!) <: Breeze.Float32FastMathKernels
        @test typeof(P3Mod._p3_ice_tendencies_compacted_kernel!) <: Breeze.P3HeavyKernels
        @test typeof(P3Mod._p3_ice_tendencies_sparse_warp_kernel!) <: Breeze.P3HeavyKernels
        @test string(Breeze.KernelCompileHints()) == "Breeze.KernelCompileHints(false, false, 0, false)"
    end

    grid = RectilinearGrid(CPU(), Float32; size = (4, 4, 6), extent = (4e3, 4e3, 6e3),
                           topology = (Periodic, Periodic, Bounded))

    @testset "Sparse warp mask, P3 ice dispatch, and CLC worksteal hooks" begin
        @test_throws ArgumentError P3Mod.p3_ice_dispatch_mode!(:invalid)
        for mode in (:compacted, :sparse_warp, :dense)
            P3Mod.p3_ice_dispatch_mode!(mode)
            @test P3Mod.p3_ice_dispatch_mode() === mode
        end
        P3Mod.p3_ice_dispatch_mode!(:compacted)

        P3Mod.p3_clc_worksteal!(true)
        @test P3Mod.p3_clc_worksteal()
        P3Mod.p3_clc_worksteal!(false)

        # Verify workspace allocation and microphysical_model_fields stripping
        p3 = P3Microphysics(Float32; thermodynamic_constants = ThermodynamicConstants(Float32))
        P3Mod.sparse_warp_sedimentation!(true)
        P3Mod.p3_ice_dispatch_mode!(:sparse_warp)
        μ = try
            AM.materialize_microphysical_fields(p3, grid, NamedTuple())
        finally
            P3Mod.sparse_warp_sedimentation!(false)
            P3Mod.p3_ice_dispatch_mode!(:compacted)
        end

        @test haskey(μ, :sedimentation_active_warps)
        @test haskey(μ, :ice_warp_mask)
        model_μ = AM.microphysical_model_fields(p3, μ)
        @test !haskey(model_μ, :sedimentation_active_warps)
        @test !haskey(model_μ, :ice_warp_mask)

        # Verify mark_p3_sedimentation_warps! marks BOTH k and k - 1 faces accurately
        sed_mask = μ.sedimentation_active_warps
        AM.reset_warp_mask!(sed_mask)
        nonzero_fall = P3FallSpeedResult{Float32}(0.0f0, 0.0f0, 2.5f0, 2.5f0, 0.0f0, 0.0f0)
        zero_fall = P3FallSpeedResult{Float32}(0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)
        P3Mod.mark_p3_sedimentation_warps!(sed_mask, 1, 1, 3, grid, p3, nonzero_fall)
        P3Mod.mark_p3_sedimentation_warps!(sed_mask, 1, 1, 5, grid, p3, zero_fall)
        @test AM.warp_active(sed_mask, 1, 1, 3, 4, 4)
        @test AM.warp_active(sed_mask, 1, 1, 2, 4, 4)
        @test !AM.warp_active(sed_mask, 1, 1, 4, 4, 4)
        @test !AM.warp_active(sed_mask, 1, 1, 5, 4, 4)
        AM.reset_warp_mask!(sed_mask)
        @test !AM.warp_active(sed_mask, 1, 1, 3, 4, 4)
    end

    @testset "Vertical velocities and the dry density share memory with their copies" begin
        implicit = Oceananigans.Advection.AdaptiveVerticallyImplicitDiscretization(Float32; cfl = 1.0f-4)
        advection = Oceananigans.UpwindBiased(Float32; order = 1, time_discretization = implicit)
        function model_after_two_steps(; share, switched_off = nothing)
            AM.cow_scalar_swap!(share)
            model = try
                withenv(() -> build_compressible_tracer_model(grid; advection), "AEOLUS_INFRA_DISABLE" => switched_off)
            finally
                AM.cow_scalar_swap!(false)
            end
            set_discrete_reference_state!(model)
            set!(model, θ = 295.0f0, qᵛ = 8.0f-3, u = 2.0f0, w = (x, y, z) -> sin(Float32(π) * z / grid.Lz), c1 = 0.2f0)
            foreach(_ -> time_step!(model, 1.0f0), 1:2)
            return model
        end
        shares_memory(model) = map(pair -> TS.shares_memory(pair...), TS.fields_and_copies(model))

        shared, copied = model_after_two_steps(share = true), model_after_two_steps(share = false)
        @test Breeze.CompressibleEquations.ends_in_one_launch(shared.timestepper.substepper, shared)
        @test shares_memory(copied) == (false, false, false)
        @test shares_memory(model_after_two_steps(share = true, switched_off = "F16w")) == (false, false, true)
        @test shares_memory(model_after_two_steps(share = true, switched_off = "F16d")) == (true, true, false)
        if isdefined(Oceananigans.Utils, :cow_pair)
            # Three stages leave a field and its copy in the other memory, in a step and in one that is replayed.
            # The transport velocity shares its memory with its copy between steps.
            slots(model) = map(pair -> map(w -> parent(w).active.id, pair), TS.fields_and_copies(model))
            @test shares_memory(shared) == (true, true, true)
            before, snapshot = slots(shared), TS.snapshot_cow_slots(shared)
            @test before[1][1] == before[1][2] && before[2][1] != before[2][2] && before[3][1] != before[3][2]
            time_step!(shared, 1.0f0)
            after = slots(shared)
            @test all(before .!= after)
            contents = TS.snapshot_cow_slots(shared)
            TS.restore_cow_slots!(shared, snapshot)
            @test slots(shared) == before
            TS.advance_cow_slots!(shared)
            @test slots(shared) == after
            TS.restore_cow_slots!(shared, contents)
        else
            time_step!(shared, 1.0f0)
        end

        time_step!(copied, 1.0f0)
        for (a, b) in zip(prognostic_fields(shared), prognostic_fields(copied))
            @test all(isfinite, Array(interior(a)))
            @test isequal(Array(interior(a)), Array(interior(b)))
        end
        implicit_fraction = shared.timestepper.substepper.implicit_advection_solver.factors.a
        @test any(!iszero, Array(implicit_fraction))
    end

    if isdefined(Oceananigans.Utils, :cow_pair)
        @testset "The flow takes turns with its start state: $fused" for fused in ("a stage that ends in one launch", "launch by launch")
            advection = if fused == "launch by launch"
                Oceananigans.UpwindBiased(Float32; order = 1)
            else
                implicit = Oceananigans.Advection.AdaptiveVerticallyImplicitDiscretization(Float32; cfl = 1.0f-4)
                Oceananigans.UpwindBiased(Float32; order = 1, time_discretization = implicit)
            end
            function new_model(switched_off = nothing)
                AM.cow_scalar_swap!(true)
                model = try
                    withenv(() -> build_compressible_tracer_model(grid; advection), "AEOLUS_INFRA_DISABLE" => switched_off)
                finally
                    AM.cow_scalar_swap!(false)
                end
                set_discrete_reference_state!(model)
                set!(model, θ = (x, y, z) -> 295 + sin(2Float32(π) * x / grid.Lx), qᵛ = 8.0f-3, u = 2.0f0, v = (x, y, z) -> z / grid.Lz,
                     w = (x, y, z) -> sin(Float32(π) * z / grid.Lz), c1 = 0.2f0)
                return model
            end
            pool(field) = parent(field).pool.slots
            number(field) = AM.memory_number(field)
            contents(model) = map(field -> Array(interior(field)), prognostic_fields(model))
            # nobody reads a memory before the step has written to it, not even a halo cell
            spoil!(model) = for field in prognostic_fields(model), memory in pool(field)
                memory === parent(field).active || fill!(memory.data, NaN)
            end

            copied, shared = new_model("F157"), new_model()
            names = TS.acoustic_prognostic_names(shared)
            @test Breeze.CompressibleEquations.ends_in_one_launch(shared.timestepper.substepper, shared) == (fused != "launch by launch")
            @test !any(name -> TS.shares_memory(prognostic_fields(copied)[name], copied.timestepper.U⁰[name]), names)
            numbers = map(1:5) do step
                step == 1 || spoil!(shared)
                before = TS.snapshot_cow_slots(shared)
                time_step!(shared, 1.0f0)
                time_step!(copied, 1.0f0)
                @test all(field -> all(isfinite, Array(interior(field))), prognostic_fields(shared))
                @test isequal(contents(shared), contents(copied))

                # a step that is replayed leaves every field in the same memory
                all_numbers() = map(number, prognostic_fields(shared)), map(number, shared.timestepper.U⁰)
                after, now = TS.snapshot_cow_slots(shared), all_numbers()
                TS.restore_cow_slots!(shared, before)
                TS.advance_cow_slots!(shared)
                @test all_numbers() == now
                TS.restore_cow_slots!(shared, after)
                first(now)
            end
            # after two steps all are back, so two recorded graphs are enough, and no field has a memory more than before
            @test numbers[1] == numbers[3] == numbers[5] && numbers[2] == numbers[4]
            @test all(name -> numbers[1][name] != numbers[2][name], names)
            @test all(name -> length(pool(prognostic_fields(shared)[name])) == (name === :ρᵈ && fused != "launch by launch" ? 3 : 2), names)
        end
    end

    @testset "CoW scalar swap 2-step parity, exclusion, and snapshot/restore" begin
        AM.cow_scalar_swap!(false)
        model_ref = build_compressible_tracer_model(grid)
        set_discrete_reference_state!(model_ref)
        c1₀(x, y, z) = 0.2f0 + 0.05f0 * sin(2.0f0 * Float32(π) * x / 4.0f3)
        set!(model_ref, θ = 295.0f0, qᵛ = 8.0f-3, u = 2.0f0, v = -1.0f0, c1 = c1₀, c2 = 0.5f0)
        for _ in 1:3
            time_step!(model_ref, 1.0f0)
        end

        AM.cow_scalar_swap!(true)
        model_cow = try
            build_compressible_tracer_model(grid)
        finally
            AM.cow_scalar_swap!(false)
        end

        dynamical_names = TS.acoustic_prognostic_names(model_cow)
        scalar_names = TS.scalar_prognostic_names(model_cow)

        if isdefined(Oceananigans.Utils, :cow_pair)
            for name in (dynamical_names..., scalar_names...)
                @test TS.is_cow_parent(parent(prognostic_fields(model_cow)[name]))
                @test TS.is_cow_parent(parent(model_cow.timestepper.U⁰[name]))
            end

            # PostLoopScalarTendencies auto-disables CoW
            AM.cow_scalar_swap!(true)
            model_post = try
                build_compressible_tracer_model(grid; post_loop_scalar_tendencies = true)
            finally
                AM.cow_scalar_swap!(false)
            end
            for name in scalar_names
                @test !TS.is_cow_parent(parent(prognostic_fields(model_post)[name]))
            end

            set_discrete_reference_state!(model_cow)
            set!(model_cow, θ = 295.0f0, qᵛ = 8.0f-3, u = 2.0f0, v = -1.0f0, c1 = c1₀, c2 = 0.5f0)
            all_ones = (one(UInt64) << (length(dynamical_names) + length(scalar_names))) - one(UInt64)
            @test TS.cow_parity(model_cow) === zero(UInt64)

            # Verify 2-step alternating parity and capture snapshot/restore + replay advance
            snap0 = TS.snapshot_cow_slots(model_cow)
            time_step!(model_cow, 1.0f0)
            @test TS.cow_parity(model_cow) === all_ones
            snap1 = TS.snapshot_cow_slots(model_cow)

            TS.restore_cow_slots!(model_cow, snap0)
            @test TS.cow_parity(model_cow) === zero(UInt64)
            TS.advance_cow_slots!(model_cow)
            @test TS.cow_parity(model_cow) === all_ones
            TS.restore_cow_slots!(model_cow, snap1)
            @test TS.cow_parity(model_cow) === all_ones

            time_step!(model_cow, 1.0f0)
            @test TS.cow_parity(model_cow) === zero(UInt64)
            time_step!(model_cow, 1.0f0)
            @test TS.cow_parity(model_cow) === all_ones

            # Exact 0-ULP bit-for-bit equivalence across all prognostic fields
            for name in keys(prognostic_fields(model_ref))
                arr_cow = Array(interior(prognostic_fields(model_cow)[name]))
                arr_ref = Array(interior(prognostic_fields(model_ref)[name]))
                @test all(isfinite, arr_cow)
                @test arr_cow == arr_ref
            end
        else
            @test TS.cow_parity(model_cow) === zero(UInt64)
            @test isnothing(TS.snapshot_cow_slots(model_cow))
        end
    end

    @testset "Scoped field layout and VMM Sel-48 tagging" begin
        @test_throws ArgumentError AM.colblk_layout_mode!(:invalid)
        AM.colblk_layout_mode!(:tier_b)
        AM.vmm_sel48_enabled!(true)
        try
            @test AM.tier_a_field_layout() === :column_blocked
            @test AM.tier_b_field_layout() === :column_blocked
            observed = AM.with_gpu_field_layout(:column_blocked; compressed = true) do
                isdefined(Oceananigans.Grids, :current_field_layout) ?
                    getfield(Oceananigans.Grids, :current_field_layout)() : nothing
            end
            if isdefined(Oceananigans.Grids, :current_field_layout)
                @test observed == (; layout = :column_blocked, compressed = true)
            end
        finally
            AM.colblk_layout_mode!(:off)
            AM.vmm_sel48_enabled!(false)
        end
    end
end
