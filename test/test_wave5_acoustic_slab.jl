include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.CompressibleEquations:
    CompressibleEquations,
    WrappedSlabGrid,
    SlabScratchSlot,
    SlabScratchView,
    SlabScratchViewDev,
    CheckedSlabScratchView,
    SlabScratchPool,
    PingPongSlabScratchPool,
    FusedSlabStage,
    LegalDAGError,
    acoustic_slab_l2_gate,
    acoustic_slab_eligible,
    acoustic_slab_l2_bytes!,
    acoustic_slab_chunk_schedule,
    build_acoustic_slab_workspace,
    field_storage_bytes,
    get_acoustic_slab_workspace,
    set_acoustic_slab_workspace!,
    make_scratch_slot,
    make_ping_pong_scratch_pool,
    slab_pool_bank,
    bind_slab,
    bind_slab_checked,
    make_slab_scratch_view_dev,
    slab_scratch_alias_extent,
    use_acoustic_slab,
    use_acoustic_slab!,
    validate_legal_breeze_dag,
    wrap_periodic,
    δxTᶠᵃᵃ,
    δxTᶜᵃᵃ,
    δyTᵃᶠᵃ,
    δyTᵃᶜᵃ,
    ℑxTᶠᵃᵃ,
    ℑxTᶜᵃᵃ,
    ℑyTᵃᶠᵃ,
    ℑyTᵃᶜᵃ

using Core: LLVMPtr
using CUDA: CUDA
using Oceananigans: CPU, Periodic, Bounded, RectilinearGrid, Centered, WENO, interior, time_step!, set!
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Test: @testset, @test, @test_throws

function make_periodic_compressible_model(FT; Nx=16, Ny=16, Nz=8, substeps=3,
                                          damping=ThermalDivergenceDamping(),
                                          θ_advection=Centered(),
                                          topology=(Periodic, Periodic, Bounded))
    grid = RectilinearGrid(CPU(), FT; size=(Nx, Ny, Nz), extent=(16e3, 16e3, 8e3), halo=(3, 3, 3), topology)
    split = SplitExplicitTimeDiscretization(; substeps, damping, substep_distribution=ProportionalSubsteps())
    dynamics = CompressibleDynamics(split; reference_state=:auto)
    model = AtmosphereModel(grid; dynamics, momentum_advection=Centered(), scalar_advection=θ_advection)

    reference = model.dynamics.reference_state
    Rᵈ = Breeze.dry_air_gas_constant(model.thermodynamic_constants)
    p0 = Array(interior(reference.pressure))
    ρ0 = Array(interior(reference.density))
    Π0 = Array(interior(reference.exner_function))
    θ0 = p0 ./ (Rᵈ .* ρ0 .* Π0)

    ρ_init = Array{FT, 3}(undef, Nx, Ny, Nz)
    θ_init = Array{FT, 3}(undef, Nx, Ny, Nz)
    u_init = Array{FT, 3}(undef, Nx, Ny, Nz)
    v_init = Array{FT, 3}(undef, Nx, Ny, Nz)
    @inbounds for k in 1:Nz, j in 1:Ny, i in 1:Nx
        x = FT(2π * (i - 1) / Nx)
        y = FT(2π * (j - 1) / Ny)
        z = FT((k - 1) / max(Nz - 1, 1))
        bump = sin(x + FT(2) * y) * cos(FT(3) * x - y) * sin(FT(π) * (z + FT(1//10)))
        ρ_init[i, j, k] = ρ0[1, 1, k] * (one(FT) + FT(1//1000) * bump)
        θ_init[i, j, k] = θ0[1, 1, k] + FT(1//2) * bump
        u_init[i, j, k] = FT(2) * sin(y) + FT(1//2) * cos(x)
        v_init[i, j, k] = FT(2) * cos(x) - FT(1//2) * sin(y)
    end

    set!(model; ρ=ρ_init, θ=θ_init, u=u_init, v=v_init)
    return model
end

struct WrapperArray3D{T, A <: AbstractArray{T, 3}} <: AbstractArray{T, 3}
    storage :: A
end
Base.size(w::WrapperArray3D) = size(w.storage)
Base.getindex(w::WrapperArray3D, i::Int, j::Int, k::Int) = w.storage[i, j, k]
Base.parent(w::WrapperArray3D) = w

@testset "Acoustic Slab Scheduler" begin
    @testset "WrappedSlabGrid continuous periodic operators" begin
        grid = RectilinearGrid(CPU(), Float32; size=(32, 32, 4), extent=(32e3, 32e3, 4e3),
                               halo=(3, 3, 3), topology=(Periodic, Periodic, Bounded))
        wgrid = WrappedSlabGrid(grid)
        slot = make_scratch_slot(Float32, 8, 8, 4, (2, 3, 2, 3); layout=:xyz)
        oob_log = zeros(Int32, 4)
        scr = bind_slab_checked(slot, 1, 1, oob_log)

        for k in 1:4, j in -1:11, i in -1:11
            scr[i, j, k] = Float32(wrap_periodic(i, 32) + 100 * wrap_periodic(j, 32) + 10000 * k)
        end
        @test oob_log[1] == 0

        # Unwrapped periodic operator on base grid jumps to i = 32 -> OOB on West slab
        _ = δxTᶠᵃᵃ(1, 1, 1, grid, scr)
        @test oob_log[1] > 0

        # WrappedSlabGrid uses continuous i - 1 = 0 -> zero OOB and exact periodic difference
        fill!(oob_log, Int32(0))
        dx_f = δxTᶠᵃᵃ(1, 1, 1, wgrid, scr)
        dy_f = δyTᵃᶠᵃ(1, 1, 1, wgrid, scr)
        ix_f = ℑxTᶠᵃᵃ(1, 1, 1, wgrid, scr)
        iy_f = ℑyTᵃᶠᵃ(1, 1, 1, wgrid, scr)
        @test oob_log[1] == 0
        @test dx_f === (scr[1, 1, 1] - scr[0, 1, 1])
        @test dy_f === (scr[1, 1, 1] - scr[1, 0, 1])
        @test ix_f === ((one(Float32) / 2) * (scr[0, 1, 1] + scr[1, 1, 1]))
        @test iy_f === ((one(Float32) / 2) * (scr[1, 0, 1] + scr[1, 1, 1]))

        # East/North slab continuous i + 1 / j + 1 without jumping to 1
        scr_en = bind_slab_checked(slot, 25, 25, oob_log)
        for k in 1:4, j in 23:35, i in 23:35
            scr_en[i, j, k] = Float32(wrap_periodic(i, 32) + 100 * wrap_periodic(j, 32) + 10000 * k)
        end
        fill!(oob_log, Int32(0))
        dx_c = δxTᶜᵃᵃ(32, 32, 2, wgrid, scr_en)
        dy_c = δyTᵃᶜᵃ(32, 32, 2, wgrid, scr_en)
        ix_c = ℑxTᶜᵃᵃ(32, 32, 2, wgrid, scr_en)
        iy_c = ℑyTᵃᶜᵃ(32, 32, 2, wgrid, scr_en)
        @test oob_log[1] == 0
        @test dx_c === (scr_en[33, 32, 2] - scr_en[32, 32, 2])
        @test dy_c === (scr_en[32, 33, 2] - scr_en[32, 32, 2])
        @test ix_c === ((one(Float32) / 2) * (scr_en[32, 32, 2] + scr_en[33, 32, 2]))
        @test iy_c === ((one(Float32) / 2) * (scr_en[32, 32, 2] + scr_en[32, 33, 2]))
    end

    @testset "PingPongSlabScratchPool alternating disjoint banks" begin
        field_to_slot = Dict(:ρu => 1, :ρv => 2)
        slot_aprons = [(2, 3, 2, 3), (2, 3, 2, 3)]
        slot_layouts = [:xyz, :xyz]
        pp = make_ping_pong_scratch_pool(Float32, 8, 8, 4, field_to_slot, slot_aprons, slot_layouts)
        @test pp.total_bytes == pp.banks[1].total_bytes + pp.banks[2].total_bytes
        @test pp.banks[1].total_bytes > 0

        b1 = slab_pool_bank(pp, 1)
        b2 = slab_pool_bank(pp, 2)
        b3 = slab_pool_bank(pp, 3)
        @test b1 === pp.banks[1]
        @test b2 === pp.banks[2]
        @test b3 === pp.banks[1]
        @test b1.slots[1].buf !== b2.slots[1].buf

        v1 = bind_slab(b1.slots[1], 1, 1)
        v2 = bind_slab(b2.slots[1], 1, 1)
        v1[1, 1, 1] = 1.5f0
        v2[1, 1, 1] = 2.5f0
        @test v1[1, 1, 1] === 1.5f0
        @test v2[1, 1, 1] === 2.5f0
    end

    @testset "SlabScratchViewDev (0,0,0) pre-offset indexing and alias_extent" begin
        slot_xyz = make_scratch_slot(Float32, 8, 8, 4, (2, 3, 2, 3); layout=:xyz)
        host_xyz = bind_slab(slot_xyz, 1, 1)
        Sx_xyz, Sy_xyz, Nz_xyz = size(host_xyz)

        GC.@preserve slot_xyz begin
            base_ptr = reinterpret(LLVMPtr{Float32, 0}, pointer(slot_xyz.buf))
            dev_xyz = make_slab_scratch_view_dev(Float32, Val(:xyz), Val(Nz_xyz), Val(Sx_xyz), Val(Sy_xyz),
                                                 base_ptr, host_xyz.off_x, host_xyz.off_y)

            # Verify exact (0,0,0) pre-offset write & read across negative West/South aprons
            for k in 1:Nz_xyz, j in -1:11, i in -1:11
                val = Float32(1000 * k + 31 * j + i)
                dev_xyz[i, j, k] = val
                @test host_xyz[i, j, k] === val
                @test dev_xyz[i, j, k] === val
            end

            # Verify exact base and stop recovery for alias_extent
            start_b, stop_b = slab_scratch_alias_extent(dev_xyz)
            expected_start = UInt(pointer(slot_xyz.buf))
            expected_bytes = UInt(Sx_xyz * Sy_xyz * Nz_xyz * Base.aligned_sizeof(Float32))
            @test start_b == expected_start
            @test stop_b == expected_start + expected_bytes

            # Rebind to an interior slab and re-verify alias_extent and indexing
            dev_shifted = bind_slab(dev_xyz, Int32(9), Int32(9), Int32(slot_xyz.pad_x), Int32(slot_xyz.pad_y))
            start_s, stop_s = slab_scratch_alias_extent(dev_shifted)
            @test start_s == expected_start
            @test stop_s == expected_start + expected_bytes
            host_shifted = bind_slab(slot_xyz, 9, 9)
            dev_shifted[7, 7, 2] = 42.25f0
            @test host_shifted[7, 7, 2] === 42.25f0
        end

        # Verify col32z layout extent as well
        slot_cb = make_scratch_slot(Float32, 8, 8, 5, (2, 2, 2, 2); layout=:col32z)
        host_cb = bind_slab(slot_cb, 1, 1)
        NBX_cb, Sy_cb, Nz_cb = size(host_cb)
        GC.@preserve slot_cb begin
            base_ptr = reinterpret(LLVMPtr{Float32, 0}, pointer(slot_cb.buf))
            dev_cb = make_slab_scratch_view_dev(Float32, Val(:col32z), Val(Nz_cb), Val(NBX_cb), Val(Sy_cb),
                                                base_ptr, host_cb.off_x, host_cb.off_y)
            dev_cb[-1, -1, 5] = 7.75f0
            @test host_cb[-1, -1, 5] === 7.75f0
            start_cb, stop_cb = slab_scratch_alias_extent(dev_cb)
            expected_start_cb = UInt(pointer(slot_cb.buf))
            expected_bytes_cb = UInt(32 * Nz_cb * NBX_cb * Sy_cb * Base.aligned_sizeof(Float32))
            @test start_cb == expected_start_cb
            @test stop_cb == expected_start_cb + expected_bytes_cb
        end

        # Verify CUDA extension streaming-store guard and alias pointer offset
        if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_streaming_aligned)
            fake_ptr = reinterpret(LLVMPtr{Float32, CUDA.AS.Global}, C_NULL)
            dev_gpu = SlabScratchViewDev{Float32, :xyz, 4, 24, 13, CUDA.AS.Global}(fake_ptr, Int32(-8), Int32(-2))
            @test CUDA.CUDACore.alias_streaming_aligned(dev_gpu) === false
        end
        if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_pointer_offset)
            @test CUDA.CUDACore.alias_pointer_offset(SlabScratchViewDev{Float32, :xyz, 4, 24, 13, CUDA.AS.Global}) == 0
        end
    end

    @testset "T4 / Small-Grid Auto-Gate and eligibility checks" begin
        # Exact ratio gate: field_mb / l2_mb >= 2.0
        @test acoustic_slab_l2_gate(1.99, 1.0) === false
        @test acoustic_slab_l2_gate(2.0, 1.0) === true
        @test acoustic_slab_l2_gate(2.5, 1.0) === true
        @test acoustic_slab_l2_gate(10.0, 0.0) === false

        # T4 4 MiB L2 with 128x128x64 Float32 (H=5 -> 5.38 MiB -> ratio 1.34 < 2.0) auto-gates OFF
        t4_l2_mb = 4.0
        t4_128_field_mb = (128 + 10) * (128 + 10) * (64 + 10) * 4 / (1024 * 1024)
        @test acoustic_slab_l2_gate(t4_128_field_mb, t4_l2_mb) === false

        # H100 50 MiB L2 with 768x768x100 Float32 (H=5 -> 254 MiB -> ratio 5.08 >= 2.0) gates ON
        h100_l2_mb = 50.0
        h100_768_field_mb = (768 + 10) * (768 + 10) * (100 + 10) * 4 / (1024 * 1024)
        @test acoustic_slab_l2_gate(h100_768_field_mb, h100_l2_mb) === true

        # B200 126 MiB L2 with 1024x1024x100 Float32 (H=5 -> 449 MiB -> ratio 3.56 >= 2.0) gates ON
        b200_l2_mb = 126.0
        b200_1024_field_mb = (1024 + 10) * (1024 + 10) * (100 + 10) * 4 / (1024 * 1024)
        @test acoustic_slab_l2_gate(b200_1024_field_mb, b200_l2_mb) === true

        # Chunk schedule avoids S=1 remainder chunks for Nτ >= 2
        @test acoustic_slab_chunk_schedule(2) == [2]
        @test acoustic_slab_chunk_schedule(3) == [3]
        @test acoustic_slab_chunk_schedule(4) == [2, 2]
        @test acoustic_slab_chunk_schedule(5) == [3, 2]
        @test acoustic_slab_chunk_schedule(6) == [3, 3]

        # Verify field_storage_bytes works on custom 3D AbstractArray wrappers without Base.sizeof overload
        wrapped = WrapperArray3D(zeros(Float32, 16, 16, 8))
        @test sizeof(wrapped) == sizeof(Ptr{Cvoid})
        @test field_storage_bytes(wrapped) == 16 * 16 * 8 * Base.aligned_sizeof(Float32)

        # Verify identity-keyed workspace cache survives mutation and separates zero-initialized models
        model_a = make_periodic_compressible_model(Float32; Nx=16, Ny=16, Nz=8, substeps=3)
        model_b = make_periodic_compressible_model(Float32; Nx=16, Ny=16, Nz=8, substeps=3)
        fill!(parent(model_a.timestepper.substepper.density_perturbation), 0.0f0)
        fill!(parent(model_b.timestepper.substepper.density_perturbation), 0.0f0)
        ws_a1 = get_acoustic_slab_workspace(model_a.grid, model_a.timestepper.substepper)
        parent(model_a.timestepper.substepper.density_perturbation)[1] = 1.25f0
        ws_a2 = get_acoustic_slab_workspace(model_a.grid, model_a.timestepper.substepper)
        ws_b = get_acoustic_slab_workspace(model_b.grid, model_b.timestepper.substepper)
        @test ws_a1 === ws_a2
        @test ws_a1 !== ws_b

        # Verify single contiguous scratch_arena with 512B-aligned disjoint slot extents
        arena = ws_a1.scratch_arena
        GC.@preserve arena begin
            arena_start = UInt(pointer(arena))
            arena_stop = arena_start + UInt(length(arena) * Base.aligned_sizeof(eltype(arena)))
            slots = (ws_a1.ρu_slot, ws_a1.ρv_slot, ws_a1.ρ_slot, ws_a1.ρθ_slot,
                     ws_a1.ρθ_prev_slot, ws_a1.ρ★_slot, ws_a1.ρθ★_slot, ws_a1.ρw_slot)
            prev_stop = arena_start
            for slot in slots
                v = bind_slab(slot, 1, 1)
                Sx_s, Sy_s, Nz_s = size(v)
                layout_s = typeof(slot).parameters[2]
                sptr = reinterpret(LLVMPtr{Float32, 0}, pointer(slot.buf))
                dev_s = make_slab_scratch_view_dev(Float32, Val(layout_s), Val(Nz_s), Val(Sx_s), Val(Sy_s), sptr, v.off_x, v.off_y)
                s_start, s_stop = slab_scratch_alias_extent(dev_s)
                @test s_start >= prev_stop
                @test s_stop <= arena_stop
                @test (s_start - arena_start) % UInt(512) == 0
                prev_stop = s_stop
            end
        end

        # Default OFF check and ENV toggle
        model = make_periodic_compressible_model(Float32; Nx=16, Ny=16, Nz=8, substeps=3)
        substepper = model.timestepper.substepper
        try
            use_acoustic_slab!(nothing)
            acoustic_slab_l2_bytes!(0)
            withenv("BREEZE_ACOUSTIC_SLAB" => nothing) do
                @test use_acoustic_slab() === false
                @test acoustic_slab_eligible(3, model, substepper) === false
            end
            withenv("BREEZE_ACOUSTIC_SLAB" => "1") do
                @test use_acoustic_slab() === true
                # Small 16x16x8 grid vs default 4 MiB CPU L2 auto-gates OFF
                @test acoustic_slab_eligible(3, model, substepper) === false
                # With L2 set smaller than half field size, eligibility passes for Nτ >= 2
                acoustic_slab_l2_bytes!(1024)
                @test acoustic_slab_eligible(3, model, substepper) === true
                @test acoustic_slab_eligible(1, model, substepper) === false
            end
        finally
            use_acoustic_slab!(nothing)
            acoustic_slab_l2_bytes!(0)
        end
    end

    @testset "Legal 4-phase DAG cross-phase guard" begin
        noop = (args...) -> nothing
        illegal = FusedSlabStage[
            FusedSlabStage(:thermo, :phase1_state_tke, :xyz, (8, 4, 1), 1, [:ρ => 0], [:T], noop),
            FusedSlabStage(:acoustics, :phase3_acoustics, :xyz, (8, 4, 1), 1, [:T => 1], [:ρ_out], noop),
        ]
        @test_throws LegalDAGError validate_legal_breeze_dag(illegal)

        legal = FusedSlabStage[
            FusedSlabStage(:step_a, :phase3_acoustics, :xyz, (8, 4, 1), 1, [:ρθ => 1], [:ρu_s], noop),
            FusedSlabStage(:step_bcd, :phase3_acoustics, :xy, (8, 4), 2, [:ρu_s => 1], [:ρ_out], noop),
        ]
        @test validate_legal_breeze_dag(legal) === :phase3_acoustics
    end

    @testset "S=3 slab equivalence vs standard acoustic substepping on periodic CPU grid" begin
        for (label, damping, θ_advection, substeps) in (
            ("Float32 ThermalDivergenceDamping S=3", ThermalDivergenceDamping(), Centered(), 3),
            ("Float32 NoDivergenceDamping S=6 (3+3)", NoDivergenceDamping(), Centered(), 6),
            ("Float32 ThermalDivergenceDamping + AIVA S=3", ThermalDivergenceDamping(),
             WENO(Float32; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(Float32; cfl=0.5f0)), 3),
        )
            @testset "$label" begin
                ref_model = make_periodic_compressible_model(Float32; Nx=16, Ny=16, Nz=8, substeps, damping, θ_advection)
                slab_model = make_periodic_compressible_model(Float32; Nx=16, Ny=16, Nz=8, substeps, damping, θ_advection)

                # Force multi-slab tiling (8x8 slabs = 4 Morton slabs on 16x16 grid)
                slab_ws = build_acoustic_slab_workspace(slab_model.grid, slab_model.timestepper.substepper; Tx=8, Ty=8)
                set_acoustic_slab_workspace!(slab_model.timestepper.substepper, slab_ws)

                Δt = 0.25f0
                try
                    use_acoustic_slab!(false)
                    for _ in 1:2
                        time_step!(ref_model, Δt)
                    end

                    use_acoustic_slab!(true)
                    acoustic_slab_l2_bytes!(1024)
                    @test acoustic_slab_eligible(substeps, slab_model, slab_model.timestepper.substepper) === true
                    for _ in 1:2
                        time_step!(slab_model, Δt)
                    end
                finally
                    use_acoustic_slab!(nothing)
                    acoustic_slab_l2_bytes!(0)
                end

                for (name, ref_f, slab_f) in (
                    (:ρᵈ, ref_model.dynamics.dry_density, slab_model.dynamics.dry_density),
                    (:ρθ, ref_model.formulation.potential_temperature_density, slab_model.formulation.potential_temperature_density),
                    (:ρu, ref_model.momentum.ρu, slab_model.momentum.ρu),
                    (:ρv, ref_model.momentum.ρv, slab_model.momentum.ρv),
                    (:ρw, ref_model.momentum.ρw, slab_model.momentum.ρw),
                )
                    a = Array(interior(ref_f))
                    b = Array(interior(slab_f))
                    max_diff = maximum(abs.(a .- b))
                    @test max_diff < 1.0f-6
                    @test all(reinterpret(UInt32, a) .== reinterpret(UInt32, b))
                end
            end
        end
    end

    @testset "Bounded horizontal topology S=3 slab equivalence" begin
        ref_model = make_periodic_compressible_model(Float32; Nx=16, Ny=16, Nz=8, substeps=3,
                                                     topology=(Bounded, Bounded, Bounded))
        slab_model = make_periodic_compressible_model(Float32; Nx=16, Ny=16, Nz=8, substeps=3,
                                                      topology=(Bounded, Bounded, Bounded))
        slab_ws = build_acoustic_slab_workspace(slab_model.grid, slab_model.timestepper.substepper; Tx=8, Ty=8)
        set_acoustic_slab_workspace!(slab_model.timestepper.substepper, slab_ws)

        Δt = 0.25f0
        try
            use_acoustic_slab!(false)
            time_step!(ref_model, Δt)

            use_acoustic_slab!(true)
            acoustic_slab_l2_bytes!(1024)
            @test acoustic_slab_eligible(3, slab_model, slab_model.timestepper.substepper) === true
            time_step!(slab_model, Δt)
        finally
            use_acoustic_slab!(nothing)
            acoustic_slab_l2_bytes!(0)
        end

        for (ref_f, slab_f) in (
            (ref_model.dynamics.dry_density, slab_model.dynamics.dry_density),
            (ref_model.formulation.potential_temperature_density, slab_model.formulation.potential_temperature_density),
            (ref_model.momentum.ρu, slab_model.momentum.ρu),
            (ref_model.momentum.ρv, slab_model.momentum.ρv),
            (ref_model.momentum.ρw, slab_model.momentum.ρw),
        )
            a = Array(interior(ref_f))
            b = Array(interior(slab_f))
            @test maximum(abs.(a .- b)) < 1.0f-6
            @test all(reinterpret(UInt32, a) .== reinterpret(UInt32, b))
        end
    end
end
