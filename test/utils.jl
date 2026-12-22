include(joinpath(@__DIR__, "setup.jl"))

using Breeze.Utils: sum_properties
using Oceananigans
using Test

@testset "Property sums [$FT]" for FT in test_float_types()
    properties = (a=FT(1), b=FT(2), c=FT(4))
    @test sum_properties(properties, (:a, :c)) === FT(5)
    @test sum_properties(properties, (:a, :b, :c)) === FT(7)

    grid = RectilinearGrid(default_arch, FT; size=2, z=(0, 1), topology=(Flat, Flat, Bounded))
    a, b, c = CenterField(grid), CenterField(grid), CenterField(grid)
    set!(a, 1)
    set!(b, 2)
    set!(c, 4)

    # A single field is returned intact; multiple fields form a lazy sum without
    # introducing a scalar zero, which field addition does not support.
    @test sum_properties((; a), (:a,)) === a
    result = Field(sum_properties((; a, b, c), (:a, :b, :c)))
    @test all(Array(interior(result)) .== 7)
end

@testset "Per-kernel compile hints" begin
    @test_throws ArgumentError Breeze.KernelCompileHints(; p3_maxregs=-5)
    @test_throws ArgumentError Breeze.KernelCompileHints(; p3_maxregs=false)

    hints = Breeze.kernel_compile_hints
    saved = (hints.override_p3_always_inline, hints.p3_always_inline, hints.p3_maxregs, hints.fastmath)
    try
        @test !hints.override_p3_always_inline && hints.p3_maxregs == 0 && !hints.fastmath

        p3_kernel = Breeze.Microphysics.PredictedParticleProperties._p3_add_tendencies_kernel!
        thermo_kernel = Breeze.AtmosphereModels._compute_auxiliary_thermodynamic_variables!
        tridiag_kernel = Breeze.CompressibleEquations._solve_tridiagonal_columns_in_place_z!

        grid32 = RectilinearGrid(default_arch, Float32; size=(2, 2, 2), extent=(1, 1, 1))
        grid64 = RectilinearGrid(default_arch, Float64; size=(2, 2, 2), extent=(1, 1, 1))
        dev = Oceananigans.Architectures.device(default_arch)

        kernel_backend(grid, kernel!) = Oceananigans.Utils.kernel_backend(default_arch, grid, kernel!)
        if default_arch isa GPU && dev isa CUDA.CUDABackend && CUDA.functional()
            ice_kernel = Breeze.Microphysics.PredictedParticleProperties._p3_ice_tendencies_compacted_kernel!
            @test kernel_backend(grid32, ice_kernel).maxregs == 128
            @test kernel_backend(grid32, thermo_kernel).options == (; prec_div=nothing, math_diet=:exact_0ulp)
            @test kernel_backend(grid32, tridiag_kernel).codegen === :llvmgpu
            @test kernel_backend(grid32, Breeze.CompressibleEquations._solve_density_weighted_columns_in_place_z!) === dev
            @test kernel_backend(grid32, tridiag_kernel).options == (; lsr=false, shared_recip=:rcp_2nr_markstein_all)
        else
            @test all(kernel! -> kernel_backend(grid32, kernel!) === dev, (p3_kernel, thermo_kernel, tridiag_kernel))
        end

        # Float64 with both p3_maxregs and fastmath: maxregs applies to P3, fastmath stays off
        hints.override_p3_always_inline, hints.p3_always_inline, hints.p3_maxregs, hints.fastmath = true, false, 96, true
        for kernel! in (thermo_kernel, tridiag_kernel)
            backend = kernel_backend(grid64, kernel!)
            @test backend === dev || !backend.fastmath
        end
        if default_arch isa GPU && dev isa CUDA.CUDABackend && CUDA.functional()
            p3_dev64 = Oceananigans.Utils.kernel_backend(default_arch, grid64, p3_kernel)
            @test p3_dev64 !== dev && p3_dev64.maxregs == 96 && !p3_dev64.fastmath
        end

        # Real Breeze thermodynamic + P3 kernel execution & GPU PTX checks on Float32
        constants = Breeze.ThermodynamicConstants(Float32)
        p3 = Breeze.Microphysics.PredictedParticleProperties.PredictedParticlePropertiesMicrophysics(Float32; thermodynamic_constants=constants)
        model = Breeze.AtmosphereModel(grid32; microphysics=p3, thermodynamic_constants=constants)
        set!(model; θ=Float32(280), qᵛ=Float32(0.01), qᶜˡ=Float32(1f-3), qʳ=Float32(1f-3), nʳ=Float32(1f3))
        model.clock.last_stage_Δt = Float32(1)
        hints.override_p3_always_inline, hints.p3_maxregs, hints.fastmath = false, 0, false
        Breeze.AtmosphereModels.compute_auxiliary_thermodynamic_variables!(model)
        T_ieee = Array(interior(model.temperature))
        Breeze.AtmosphereModels.compute_microphysical_tendencies!(model.microphysics, model)
        G_p3_ref = Array(interior(model.timestepper.Gⁿ.ρqᶜˡ))

        hints.override_p3_always_inline, hints.p3_always_inline, hints.p3_maxregs, hints.fastmath = true, false, 96, false
        fill!(parent(model.timestepper.Gⁿ.ρqᶜˡ), zero(Float32))
        Breeze.AtmosphereModels.compute_microphysical_tendencies!(model.microphysics, model)
        @test any(!iszero, G_p3_ref) && Array(interior(model.timestepper.Gⁿ.ρqᶜˡ)) == G_p3_ref

        hints.override_p3_always_inline, hints.p3_maxregs, hints.fastmath = false, 0, true
        Breeze.AtmosphereModels.compute_auxiliary_thermodynamic_variables!(model)
        @test isapprox(Array(interior(model.temperature)), T_ieee; rtol=1f-5)

        if default_arch isa GPU && dev isa CUDA.CUDABackend && CUDA.functional()
            hints.fastmath = false
            ptx_ieee = sprint(io -> CUDA.@device_code_ptx io=io Breeze.AtmosphereModels.compute_auxiliary_thermodynamic_variables!(model))
            hints.fastmath = true
            ptx_fast = sprint(io -> CUDA.@device_code_ptx io=io Breeze.AtmosphereModels.compute_auxiliary_thermodynamic_variables!(model))
            @test occursin("div.rn.f32", ptx_ieee)
            @test occursin("div.approx.ftz.f32", ptx_fast) || occursin("rcp.approx.ftz.f32", ptx_fast)

            hints.override_p3_always_inline, hints.p3_always_inline, hints.p3_maxregs, hints.fastmath = true, false, 96, false
            ptx_p3 = sprint(io -> CUDA.@device_code_ptx io=io Breeze.AtmosphereModels.compute_microphysical_tendencies!(model.microphysics, model))
            @test occursin(".maxnreg 96", ptx_p3)
        end

        withenv("BREEZE_P3_ALWAYS_INLINE" => "false", "BREEZE_P3_MAXREGS" => "128", "BREEZE_FASTMATH" => "false") do
            Breeze.load_kernel_compile_hints_from_env!(hints)
            @test hints.override_p3_always_inline && !hints.p3_always_inline && hints.p3_maxregs == 128 && !hints.fastmath
        end
        withenv("BREEZE_P3_ALWAYS_INLINE" => "", "BREEZE_P3_MAXREGS" => "0", "BREEZE_FASTMATH" => "true") do
            Breeze.load_kernel_compile_hints_from_env!(hints)
            @test !hints.override_p3_always_inline && hints.p3_maxregs == 0 && hints.fastmath
        end
        withenv("BREEZE_P3_MAXREGS" => "-1") do
            @test_throws ArgumentError Breeze.load_kernel_compile_hints_from_env!(hints)
        end
        withenv("BREEZE_P3_ALWAYS_INLINE" => "maybe") do
            @test_throws ArgumentError Breeze.load_kernel_compile_hints_from_env!(hints)
        end
    finally
        hints.override_p3_always_inline, hints.p3_always_inline, hints.p3_maxregs, hints.fastmath = saved
    end
end
