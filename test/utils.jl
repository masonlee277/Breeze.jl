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
            # (how accurate they divide stands in the kernels, see below. A hint about that would hold in place of it)
            @test all(kernel! -> kernel_backend(grid32, kernel!) === dev, (thermo_kernel, tridiag_kernel))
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

# Give the CPU local memory for column sweeps, and keep the compile hints of the kernels that it launches
const cpu_has_local_scratch = Ref(false)
const launched_hints = Any[]
Oceananigans.Solvers.local_scratch_size(::CPU) = cpu_has_local_scratch[] ? 10^6 : 0
Oceananigans.Solvers.KernelInterface.sub_group_size(::Oceananigans.Utils.KernelAbstractions.CPU) = 4
Oceananigans.Utils.with_kernel_hints(dev::Oceananigans.Utils.KernelAbstractions.CPU; hints...) = (push!(launched_hints, values(hints)); dev)

# What `@accuracy` says in the definition of a kernel, and what a kernel that is merged by hand says of its parts
function accuracies_in(kernel!)
    # (a kernel without local memory has its body in a function of its own)
    names = filter(name -> isdefined(parentmodule(kernel!), name), Symbol.((:gpu_, :__coarsened_body_), nameof(kernel!)))
    source = join(string(Base.code_lowered(getfield(parentmodule(kernel!), name))) for name in names)
    return [name for name in Oceananigans.Utils.ACCURACIES if occursin(Regex(":$name\\b"), source)]
end

@testset "Kernels say how accurate they divide" begin
    (; _compute_auxiliary_thermodynamic_variables!, _diagnose_and_convert_tracers!, _add_sedimentation_tendency!, _visit_falling_levels!, _implicit_sedimentation_step!,
       _implicit_sedimentation_in_parts!,
       _solve_density_weighted_tridiagonal_z!, _compute_velocities!) = Breeze.AtmosphereModels
    (; _predict_and_solve_in_one_march!, _solve_tridiagonal_columns_in_place_z!, _solve_density_weighted_columns_in_place_z!) = Breeze.CompressibleEquations
    for kernel! in (_compute_auxiliary_thermodynamic_variables!, _diagnose_and_convert_tracers!, _add_sedimentation_tendency!, _visit_falling_levels!, _implicit_sedimentation_step!,
                    _implicit_sedimentation_in_parts!)
        @test accuracies_in(kernel!) == [:approximate]
    end
    for kernel! in (_solve_density_weighted_tridiagonal_z!, _predict_and_solve_in_one_march!, _solve_tridiagonal_columns_in_place_z!)
        @test accuracies_in(kernel!) == [:corrected_divisions]
    end
    @test isempty(accuracies_in(_compute_velocities!)) && isempty(accuracies_in(_solve_density_weighted_columns_in_place_z!))
end

@testset "Column sweeps divide alike in global and in local memory" begin
    grid = RectilinearGrid(CPU(), Float32; size=(8, 4, 6), extent=(1, 1, 1))
    implicit = VerticallyImplicitTimeDiscretization()
    closure = Oceananigans.Utils.with_tracers((:c,), VerticalScalarDiffusivity(implicit, Float32; κ=1))
    solver = Oceananigans.TurbulenceClosures.implicit_diffusion_solver(implicit, grid)
    operator = Breeze.AtmosphereModels.DensityWeightedImplicitOperator(nothing, nothing)
    clock = Oceananigans.TimeSteppers.Clock{Float32}(time=0)
    ρ, w = CenterField(grid), ZFaceField(grid)
    set!(ρ, 1)
    bcs = ρ.boundary_conditions
    conditions = (; top=bcs.top, bottom=bcs.bottom, immersed=bcs.immersed)

    function single!(c)
        args = (closure, nothing, Val(1), Center(), Center(), Center(), 1f0, clock, (;), operator, w, ρ, conditions..., c, nothing)
        return Oceananigans.Solvers.solve!(c, solver, c, args...)
    end

    # A batch with one field, which has the same kernel as a single solve in local memory, but not in global memory
    function batch!(c)
        shared = (; closure, closure_fields=nothing, Δt=1f0, clock, model_fields=(;), density=ρ)
        column = (; tracer_index=Val(1), ℓx=Center(), ℓy=Center(), ℓz=Center(), advection=operator, w, conditions...)
        return Breeze.CompressibleEquations.solve_tridiagonal_columns_in_place!((c,), solver, (solver.t,), Breeze.CompressibleEquations.implicit_step_arguments,
                                                                                shared, (column,))
    end

    # (in global memory the kernel says it itself, and in local memory the hint of the solve)
    for (solve!, division) in ((single!, [:rcp_2nr_markstein_all]), (batch!, []))
        solutions = map((false, true)) do in_local_memory
            c = CenterField(grid)
            set!(c, (x, y, z) -> x + y + z^2)
            fill!(solver.t, NaN)
            empty!(launched_hints)
            cpu_has_local_scratch[] = in_local_memory
            solve!(c)
            cpu_has_local_scratch[] = false
            @test all(isnan, solver.t) == in_local_memory
            @test [hints.shared_recip for hints in launched_hints if haskey(hints, :shared_recip)] == (in_local_memory ? division : [])
            return Array(interior(c))
        end
        @test first(solutions) == last(solutions)
    end
end
