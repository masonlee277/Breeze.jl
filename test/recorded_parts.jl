include(joinpath(@__DIR__, "setup.jl"))

#####
##### What the key of a recorded step compares
#####

using Breeze
using Breeze.AtmosphereModels: contents, parts, sees_every_change
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Test

mutable struct CanChange{T}
    n :: Int
    more :: T
end

struct Hides
    something :: Any
end

struct HidesArray
    some_array :: AbstractArray
end

struct HidesField
    some_field :: Field
end

struct HidesFunction
    some_function :: Function
end

mutable struct Chain
    next :: Union{Nothing, Chain}
end

@testset "Contents of a part" begin
    # numbers count by their values, and arrays by which array it is
    a, b = [1.0, 2.0], [1.0, 2.0]
    @test contents((; f = 1, a)) === contents((; f = 1, a)) && contents((; f = 1, a)) !== contents((; f = 2, a)) && contents((; a)) !== contents((; a = b))
    # what a `Ref` holds, and what a function has captured
    r = Ref(1.0)
    kept = contents((; r))
    @test (r[] = 2; contents((; r)) !== kept) && (r[] = 1; contents((; r)) === kept)
    times(n) = x -> n * x
    @test contents(times(1.5)) === contents(times(1.5)) && contents(times(1.5)) !== contents(times(1.6))
    # objects that can change are read through, also one inside of another. A key that keeps the object itself sees nothing
    x = CanChange(1, (; inner = CanChange(2, a)))
    kept, itself = contents((; x)), (; x)
    @test contents((; x)) === kept && sees_every_change((; closure = (; x)))
    x.more.inner.n = 3
    @test contents((; x)) !== kept && (; x) === itself
    x.more.inner.n = 2
    @test contents((; x)) === kept
    x.n = 4
    @test contents((; x)) !== kept
    # what can't be seen is never the same, so a step with it isn't replayed
    counting() = (n = 1; () -> (n += 1))
    for x in (Hides(1), HidesArray(a), HidesFunction(sin), counting(), Dict(:a => 1))
        @test contents((; x)) !== contents((; x))
        @test !sees_every_change((; coriolis = 1, closure = (; x)))
    end
    # one that can hold itself would never be read to its end, so nobody begins
    @test !sees_every_change((; closure = Chain(nothing)))
    # somebody is told why. The clock changes in every step, and the key knows about that
    @test_logs (:warn, r"`model.closure.schedule.next`, a `Chain`") sees_every_change((; closure = (; schedule = Chain(nothing))))
    @test sees_every_change((; clock = Chain(nothing), closure = (; a, r), f = times(1.5)))
    @test sees_every_change((; radiation = Chain(nothing)), Val((:radiation,)))
end

@testset "Parts of a model [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size = (8, 8, 8), halo = (5, 5, 5), x = (0, 8e3), y = (0, 8e3), z = (0, 8e3))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps = 4)), coriolis = FPlane(f = 1e-4), tracers = :c,
                            advection = WENO(FT; order = 5, time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = 0.3)),
                            boundary_conditions = (; ρu = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = 1e-3, gustiness = 1, surface_temperature = 290))))
    set!(model; θ = 300, ρ = model.dynamics.reference_state.density)
    foreach(_ -> time_step!(model, 1), 1:2)
    kept = parts(model)
    @test sees_every_change(model)
    time_step!(model, 1)
    @test parts(model) === kept
    same_as_before(model, kept) = parts(model) === kept
    same_as_before(model, kept)
    @test (@allocated same_as_before(model, kept)) == 0

    replace!(name, part) = (old = getproperty(model, name); typeof(part) === typeof(old) || error("$name has another type"); setproperty!(model, name, part); old)
    condition = FieldBoundaryConditions(bottom = Breeze.BulkDrag(coefficient = 2e-3, gustiness = 1, surface_temperature = 290))
    other = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps = 4, damping = Breeze.CompressibleEquations.ThermalDivergenceDamping(coefficient = 0.05))),
                            coriolis = FPlane(f = 2e-4), tracers = :c, thermodynamic_constants = ThermodynamicConstants(FT; gravitational_acceleration = 9),
                            advection = WENO(FT; order = 5, time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = 0.4)), boundary_conditions = (; ρu = condition))
    # a `Ref` in the boundary condition of a field counts as well
    drag = Ref(1e-3)
    field = CenterField(grid; boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Center()); bottom = FluxBoundaryCondition((x, y, t, p) -> p[]; parameters = drag)))
    before = contents((; field))
    @test contents((; field)) === before
    drag[] = 2e-3
    @test contents((; field)) !== before
    @test !sees_every_change((; closure = HidesField(field)))
    # and one that an operation computes with
    scale = Ref(1.0)
    scaled(i, j, k, grid, c, p) = @inbounds p[] * c[i, j, k]
    operation = KernelFunctionOperation{Center, Center, Center}(scaled, grid, model.tracers.c, scale)
    before = contents((; operation))
    @test contents((; operation)) === before && sees_every_change((; forcing = (; operation)))
    scale[] = 2
    @test contents((; operation)) !== before

    for name in (:coriolis, :thermodynamic_constants, :dynamics, :advection, :momentum)
        old = replace!(name, getproperty(other, name))
        @test parts(model) !== kept
        replace!(name, old)
        @test parts(model) === kept
    end
end
