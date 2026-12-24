include(joinpath(@__DIR__, "setup.jl"))

#####
##### What the key of a recorded step compares
#####

using Breeze
using Breeze.AtmosphereModels: contents, parts, sees_every_change
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Test

mutable struct ChangesUnseen
    n :: Int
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
    # other objects that can change are never the same, so a step with them isn't replayed
    counting() = (n = 1; () -> (n += 1))
    for x in (ChangesUnseen(1), counting(), Dict(:a => 1))
        @test contents((; x)) !== contents((; x))
        @test !sees_every_change((; coriolis = 1, closure = (; x)))
    end
    # such a step isn't recorded, and somebody is told why. The clock changes in every step, and the key knows about that
    @test_logs (:warn, r"`model.closure.schedule`, a `ChangesUnseen`") sees_every_change((; closure = (; schedule = ChangesUnseen(1))))
    @test sees_every_change((; clock = ChangesUnseen(1), closure = (; a, r), f = times(1.5)))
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

    for name in (:coriolis, :thermodynamic_constants, :dynamics, :advection, :momentum)
        old = replace!(name, getproperty(other, name))
        @test parts(model) !== kept
        replace!(name, old)
        @test parts(model) === kept
    end
end
