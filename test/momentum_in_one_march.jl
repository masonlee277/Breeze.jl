include(joinpath(@__DIR__, "setup.jl"))

#####
##### The implicit solve of the momenta and the velocities in one march up the columns (`march_momentum!`)
#####

using Breeze
using Breeze.CompressibleEquations: CompressibleDynamics, SplitExplicitTimeDiscretization, implicit_step_scratch
using Breeze.TimeSteppers: TimeSteppers, borrowed_momentum, marches_momentum, momentum_can_march
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Units: kilometers
using Oceananigans.Utils: Utils
using Test

implicit_diffusion(FT) = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), FT; ν = 20, κ = 20)
implicit_weno(FT, cfl) = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(cfl)))

# A warm bubble in shear with an updraft
function rising_bubble(FT = Float32; Nz = 16, x = (-6kilometers, 6kilometers), topology = (Periodic, Periodic, Bounded),
                       closure = implicit_diffusion(FT), cfl = 1//100, momentum_advection = implicit_weno(FT, cfl))
    grid = RectilinearGrid(default_arch, FT; size = (12, 10, Nz), halo = (5, 5, 5), x, y = (-6kilometers, 6kilometers), z = (0, 4kilometers), topology)
    constants = ThermodynamicConstants(FT)
    model = AtmosphereModel(grid; closure, momentum_advection, scalar_advection = implicit_weno(FT, cfl),
                            dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300))
    bubble(x, y, z) = exp(-(x^2 + y^2 + (z - 1500)^2) / 1500^2)
    set!(model; ρ = (x, y, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, constants), θ = (x, y, z) -> 300 + 2bubble(x, y, z),
         u = (x, y, z) -> 5 + z / 1000, w = (x, y, z) -> 5bubble(x, y, z) * sinpi(z / 4kilometers))
    return model
end

# All fields that the steps leave behind, halos included. `spoil`: before each step nobody needs what the solve has borrowed
function after_steps(model, steps; spoil = false)
    substepper, solver = model.timestepper.substepper, model.timestepper.implicit_solver
    for _ = 1:steps
        spoil && foreach(field -> fill!(parent(field), NaN), (borrowed_momentum(substepper)..., implicit_step_scratch(substepper, solver)[1:3]...))
        time_step!(model, 3)
    end
    fields_of_step = (Oceananigans.prognostic_fields(model)..., model.velocities..., model.dynamics.pressure, substepper.time_averaged_velocities...)
    return map(field -> Array(Utils.active_data(parent(field))), fields_of_step)
end

same_bits(a, b) = all(map((x, y) -> all(isfinite, x) && x == y && signbit.(x) == signbit.(y), a, b))

# `f()` with the march also where it hasn't been timed
function with_march(f)
    @eval TimeSteppers.marches_momentum(model, callbacks) = momentum_can_march(model)
    try
        return Base.invokelatest(f)
    finally
        @eval TimeSteppers.marches_momentum(model, callbacks) = false
    end
end

@testset "The momenta and the velocities in one march" begin
    @testset "Who may" begin
        @test momentum_can_march(rising_bubble())
        @test !momentum_can_march(rising_bubble(Float64))
        @test !momentum_can_march(rising_bubble(; Nz = 11))
        @test !momentum_can_march(rising_bubble(; topology = (Periodic, Bounded, Bounded)))
        @test !momentum_can_march(rising_bubble(; x = collect(range(-6kilometers, 6kilometers, length = 13)) .+ [0, 50 * ones(11)..., 0]))
        @test !momentum_can_march(rising_bubble(; momentum_advection = WENO(Float32)))
        @test !momentum_can_march(rising_bubble(; closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), Float32; ν = (x, y, z, t) -> 20, κ = 20)))
    end

    # With so small a limit nearly all columns have implicit advection, and are solved again. With the large one none has
    @testset "Same bits, explicit up to a Courant number of $cfl" for cfl in (1//100, 10)
        expected = after_steps(rising_bubble(; cfl), 3)
        found, spoiled = with_march() do
            model = rising_bubble(; cfl)
            @test Base.invokelatest(marches_momentum, model, ())
            after_steps(model, 3), after_steps(rising_bubble(; cfl), 3; spoil = true)
        end
        @test same_bits(found, expected)
        @test same_bits(spoiled, expected)
        @test !same_bits(after_steps(rising_bubble(; cfl), 2), expected)
    end
end
