include(joinpath(@__DIR__, "setup.jl"))

#####
##### A step writes to each memory of the state before it reads from it, except for those that hold the state
#####

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.CompressibleEquations: CompressibleDynamics, SplitExplicitTimeDiscretization
using Breeze.TimeSteppers: fields_and_copies, is_cow_parent
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Units: kilometers
using Test

FT = Float32
constants = ThermodynamicConstants(FT)

# A moist bubble in shear. The closure solves for the momentum in columns, too, right behind the acoustic loop
function sheared_bubble(share)
    grid = RectilinearGrid(default_arch, FT; size = (32, 8), halo = (5, 5), x = (-6kilometers, 6kilometers), z = (0, 4kilometers),
                           topology = (Periodic, Flat, Bounded))
    weno = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)))
    AtmosphereModels.cow_scalar_swap!(share)
    model = try
        AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                        microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), closure = TKEBasedTurbulenceClosure(FT),
                        tracers = (:ρc, :ρe), momentum_advection = weno, scalar_advection = weno)
    finally
        AtmosphereModels.cow_scalar_swap!(false)
    end
    bubble(x, z) = exp(-(x^2 + (z - 1500)^2) / 1500^2)
    set!(model; ρ = (x, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, constants), θ = (x, z) -> 300 + 2bubble(x, z),
         qᵗ = (x, z) -> 0.018bubble(x, z), ρc = bubble, u = (x, z) -> 5 + z / 1000, w = (x, z) -> 5bubble(x, z) * sinpi(z / 4kilometers))
    set!(model; ρe = (x, z) -> 0.1 + bubble(x, z))
    return model
end

# The memories that hold nothing between two steps: those of the start state and of the copies of w and ρᵈ, which a step begins with, and
# those of nobody. The copy of the averaged w does hold something: the tendencies of the next step were built with it. A look at a field
# through `interior` could change who holds what (a view of shared memory takes memory of its own), so this looks at the memories themselves
function fill_unused_memories!(model, value)
    (w̄, w̄_copy), (w, _), (ρᵈ, _) = fields_and_copies(model)
    needed = Base.IdSet{Any}(parent(field).active for field in (prognostic_fields(model)..., w̄, w̄_copy, w) if is_cow_parent(parent(field)))
    filled = 0
    for field in (prognostic_fields(model)..., w̄, w), memory in (is_cow_parent(parent(field)) ? parent(field).pool.slots : ())
        memory in needed || (fill!(memory.data, value); filled += 1)
    end
    for start_state in model.timestepper.U⁰
        is_cow_parent(parent(start_state)) || (fill!(parent(start_state), value); filled += 1)
    end
    return filled
end

contents(model) = map(field -> Array(interior(field)), prognostic_fields(model))

@testset "Memories that hold nothing between two steps" begin
    expected = let model = sheared_bubble(false)
        map(_ -> (time_step!(model, 3); contents(model)), 1:5)
    end
    @testset "Filled with $value" for value in (NaN32, 1f30)
        model = sheared_bubble(true)
        for step in 1:5
            step == 1 || @test fill_unused_memories!(model, value) ≥ length(prognostic_fields(model))
            time_step!(model, 3)
            @test isequal(contents(model), expected[step])
        end
    end
end
