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
using Oceananigans.BoundaryConditions: PerturbationAdvection
using Oceananigans.Grids: Open, TwoSided
using Oceananigans.Units: kilometers
using Test

FT = Float32
constants = ThermodynamicConstants(FT)

# Sides that keep the state outside of the domain in the field itself, of all kinds of fields that take turns
function radiating_sides()
    scheme = PerturbationAdvection(FT)
    value(c) = (bc = ValueBoundaryCondition(FT(c); scheme); FieldBoundaryConditions(west = bc, east = bc))
    flow = NormalFlowBoundaryCondition(FT(6); scheme)
    return (ρu = FieldBoundaryConditions(west = flow, east = flow), ρθ = value(330), ρqᵉ = value(0.01), ρc = value(0.5))
end

# A moist bubble in shear. The closure solves for the momentum in columns, too, right behind the acoustic loop
function sheared_bubble(share, sides)
    x_topology = isempty(sides) ? Periodic : TwoSided{Open, Open}
    grid = RectilinearGrid(default_arch, FT; size = (32, 8), halo = (5, 5), x = (-6kilometers, 6kilometers), z = (0, 4kilometers),
                           topology = (x_topology, Flat, Bounded))
    weno = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)))
    AtmosphereModels.cow_scalar_swap!(share)
    model = try
        AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                        microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), closure = TKEBasedTurbulenceClosure(FT),
                        tracers = (:ρc, :ρe), momentum_advection = weno, scalar_advection = weno, boundary_conditions = sides)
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

@testset "Memories that hold nothing between two steps, $name" for (name, sides) in ("periodic" => (;), "radiating sides" => radiating_sides())
    expected = let model = sheared_bubble(false, sides)
        map(_ -> (time_step!(model, 3); contents(model)), 1:5)
    end
    @testset "Filled with $value" for value in (NaN32, 1f30)
        model = sheared_bubble(true, sides)
        for step in 1:5
            step == 1 || @test fill_unused_memories!(model, value) ≥ length(prognostic_fields(model))
            time_step!(model, 3)
            @test isequal(contents(model), expected[step])
        end
    end
end

# A scheme that this package has never heard of
struct SchemeOfAUser end

@testset "Only fields whose halos can be filled anew take turns" begin
    keeps_state = AtmosphereModels.keeps_state
    for bc in (nothing, FluxBoundaryCondition(1), GradientBoundaryCondition(1), ValueBoundaryCondition(1), NormalFlowBoundaryCondition(1), NormalFlowBoundaryCondition(nothing))
        @test !keeps_state(bc)
    end
    for scheme in (PerturbationAdvection(FT), SchemeOfAUser())
        @test keeps_state(ValueBoundaryCondition(1; scheme))
        @test keeps_state(NormalFlowBoundaryCondition(1; scheme))
    end
    @testset "Sharing memory: $share" for share in (true, false)
        # none of them gets lost because of a harmless condition: that would only cost time, and nobody would see it
        fields = prognostic_fields(sheared_bubble(share, (;)))
        @test all(name -> is_cow_parent(parent(fields[name])) == share, (:ρqᵉ, :ρc, :ρe))
        fields = prognostic_fields(sheared_bubble(share, radiating_sides()))
        @test !any(name -> is_cow_parent(parent(fields[name])), keys(radiating_sides()))
        @test is_cow_parent(parent(fields.ρe)) == share
    end
end
