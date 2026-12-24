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

# Sides that keep a state outside of the cells, in the field itself. A radiating scheme does so, and a function that reads its own old value
own_old_face(j, k, grid, clock, fields) = @inbounds fields.ρu[grid.Nx + 1, j, k] / 2 + 3
own_old_halo(j, k, grid, clock, fields) = @inbounds fields.ρc[grid.Nx + 1, j, k] / 2 + 0.2f0

function sides_with_a_state()
    radiating(c) = (bc = ValueBoundaryCondition(FT(c); scheme = PerturbationAdvection(FT)); FieldBoundaryConditions(west = bc, east = bc))
    return (ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(6)), east = NormalFlowBoundaryCondition(own_old_face; discrete_form = true)),
            ρc = FieldBoundaryConditions(west = ValueBoundaryCondition(FT(0.5)), east = ValueBoundaryCondition(own_old_halo; discrete_form = true)),
            ρθ = radiating(330), ρqᵉ = radiating(0.01))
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

@testset "Memories that hold nothing between two steps, $name" for (name, sides) in ("periodic" => (;), "sides with a state" => sides_with_a_state())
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

@testset "Only fields whose halos are filled anew take turns" begin
    (; is_filled_anew, keeps_state_outside) = AtmosphereModels
    reads_itself(z, t, ρc) = ρc
    for bc in (FluxBoundaryCondition(1), FluxBoundaryCondition(own_old_halo; discrete_form = true), GradientBoundaryCondition(1), ValueBoundaryCondition(1),
               ValueBoundaryCondition((z, t) -> z), NormalFlowBoundaryCondition(1), NormalFlowBoundaryCondition(nothing))
        @test is_filled_anew(bc)
    end
    for bc in (ValueBoundaryCondition(1; scheme = PerturbationAdvection(FT)), NormalFlowBoundaryCondition(1; scheme = PerturbationAdvection(FT)),
               ValueBoundaryCondition(1; scheme = SchemeOfAUser()), ValueBoundaryCondition(own_old_halo; discrete_form = true),
               GradientBoundaryCondition(own_old_halo; discrete_form = true), NormalFlowBoundaryCondition(own_old_face; discrete_form = true),
               ValueBoundaryCondition(reads_itself; field_dependencies = :ρc))
        @test !is_filled_anew(bc)
    end
    # a side without a condition, and a lid that somebody computes
    grid = RectilinearGrid(default_arch, FT; size = (4, 4), extent = (1, 1), topology = (Bounded, Flat, Bounded))
    @test !keeps_state_outside(CenterField(grid))
    @test keeps_state_outside(CenterField(grid; boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Center()); east = nothing)))
    @test keeps_state_outside(ZFaceField(grid)) && !keeps_state_outside(ZFaceField(grid); lid_is_computed = true)
    @testset "Sharing memory: $share" for share in (true, false)
        # none of them gets lost because of a harmless condition: that would only cost time, and nobody would see it
        model = sheared_bubble(share, (;))
        fields = prognostic_fields(model)
        @test all(name -> is_cow_parent(parent(fields[name])) == share, (:ρqᵉ, :ρc, :ρe))
        @test all(pair -> is_cow_parent(parent(first(pair))) == share, fields_and_copies(model))
        fields = prognostic_fields(sheared_bubble(share, sides_with_a_state()))
        @test !any(name -> is_cow_parent(parent(fields[name])), keys(sides_with_a_state()))
        @test is_cow_parent(parent(fields.ρe)) == share
    end
end
