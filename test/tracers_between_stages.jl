include(joinpath(@__DIR__, "setup.jl"))

#####
##### Tracers that aren't turned back into densities before a stage that computes them anew (`stage_replaces_tracers`)
#####

using Breeze
using Breeze: BulkDrag
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.CompressibleEquations: CompressibleDynamics, SplitExplicitTimeDiscretization
using Breeze.TimeSteppers: stage_replaces_tracers
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.BoundaryConditions: FluxBoundaryCondition
using Oceananigans.TurbulenceClosures: ExplicitTimeDiscretization
using Oceananigans.Units: kilometers
using Oceananigans.Utils: active_data
using Test

FT = Float32
constants = ThermodynamicConstants(FT)

# A moist bubble in shear with a passive tracer, over a surface with drag. `gustiness` is that of the drag: by default it is computed
# from the TKE, if there is any
function sheared_bubble(; closure = TKEBasedTurbulenceClosure(FT), gustiness = (; gustiness = 1), tracer_flux = nothing, share = false)
    grid = RectilinearGrid(default_arch, FT; size = (12, 8), halo = (5, 5), x = (-6kilometers, 6kilometers), z = (0, 4kilometers),
                           topology = (Periodic, Flat, Bounded))
    weno = WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100)))
    drag() = FieldBoundaryConditions(bottom = BulkDrag(; coefficient = FT(1e-3), surface_temperature = 300, gustiness...))
    boundary_conditions = (; ρu = drag(), ρv = drag())
    isnothing(tracer_flux) || (boundary_conditions = merge(boundary_conditions, (; ρc = FieldBoundaryConditions(bottom = tracer_flux))))
    AtmosphereModels.cow_scalar_swap!(share)
    model = try
        AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                        microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), closure, boundary_conditions,
                        tracers = isnothing(closure) ? (:ρc,) : (:ρc, :ρe), momentum_advection = weno, scalar_advection = weno)
    finally
        AtmosphereModels.cow_scalar_swap!(false)
    end
    bubble(x, z) = exp(-(x^2 + (z - 1500)^2) / 1500^2)
    set!(model; ρ = (x, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, constants), θ = (x, z) -> 300 + 2bubble(x, z),
         qᵗ = (x, z) -> 0.018bubble(x, z), ρc = bubble, u = (x, z) -> 5 + z / 1000, w = (x, z) -> 5bubble(x, z) * sinpi(z / 4kilometers))
    isnothing(closure) || set!(model; ρe = (x, z) -> 0.1 + bubble(x, z))
    return model
end

# All fields after some steps, halos included
function after_steps(model; steps = 3)
    foreach(_ -> time_step!(model, 3), 1:steps)
    return map(field -> Array(active_data(parent(field))), values(merge(Oceananigans.prognostic_fields(model), model.velocities)))
end

switched_off(f) = withenv(f, "AEOLUS_INFRA_DISABLE" => "F129a")
same_bits(a, b) = all(map((x, y) -> all(isfinite, x) && isequal(x, y), a, b))

@testset "Tracers between the stages of a step" begin
    @testset "Same bits: $(nameof(typeof(closure))), sharing memory $share" for closure in (TKEBasedTurbulenceClosure(FT), nothing), share in (false, true)
        model = sheared_bubble(; closure, share)
        @test stage_replaces_tracers(model)
        @test switched_off(() -> !stage_replaces_tracers(model))
        @test same_bits(after_steps(model), switched_off(() -> after_steps(sheared_bubble(; closure))))
    end

    @testset "Where somebody reads the tracers in between" begin
        # a drag whose gustiness is computed from the TKE, which is the default with this closure
        @test !stage_replaces_tracers(sheared_bubble(gustiness = (;)))
        # explicit sinks are proportional to the TKE
        @test !stage_replaces_tracers(sheared_bubble(closure = TKEBasedTurbulenceClosure(ExplicitTimeDiscretization(), FT)))
        # a flux that may read anything
        @test !stage_replaces_tracers(sheared_bubble(tracer_flux = FluxBoundaryCondition((x, t, c) -> -c, field_dependencies = :ρc)))
        @test stage_replaces_tracers(sheared_bubble(tracer_flux = FluxBoundaryCondition(1)))
    end
end
