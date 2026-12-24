include(joinpath(@__DIR__, "setup.jl"))

#####
##### The diagnosis between two stages has solved for the temperature, and leaves the next stage its linearization
#####

using Breeze, Oceananigans, Test
using Breeze.AtmosphereModels: keeps_diagnosed_moisture_fractions, update_atmosphere_state!, update_radiation!
using Breeze.CompressibleEquations: linearization_for_diagnosis, refresh_linearization_basic_state!
using Breeze.TimeSteppers: RoundToNearest, acoustic_rk3_substep!, leaves_halos_unread, store_initial_state!
using Oceananigans: prognostic_fields

const FT = Float32

# A bubble with cloud, rain and ice in some cells, and nothing in others. (Rows of 32 cells: a processor computes whole vectors, and so all cells alike)
function cloudy_bubble(microphysics)
    Oceananigans.defaults.FloatType = FT
    thermodynamic_constants = Breeze.Thermodynamics.ThermodynamicConstants(FT)
    grid = RectilinearGrid(default_arch, FT; size = (32, 8, 10), halo = (5, 5, 5), x = (0, 32000), y = (0, 8000), z = (0, 12000), topology = (Periodic, Periodic, Bounded))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                            thermodynamic_constants, microphysics, momentum_advection = WENO(FT), scalar_advection = WENO(FT))
    bubble(x, y, z) = exp(-((x - 16000)^2 + (y - 4000)^2 + (z - 3000)^2) / 3000^2)
    set!(model; ρ = (x, y, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, thermodynamic_constants), θ = (x, y, z) -> 300 + z / 400 + 2bubble(x, y, z),
         u = (x, y, z) -> 5 + z / 1000)
    vapor(x, y, z) = 0.012exp(-z / 3000) * (0.5 + bubble(x, y, z))
    set!(model.moisture_density, vapor)
    if !isnothing(microphysics)
        for (name, most) in ((:ρqᶜˡ, 1e-3), (:ρqʳ, 5e-4), (:ρnʳ, 5e3), (:ρqⁱ, 3e-4), (:ρnⁱ, 1e4), (:ρqᶠ, 1e-4), (:ρbᶠ, 2e-7))
            set!(model.microphysical_fields[name], (x, y, z) -> (b = bubble(x, y, z); b > 0.05 ? most * b : 0))
        end
    end
    Oceananigans.TimeSteppers.update_state!(model)
    return model
end

# (F233 and F234 are held off by values, too)
const WAITING = (Breeze.AtmosphereModels.TEMPERATURE_IS_SOLVED_ONCE, Breeze.CompressibleEquations.DIAGNOSIS_LINEARIZES)
function enabled(f, names)
    before = getindex.(WAITING)
    setindex!.(WAITING, true)
    try
        return withenv(f, "AEOLUS_INFRA_ENABLE" => names)
    finally
        setindex!.(WAITING, before)
    end
end
whole(field) = Array(parent(field))
linearization(model) = (s = model.timestepper.substepper; map(whole, (θᴸ = s.linearization_potential_temperature, Cᴸ = s.linearization_pressure_coefficient, Λᴴ = s.fixed_composition_sensitivity)))
left_behind(model) = merge(map(whole, merge(prognostic_fields(model), (; T = model.temperature, p = model.dynamics.pressure))), linearization(model))
different(a, b) = filter(name -> !all(isequal.(a[name], b[name])), keys(a))
steps(model) = (foreach(_ -> time_step!(model, 4), 1:3); left_behind(model))

@testset "The diagnosis makes the linearization of the next stage [$name]" for (name, microphysics) in (("no water", nothing), ("P3", PredictedParticlePropertiesMicrophysics(FT)))
    model = cloudy_bubble(microphysics)
    @test keeps_diagnosed_moisture_fractions(microphysics) && leaves_halos_unread(model, ())
    fields() = linearization_for_diagnosis(model.timestepper.substepper, model)
    @test isnothing(enabled(fields, "")) && isnothing(enabled(fields, "F234")) && !isnothing(enabled(fields, "F233,F234"))
    @test all(name -> withenv(() -> isnothing(enabled(fields, "F233,F234")), name => "1"), ("HOLD_OFF_F233", "HOLD_OFF_F234"))

    # whole steps
    expected = enabled(() -> steps(cloudy_bubble(microphysics)), "")
    @test all(a -> all(isfinite, a), expected)
    for names in ("F233", "F233,F234")
        @test different(enabled(() -> steps(cloudy_bubble(microphysics)), names), expected) == ()
    end

    # one diagnosis between two stages, against the launch that only linearizes
    enabled("F233,F234") do
        store_initial_state!(model)
        acoustic_rk3_substep!(model, 4, 1//3, RoundToNearest(), (); no_rewind = Val(true))
        filled = fields()
        foreach(field -> fill!(parent(field), NaN), (filled.θᴸ, filled.Cᴸ, filled.Λᴴ))
        update_atmosphere_state!(update_radiation!, model, (); compute_tendencies = true, left_to_stage = (:unread_halos,), linearization = filled)
        inside(a) = a[6:37, 6:13, 6:15]
        made = map(inside, linearization(model))
        @test all(a -> all(isfinite, a), made)
        if !isnothing(microphysics)      # cells of both kinds, and the two formulas differ in those with condensate
            μ = model.microphysical_fields
            condensate = sum(Array(interior(μ[name])) for name in (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ))
            @test 0.02 < count(>(0), condensate) / length(condensate) < 0.98
            @test all((made.Λᴴ .!= 0) .== (condensate .!= 0))
        end
        refresh_linearization_basic_state!(model.timestepper.substepper, model)
        @test different(made, map(inside, linearization(model))) == ()
        # a planted last digit is seen
        planted = copy(made.Cᴸ); planted[7, 3, 4] = nextfloat(planted[7, 3, 4])
        @test different(merge(made, (; Cᴸ = planted)), map(inside, linearization(model))) == (:Cᴸ,)
    end
end

@testset "A scheme that adjusts the partition of its moisture leaves it to the stage" begin
    @test !keeps_diagnosed_moisture_fractions(SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()))
end
