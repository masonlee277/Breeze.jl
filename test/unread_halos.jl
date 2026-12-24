include(joinpath(@__DIR__, "setup.jl"))

#####
##### Halos in x and y that no cell reads from its neighbors wait for the end of a step. With `SPOIL_UNREAD` they hold NaN until then
#####

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels, densities_of_other_fields, update_atmosphere_state!, update_radiation!
using Breeze.TimeSteppers: RoundToNearest, acoustic_rk3_substep!, leaves_halos_unread, store_initial_state!
using Oceananigans
using Oceananigans: UpdateStateCallsite, TimeStepCallsite, prognostic_fields
using Oceananigans.Fields: forget_halo_regions!
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Units
using Oceananigans.Utils: Utils
using Test

const FT = Float32

function turbulent_bubble(topology = (Periodic, Periodic, Bounded); size = (12, 10, 8), center = (0, 0), timestepper_kwargs = (;))
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch, FT; size, halo = (5, 5, 5), x = (-6kilometers, 6kilometers), y = (-6kilometers, 6kilometers), z = (0, 4kilometers), topology)
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                            microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), tracers = :ρc, closure = TKEBasedTurbulenceClosure(FT),
                            momentum_advection = WENO(FT), scalar_advection = WENO(FT), timestepper_kwargs)
    bubble(x, y, z) = exp(-((x - center[1])^2 + (y - center[2])^2 + (z - 1500)^2) / 1500^2)
    constants = model.thermodynamic_constants
    set!(model; ρ = (x, y, z) -> adiabatic_hydrostatic_density(z, 101325.0, 300.0, 100000.0, constants), θ = (x, y, z) -> 300 + 2bubble(x, y, z),
         qᵗ = (x, y, z) -> 0.018bubble(x, y, z), ρc = bubble, u = (x, y, z) -> 5 + z / 1000, w = (x, y, z) -> 5bubble(x, y, z) * sinpi(z / 4kilometers))
    return model
end

# Everything that a step leaves behind, halos included
whole(field) = Array(parent(field))
function left_behind(model)
    (; Kᵘ, Kᶜ, Kᵉ, N², ℓᵐ, Lᵉ) = model.closure_fields
    return map(whole, merge(prognostic_fields(model), model.velocities, (; T = model.temperature, Kᵘ, Kᶜ, Kᵉ, N², ℓᵐ, Lᵉ)))
end

# The names of the fields that differ
different(a, b) = filter(name -> !all(isequal.(a[name], b[name])), keys(a))
without(f) = withenv(f, "AEOLUS_INFRA_DISABLE" => "F155")

function with_NaN(f)
    Utils.SPOIL_UNREAD[] = true
    try
        return f()
    finally
        Utils.SPOIL_UNREAD[] = false
    end
end
steps(model, n = 3; callbacks = ()) = (foreach(_ -> time_step!(model, 3; callbacks), 1:n); left_behind(model))

# The halos in x and y of an array with `n` cells
function sides(a, n, halo = 5)
    x, y = axes(a, 1), axes(a, 2)
    return [a[i, j, k] for i in x, j in y, k in halo+1:halo+n[3] if !(halo < i <= halo + n[1] && 1 <= j <= size(a, 2)) || !(halo < j <= halo + n[2])]
end

# With `swaps`, a field and its copy from the start of the step share their memory until the first write
@testset "Halos that no cell reads hold NaN between the stages [swaps = $swaps]" for swaps in (false, true)
    AtmosphereModels.cow_scalar_swap!(swaps)
    model = try
        turbulent_bubble()
    finally
        AtmosphereModels.cow_scalar_swap!(false)
    end
    @test leaves_halos_unread(model, ()) && !without(() -> leaves_halos_unread(model, ()))
    update_between_stages() = update_atmosphere_state!(update_radiation!, model, (); compute_tendencies = true, left_to_stage = (:unread_halos,))
    store_initial_state!(model)
    acoustic_rk3_substep!(model, 3, 1//3, RoundToNearest(), (); no_rewind = Val(true))
    with_NaN(update_between_stages)

    scalars = Base.structdiff(prognostic_fields(model), model.momentum)
    unread = densities_of_other_fields(model, scalars)
    n = size(model.grid)
    buffers() = map(field -> Utils.active_data(parent(field)), values(scalars))
    before = buffers()
    acoustic_rk3_substep!(model, 3, 1//2, RoundToNearest(), ())
    update_between_stages()
    @test all(map(===, buffers(), before))      # nobody has filled them since: NaN is still there
    @test :ρθ in unread && !(:ρᵈ in unread) && !(:ρc in unread) && !(:ρe in unread)
    for name in keys(scalars)
        values = sides(whole(scalars[name]), n)
        @test name in unread ? all(isnan, values) : all(isfinite, values)
        @test all(isfinite, Array(interior(scalars[name])))
    end
    for (field, filled) in ((model.closure_fields.Kᵘ, true), (model.closure_fields.Kᵉ, true), (model.closure_fields.N², false), (model.closure_fields.Lᵉ, false))
        rim = whole(field)[5:n[1]+6, 5:n[2]+6, 7:n[3]+5]      # one cell more than the interior, corners included, without the lowest and highest face
        rim[2:end-1, 2:end-1, :] .= filled ? 0 : NaN
        @test all(filled ? isfinite : isnan, rim)
    end
end

@testset "A step leaves the same behind, halos included" begin
    for n in ((12, 10, 8), (8, 16, 8))
        expected = without(() -> steps(turbulent_bubble(; size = n)))
        @test all(x -> all(isfinite, x), expected)
        @test different(steps(turbulent_bubble(; size = n)), expected) == ()
        @test different(with_NaN(() -> steps(turbulent_bubble(; size = n))), expected) == ()
    end
    expected = without(() -> steps(turbulent_bubble(), 1))
    @test different(steps(turbulent_bubble(), 1), expected) == ()
    @test different(with_NaN(() -> steps(turbulent_bubble(), 1)), expected) == ()

    # Tendencies behind the acoustic loop read tracers across the seam that were converted without a halo fill behind it
    at_the_seam(post_loop) = turbulent_bubble(; center = (5500, -5500), timestepper_kwargs = (; post_loop_scalar_tendencies = post_loop))
    for post_loop in (false, true)
        expected = without(() -> steps(at_the_seam(post_loop)))
        @test all(x -> all(isfinite, x), expected)
        @test different(steps(at_the_seam(post_loop)), expected) == ()
        @test different(with_NaN(() -> steps(at_the_seam(post_loop))), expected) == ()
    end
end

@testset "The mixing length is only stored by the last stage" begin
    before = Breeze.TurbulenceClosures.MIXING_LENGTH_WAITS[]
    Breeze.TurbulenceClosures.MIXING_LENGTH_WAITS[] = true
    enabled(f, names) = withenv(f, "AEOLUS_INFRA_ENABLE" => names)
    # A step leaves the same behind, also if the mixing length holds NaN when it begins
    function steps_from_NaN(model)
        foreach(_ -> (interior(model.closure_fields.ℓᵐ) .= NaN; time_step!(model, 3)), 1:3)
        return left_behind(model)
    end
    expected = enabled(() -> steps(turbulent_bubble()), "F129c")
    @test all(isfinite, expected.ℓᵐ)
    @test different(enabled(() -> steps(turbulent_bubble()), "F129c,F231"), expected) == ()
    @test different(enabled(() -> steps_from_NaN(turbulent_bubble()), "F129c,F231"), expected) == ()

    # What an update leaves behind, and how many numbers of the mixing length it hasn't stored
    function after_an_update(names, left_to_stage)
        enabled(names) do
            model = turbulent_bubble()
            interior(model.closure_fields.ℓᵐ) .= NaN
            update_atmosphere_state!(update_radiation!, model, (); compute_tendencies = true, left_to_stage)
            return left_behind(model), count(isnan, interior(model.closure_fields.ℓᵐ)), length(interior(model.closure_fields.ℓᵐ))
        end
    end
    # Between two stages it is left out, and nothing else changes. If somebody could look, or without the kernel that is meant, it is stored
    for (names, others, left_to_stage, is_stored) in (("F129c,F231", "F129c", (:unread_halos,), false), ("F129c,F231", "F129c", (), true), ("F231", "", (:unread_halos,), true))
        (fields, missing_numbers, all_numbers), (control, missing_in_control, _) = after_an_update(names, left_to_stage), after_an_update(others, left_to_stage)
        @test missing_in_control == 0
        @test missing_numbers == (is_stored ? 0 : all_numbers)
        @test different(fields, control) == (is_stored ? () : (:ℓᵐ,))
    end
    Breeze.TurbulenceClosures.MIXING_LENGTH_WAITS[] = before
end

# A scheme from elsewhere that spreads the moisture horizontally, from densities in the halos
struct SpreadsMoisture end
struct ForeignLength <: Breeze.TurbulenceClosures.AbstractMixingLength end
Breeze.TurbulenceClosures.convert_eltype(::Type, length::ForeignLength) = length

@testset "The first step of a model holds NaN there, and a foreign part switches the rule off" begin
    model = turbulent_bubble()
    @test Breeze.TimeSteppers.takes_its_first_step!(model) && !Breeze.TimeSteppers.takes_its_first_step!(model)
    @test Breeze.TimeSteppers.takes_its_first_step!(turbulent_bubble())

    foreign(x) = Breeze.TimeSteppers.has_foreign_part(typeof(x))
    known = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium())
    @test !foreign(model.microphysics) && !foreign(model.closure) && !foreign(nothing)
    @test !foreign(BulkMicrophysics(known, nothing, nothing, nothing))
    @test foreign(BulkMicrophysics(known, nothing, SpreadsMoisture(), nothing))
    @test foreign(TKEBasedTurbulenceClosure(FT; mixing_length = ForeignLength()))
    @test foreign((x -> x,)) && foreign(Any[1])
end

@testset "Where somebody else could read them, all halos are filled" begin
    model = turbulent_bubble()
    seen = Ref(0)
    look(model) = (seen[] += 1; all(isfinite, sides(whole(prognostic_fields(model).ρθ), size(model.grid))) || error("a callback found NaN"); nothing)
    within = Callback(look, IterationInterval(1); callsite = UpdateStateCallsite())
    @test !leaves_halos_unread(model, (within,))
    steps(model, 2; callbacks = (within,))
    @test seen[] >= 6
    @test !leaves_halos_unread(turbulent_bubble((Bounded, Periodic, Bounded)), ())
end
