include(joinpath(@__DIR__, "setup.jl"))

#####
##### The implicit solve of the momenta and the velocities in one march up the columns (`march_momentum!`)
#####

using Breeze
using Breeze.CompressibleEquations: CompressibleEquations, CompressibleDynamics, SplitExplicitTimeDiscretization
using Breeze.TimeSteppers: TimeSteppers, marches_momentum, momentum_can_march
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Grids: halo_size
using Oceananigans.Solvers: Solvers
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

# All fields that the steps leave behind, halos included
function after_steps(model, steps)
    foreach(_ -> time_step!(model, 3), 1:steps)
    fields_of_step = (Oceananigans.prognostic_fields(model)..., model.velocities..., model.dynamics.pressure,
                      model.timestepper.substepper.time_averaged_velocities...)
    return map(field -> Array(Utils.active_data(parent(field))), fields_of_step)
end

# Behind each launch, what nobody may read is full of NaN: also the momenta that the end of a stage has stored elsewhere
function after_spoiled_steps(model, steps)
    Utils.SPOIL_UNREAD[] = true
    try
        return after_steps(model, steps)
    finally
        Utils.SPOIL_UNREAD[] = false
    end
end

# NaN in the halo of some levels. (A fill writes one level below the first and one above the last, and nobody the ones beyond)
function spoil_halo!(field, levels)
    values = Utils.active_data(parent(field))
    inside = map((n, h) -> h .+ (1:n), size(field), halo_size(field.grid))
    kept = values[inside...]
    fill!(view(values, :, :, halo_size(field.grid)[3] .+ levels), NaN)
    values[inside...] = kept
    return nothing
end

same_bits(a, b) = all(map((x, y) -> all(isfinite, x) && x == y && signbit.(x) == signbit.(y), a, b))

# The march as it is, and with fewer steps a level (`F216`)
const SWITCHES = ("", "F216")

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
        @test !same_bits(after_steps(rising_bubble(; cfl), 2), expected)
        for switch in SWITCHES
            found, spoiled = withenv("AEOLUS_INFRA_ENABLE" => switch) do
                with_march() do
                    model = rising_bubble(; cfl)
                    @test Base.invokelatest(marches_momentum, model, ())
                    after_steps(model, 3), after_spoiled_steps(rising_bubble(; cfl), 3)
                end
            end
            @test same_bits(found, expected)
            @test same_bits(spoiled, expected)
        end
    end

    # The march reads the density beside its columns, which is filled once, at the end of a stage. NaN in front of that fill change nothing.
    # NaN behind it, beside the columns only, spoil the march and nothing else: so nobody has read old values there before
    @testset "The halo of the density" begin
        steps() = Base.invokelatest(after_steps, rising_bubble(), 2)
        expected = steps()
        @eval CompressibleEquations fill_residual_halos!(residual, model) = $spoil_halo!(model.dynamics.dry_density, 0:(size(model.grid, 3) + 1))
        @test same_bits(with_march(steps), expected)
        @eval CompressibleEquations fill_residual_halos!(residual, model) = nothing
        @eval TimeSteppers compute_post_loop_scalar_tendencies!(::PreLoopScalarTendencies, model, Δt, callbacks) =
            $spoil_halo!(model.dynamics.dry_density, 1:size(model.grid, 3))
        @test same_bits(steps(), expected)
        @test !same_bits(with_march(steps), expected)
        @eval TimeSteppers compute_post_loop_scalar_tendencies!(::PreLoopScalarTendencies, model, Δt, callbacks) = nothing
    end

    # If every column were solved again, all bits would be right, and only the time would show it. So here the second solve stores NaN.
    # (This is the last testset, because the function stays replaced)
    @testset "No column is solved again without need" begin
        steps_with(cfl) = after_steps(rising_bubble(; cfl), 2)
        without_need, with_need = steps_with(10), steps_with(1//100)
        @eval Solvers @inline sweep_columns!(i, j, grid, ϕ::Tuple, systems::Tuple, ratios::Tuple) =
            foreach(k -> store_level!(i, j, k, ϕ, map(ϕ -> convert(eltype(ϕ), NaN), ϕ)), 1:size(grid, 3))
        for switch in SWITCHES
            found = withenv(() -> with_march(() -> (steps_with(10), steps_with(1//100))), "AEOLUS_INFRA_ENABLE" => switch)
            @test same_bits(found[1], without_need)
            @test !same_bits(found[2], with_need)
        end
    end
end
