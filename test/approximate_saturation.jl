include(joinpath(@__DIR__, "setup.jl"))

#####
##### The static stability of the turbulence asks an approximate saturation first (`first_look_at_stability`)
#####

using Breeze
using Breeze.AtmosphereModels: AtmosphereModelBuoyancy, total_density
using Breeze.Thermodynamics: saturation_specific_humidity
using Breeze.TurbulenceClosures: DryStaticStability, MoistStaticStability, TKEBasedTurbulenceClosure, moist_stateᶜᶜᶜ, saturation_specific_humidityᶜᶜᶜ
using Oceananigans
using Oceananigans.Grids: Open
using Oceananigans.TurbulenceClosures: buoyancy_force, buoyancy_tracers
using Random: Xoshiro
using Test

@testset "Approximate saturation first [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    TC, TH = Breeze.TurbulenceClosures, Breeze.Thermodynamics
    constants = ThermodynamicConstants(FT)

    # (the GPU's functions have a test of their own, `manual/approximate_saturation.jl`)
    @testset "the approximate curve is close enough" begin
        for equilibrium in (WarmPhaseEquilibrium(), MixedPhaseEquilibrium(FT)), ρ in FT.((0.05, 1.2))
            worst = maximum(FT.(range(100, 600, length=20011))) do T
                exact = saturation_specific_humidity(T, ρ, constants, equilibrium)
                abs(TH.approximate_saturation_specific_humidity(T, ρ, constants, equilibrium) / exact - 1)
            end
            @test worst < TH.APPROXIMATE_SATURATION_ERROR / 10
        end
    end

    @testset "every bit of the stability stays as it is" begin
        grid = RectilinearGrid(default_arch, FT; size=64, z=(0, 6400), topology=(Flat, Flat, Bounded))
        model = AtmosphereModel(grid; microphysics=SaturationAdjustment(FT), advection=nothing)
        ss, Δz⁻¹ = MoistStaticStability(), FT(0.01)
        unsaturated = 0
        for amplitude in FT.((1e-7, 1e-4, 1e-2, 0.5))
            set!(model; T = z -> 285 - 0.006z, qᵗ = 0.004)
            buoyancy, tracers = buoyancy_force(model), buoyancy_tracers(model)
            @allowscalar for k in 1:64      # around saturation, by more and less than the margin
                Tᵏ, p, ρ, q = moist_stateᶜᶜᶜ(1, 1, k, grid, buoyancy, tracers.T, tracers.qᵛᵉ)
                tracers.qᵛᵉ[1, 1, k] = saturation_specific_humidityᶜᶜᶜ(1, 1, k, grid, buoyancy, tracers.T, tracers.qᵛᵉ) * (1 + amplitude * sinpi(FT(0.37) * k))
            end
            k_nan = 40
            @allowscalar tracers.qᵛᵉ[1, 1, k_nan] = NaN
            @allowscalar for k in 2:64
                looks = map(l -> TC.first_look_at_stability(1, 1, l, grid, buoyancy, tracers.T, tracers.qᵛᵉ), (k - 1, k))
                exact = map(l -> TC.moist_stability_state(1, 1, l, grid, buoyancy, tracers.T, tracers.qᵛᵉ), (k - 1, k))
                @test TC.face_static_stability(looks..., Δz⁻¹, ss, buoyancy) === TC.face_static_stability(exact..., Δz⁻¹, ss, buoyancy)
                unsaturated += looks[1].excess + looks[2].excess < 0
            end
        end
        @test 10 < unsaturated < 200
    end

    # The switch F200 lets a launch take this closure in the place of its own. Only the kind of its stability is another one
    @testset "the closure that a launch takes" begin
        moist, dry = TKEBasedTurbulenceClosure(FT), TKEBasedTurbulenceClosure(FT; static_stability=DryStaticStability())
        looks = TC.with_first_look(moist)
        @test looks.static_stability isa TC.MoistStaticStabilityWithFirstLook
        @test all(getfield(looks, name) === getfield(moist, name) for name in fieldnames(typeof(moist)) if name != :static_stability)
        @test typeof(looks).parameters[1] === typeof(moist).parameters[1]
        @test TC.with_first_look(dry) === dry
        @test eltype(looks.minimum_tke) === FT
    end

    # P3 takes what falls from the densities. It is subtracted from the total water, so beside much of it rounding could hide a small saturation
    @testset "much ice and rain in cold air" begin
        grid = RectilinearGrid(default_arch, FT; size=256, z=(0, 16000), topology=(Flat, Flat, Bounded))
        base = buoyancy_force(AtmosphereModel(grid; microphysics=SaturationAdjustment(FT), advection=nothing))
        p3 = P3Microphysics(FT(1e-14), FT(1e-16), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing)
        names = (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ, :qʳ, :qⁱ, :qʷⁱ)
        μ = NamedTuple{names}(ntuple(_ -> CenterField(grid), length(names)))
        buoyancy = AtmosphereModelBuoyancy(base.dynamics, base.formulation, base.thermodynamic_constants, p3, μ)
        T, qᵛ, ρ = CenterField(grid), CenterField(grid), total_density(base.dynamics)
        ss, rng, unsure, sure = MoistStaticStability(), Xoshiro(1), 0, 0
        for amplitude in FT.((0, 1e-6, 1e-3, 1e-2, 0.03)), falling in FT.((0, 1e-8, 1e-3, 0.03))
            @allowscalar for k in 1:256
                T[1, 1, k] = 190 + 110rand(rng, FT)
                for (density, ratio) in ((:ρqʳ, :qʳ), (:ρqⁱ, :qⁱ), (:ρqʷⁱ, :qʷⁱ))
                    μ[density][1, 1, k] = falling * rand(rng, FT) * ρ[1, 1, k]
                    μ[ratio][1, 1, k] = μ[density][1, 1, k] / ρ[1, 1, k]
                end
                qᵛ[1, 1, k] = 0
                saturation = TC.moist_stability_state(1, 1, k, grid, buoyancy, T, qᵛ).qˢ
                qᵛ[1, 1, k] = saturation * (1 + amplitude * (2rand(rng, FT) - 1))
            end
            @allowscalar for k in 2:256
                looks = map(l -> TC.first_look_at_stability(1, 1, l, grid, buoyancy, T, qᵛ), (k - 1, k))
                exact = map(l -> TC.moist_stability_state(1, 1, l, grid, buoyancy, T, qᵛ), (k - 1, k))
                @test TC.face_static_stability(looks..., FT(0.01), ss, buoyancy) === TC.face_static_stability(exact..., FT(0.01), ss, buoyancy)
                looks[1].excess + looks[2].excess < 0 ? (sure += 1) : (unsure += 1)
            end
        end
        @test sure > 100 && unsure > 100
    end

    # Outside of the walls the densities follow the user's boundary conditions, and the stored fractions are copies of the first cells inside
    # (no model runs with open sides, so the fields are those of a periodic box. Only what asks for the walls gets the other grid)
    box(X) = RectilinearGrid(default_arch, FT; size=(4, 32), x=(0, 400), z=(0, 3200), topology=(X, Flat, Bounded))
    with_ground(X) = ImmersedBoundaryGrid(box(X), GridFittedBottom(x -> 250))
    @testset "halos behind walls, $name" for (name, grid) in ("walls" => box(Bounded), "open sides" => box(Open), "ground and walls" => with_ground(Bounded),
                                                               "ground and open sides" => with_ground(Open))
        base = buoyancy_force(AtmosphereModel(box(Periodic); microphysics=SaturationAdjustment(FT), advection=nothing))
        p3 = P3Microphysics(FT(1e-14), FT(1e-16), nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing)
        densities, ratios = (:ρqʳ, :ρqⁱ, :ρqʷⁱ), (:qʳ, :qⁱ, :qʷⁱ)
        μ = NamedTuple{(:ρqᶜˡ, densities..., ratios...)}(ntuple(_ -> CenterField(box(Periodic)), 7))
        buoyancy = AtmosphereModelBuoyancy(base.dynamics, base.formulation, base.thermodynamic_constants, p3, μ)
        T, qᵛ, ρ = CenterField(box(Periodic)), CenterField(box(Periodic)), total_density(base.dynamics)
        ss, rng, sure = MoistStaticStability(), Xoshiro(2), 0
        other(looks, exact) = TC.face_static_stability(looks..., FT(0.01), ss, buoyancy) !== TC.face_static_stability(exact..., FT(0.01), ss, buoyancy)
        for wall_value in FT.((0, 0.01, -0.01)), falling in FT.((0, 0.005))
            differ = 0
            @allowscalar begin
                for k in 0:33, i in 0:5
                    inside = clamp(i, 1, 4), 1, clamp(k, 1, 32)
                    T[i, 1, k] = 285
                    for (density, ratio) in zip(densities, ratios)
                        μ[ratio][i, 1, k] = falling
                        μ[density][i, 1, k] = (i, 1, k) == inside ? falling * ρ[inside...] : wall_value
                    end
                end
                for k in 0:33, i in 0:5
                    qᵛ[i, 1, k] = 0
                    state = TC.moist_stability_state(i, 1, k, grid, buoyancy, T, qᵛ)
                    qᵛ[i, 1, k] = state.qˢ * (FT(0.95) + rand(rng, FT) / 10) - state.qʷ
                end
                for k in 1:32, i in 0:5
                    looks = map(l -> TC.first_look_at_stability(i, 1, l, grid, buoyancy, T, qᵛ), (k - 1, k))
                    exact = map(l -> TC.moist_stability_state(i, 1, l, grid, buoyancy, T, qᵛ), (k - 1, k))
                    differ += other(looks, exact)
                    sure += looks[1].excess + looks[2].excess < 0
                end
            end
            @test differ == 0
        end
        @test sure > 100
    end
end
