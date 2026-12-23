#####
##### The last substep and the end of a stage in one visit of the columns
#####
##### The last horizontal step, the predictors, the column solve and the end of the stage read the same arrays, and each of them reads what
##### the one before has stored. Here they are the way up, the solve and the way down of `visit_columns!`. Columns are visited at
##### different times, so a column may only store what no neighbor reads any more: the new (ρu)′, (ρv)′ and (ρθ)′ go into memory that
##### only this column has read, and the last damping, which needs the new (ρθ)′ of the neighbors, is a launch of its own.
#####

import Oceananigans.Solvers: climb, descend!, divide_row, factorized_row, is_visited, upper_ratio, work_between!, works_between
using Oceananigans.Solvers: can_visit_columns, is_identity, visit_columns!
using Oceananigans.Utils: corrected_quotient, rounded_product

# `implicit`: does this visit take the columns in which a part of the vertical advection of (ρθ)′ is implicit, or all others?
struct LastSubstep{implicit, A}
    arguments :: A
    LastSubstep{implicit}(arguments::A) where {implicit, A} = new{implicit, A}(arguments)
end

Adapt.adapt_structure(to, work::LastSubstep{implicit}) where implicit = LastSubstep{implicit}(adapt(to, work.arguments))

# (ρu)′ or (ρv)′ after the horizontal step of the last substep, computed wherever it is read
struct SteppedMomentum{direction, G, A}
    grid :: G
    arguments :: A
    SteppedMomentum{direction}(grid::G, arguments::A) where {direction, G, A} = new{direction, G, A}(grid, arguments)
end

Base.eltype(m::SteppedMomentum) = eltype(m.arguments.ρu′)

@inline function Base.getindex(m::SteppedMomentum{:x}, i, j, k)
    s = m.arguments
    return damped_x_step(i, j, k, m.grid, s.ρu′, s.dynamics, s.Δτ, s.Δτᵐ, s.ρθ′, s.Cᴸ, s.Gρu, s.ρθ′ˢ⁻, s.θᴸ, s.x_damping_scale)
end

@inline function Base.getindex(m::SteppedMomentum{:y}, i, j, k)
    s = m.arguments
    return damped_y_step(i, j, k, m.grid, s.ρv′, s.dynamics, s.Δτ, s.Δτᵐ, s.ρθ′, s.Cᴸ, s.Gρv, s.ρθ′ˢ⁻, s.θᴸ, s.y_damping_scale)
end

@inline is_visited(work::LastSubstep{implicit}, i, j) where implicit = has_implicit_half(work.arguments.advection_system, i, j) == implicit
@inline has_implicit_half(::Nothing, i, j) = false
@inline has_implicit_half(system, i, j) = !is_identity(system.identity, i, j)

# The way up: ρ′★, (ρθ)′★ and the horizontal differences of the moisture content's flux. (The differences are kept without the factor V⁻¹.
# A product that waits in memory is a number for the compiler, which would then fuse another product with the sum than on the way
# through the kernels one by one.)
@inline function climb(work::LastSubstep, i, j, k, grid)
    s = work.arguments
    ρu′ = SteppedMomentum{:x}(grid, s)
    ρv′ = SteppedMomentum{:y}(grid, s)
    Σρu′ = SumOfArrays{2}(s.sums.u, ρu′)
    Σρv′ = SumOfArrays{2}(s.sums.v, ρv′)
    @inbounds begin
        ρ★, ρθ★ = compute_predictors(i, j, k, s.ρ′, s.ρθ′, s.ρw′, ρu′, ρv′, grid, s.Δτ, s.δτˢ⁻, s.Gˢρ, s.Gˢρᵡ, s.fθ, s.θᴸ)
        s.averages.u[i, j, k] = velocity_from_momentum(s.momentum.ρu[i, j, k] + Σρu′[i, j, k] * s.inv_Nτ, ℑxᶠᵃᵃ(i, j, k, grid, s.ρᴸ))
        s.averages.v[i, j, k] = velocity_from_momentum(s.momentum.ρv[i, j, k] + Σρv′[i, j, k] * s.inv_Nτ, ℑyᵃᶠᵃ(i, j, k, grid, s.ρᴸ))
        s.ρu′ⁿ[i, j, k] = ρu′[i, j, k]
        s.ρv′ⁿ[i, j, k] = ρv′[i, j, k]
    end
    δʰ = δxTᶜᵃᵃ(i, j, k, grid, θFˣ, s.Λᴴ, Σρu′) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, s.Λᴴ, Σρv′)
    return ρ★, before_implicit_half(work, s.advection_system, i, j, k, grid, ρθ★, ρ★), δʰ
end

# As in `_build_and_solve_implicit_advection_predictors!`: its solve is for (ρθ)′★ - θᴸ ρ′★, and rounds the last product before adding it
@inline before_implicit_half(work, ::Nothing, i, j, k, grid, ρθ★, ρ★) = ρθ★
@inline function before_implicit_half(::LastSubstep{implicit}, system, i, j, k, grid, ρθ★, ρ★) where implicit
    θᴸ = @inbounds system.θᴸ[i, j, k]
    θρ★ = θᴸ * ρ★
    f = ρθ★ - θρ★
    return implicit ? f : k == size(grid, 3) ? f + rounded_product(θᴸ, ρ★) : f + θρ★
end

works_between(::LastSubstep{implicit}) where implicit = implicit

@inline function work_between!(work::LastSubstep{true}, i, j, grid, (ρ★, ρθ★, δʰ))
    (; a, β, t, θᴸ) = work.arguments.advection_system
    Nz = size(grid, 3)
    @inbounds begin
        ϕ = corrected_quotient(ρθ★[i, j, 1], β[i, j, 1])
        ρθ★[i, j, 1] = ϕ
        for k = 2:Nz
            f, βᵏ = ρθ★[i, j, k], β[i, j, k]
            ϕ = ifelse(abs(βᵏ) > 10 * eps(typeof(βᵏ)), corrected_quotient(f - masked_multiply(a[i, j, k - 1], ϕ), βᵏ), f)
            ρθ★[i, j, k] = ϕ
        end
        ρθ★[i, j, Nz] = ϕ + rounded_product(θᴸ[i, j, Nz], ρ★[i, j, Nz])
        for k = Nz-1:-1:1
            ϕ = ρθ★[i, j, k] - masked_multiply(t[i, j, k + 1], ϕ)
            ρθ★[i, j, k] = ϕ + θᴸ[i, j, k] * ρ★[i, j, k]
        end
    end
    return nothing
end

@inline function factorized_row(work::LastSubstep, i, j, k, grid, (ρ★, ρθ★, δʰ))
    s = work.arguments
    @inbounds begin
        Gρwᵖ, Gρwᵇ, _ = vertical_pressure_and_buoyancy_rhs(i, j, k, grid, s.dynamics, ρ★, ρθ★, s.ρ′, s.ρθ′, s.Cᴸ, s.g, s.δτᵐ⁺, s.δτˢ⁻,
                                                           s.Cᴸ[i, j, k - 1], ρθ★[i, j, k - 1], s.ρθ′[i, j, k - 1],
                                                           ρ★[i, j, k - 1], s.ρ′[i, j, k - 1], eltype(grid))
        ρw⁰ = s.ρw′[i, j, k]
        ρw⁺ = (s.dˢ⁻ != 0 || k < size(grid, 3)) ? s.ρw′[i, j, k + 1] : zero(ρw⁰)
        Gρwᵈ = vertical_damping_rhs(i, j, k, grid, s.dˢ⁻, s.ρw′[i, j, k - 1], ρw⁰, ρw⁺)
        Gρwˢ = sponge_rhs(i, j, k, grid, s.sponge, s.δτˢ⁻, ρw⁰)
        rhs = ρw⁰ + s.Δτ * s.fw * s.Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ
        return s.a[i, j, k - 1], s.β[i, j, k], rhs
    end
end

@inline upper_ratio(work::LastSubstep, i, j, k, grid) = @inbounds work.arguments.t[i, j, k + 1]
@inline divide_row(::LastSubstep, f, β) = corrected_quotient(f, β)

# The way down: ρ′ and (ρθ)′, the average of w, and the new state but for (ρu, ρv)
@inline function descend!(work::LastSubstep, i, j, k, grid, (ρ★, ρθ★, δʰ), ρw′)
    s = work.arguments
    Σρw′ = SumOfArrays{2}(s.sums.w, ρw′)
    @inbounds begin
        ϕ, ϕ⁺, Δz⁻¹ = ρw′[i, j, k], ρw′[i, j, k + 1], Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
        θF = ℑbzᵃᵃᶠ_from_neighbors(i, j, k, grid, s.θᴸ[i, j, k], s.θᴸ[i, j, k - 1]) * ϕ
        # (the sweep carries this product from the level above, so it is rounded)
        θF⁺ = rounded_product(ℑbzᵃᵃᶠ_from_neighbors(i, j, k + 1, grid, s.θᴸ[i, j, k + 1], s.θᴸ[i, j, k]), ϕ⁺)
        ρ′ = ρ★[i, j, k] - s.δτᵐ⁺ * ((ϕ⁺ - ϕ) * Δz⁻¹)
        ρθ′ = ρθ★[i, j, k] - s.δτᵐ⁺ * ((θF⁺ - θF) * Δz⁻¹)
        s.ρθ′ⁿ[i, j, k] = ρθ′

        ∇_ΛM = V⁻¹ᶜᶜᶜ(i, j, k, grid) * δʰ[i, j, k] + ∂zᶜᶜᶜ(i, j, k, grid, fast_content_flux_z, s.Λᴴ, s.dynamics, Σρw′, ρw′, nothing, nothing, s.rewind, s.momentum, s.ωˢ⁻)
        ρχ′ = ρθ′ - (s.content[i, j, k] - s.Δτ * ∇_ΛM)

        ρwᴸ = transport_ρw(i, j, k, grid, s.dynamics, s.momentum.ρu, s.momentum.ρv, s.momentum.ρw)
        ρw = ρwᴸ + (Σρw′[i, j, k] - s.ωˢ⁻ * (ϕ - s.rewind[i, j, k])) * s.inv_Nτ
        s.averages.w[i, j, k] = velocity_from_momentum(ρw, ℑzᵃᵃᶠ(i, j, k, grid, s.ρᴸ)) * (k > 1)

        s.ρ[i, j, k] = rounded_add(s.rounding, s.ρᴸ[i, j, k], ρ′, i, j, k, offset_rounding_key(s.key, 1))
        s.ρχ[i, j, k] = rounded_add(s.rounding, s.ρχ[i, j, k], ρχ′, i, j, k, offset_rounding_key(s.key, 2))
        s.momentum.ρw[i, j, k] = rounded_add(s.rounding, s.momentum.ρw[i, j, k], ϕ, i, j, k, offset_rounding_key(s.key, 5))
    end
    return nothing
end

@kernel function _damp_and_recover_horizontal_momentum!(ρu, ρv, ρu′, ρv′, ρθ′, ρθ′ˢ⁻, θᴸ, grid, Δτ, x_damping_scale, y_damping_scale, rounding, key)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρu′ᵈ = ρu′[i, j, k] - x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
        ρv′ᵈ = ρv′[i, j, k] - y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)
        ρu[i, j, k] = rounded_add(rounding, ρu[i, j, k], ρu′ᵈ, i, j, k, offset_rounding_key(key, 3))
        ρv[i, j, k] = rounded_add(rounding, ρv[i, j, k], ρv′ᵈ, i, j, k, offset_rounding_key(key, 4))
    end
end

# Where the sums over the substeps are beside each other (`sums_beside`) and more than one substep has made them, and where
# `can_visit_columns` finds a shape: with three numbers at each level, on grids of up to 105 levels with 227 KiB of local memory.
# (The first stage starts from a state of zeros, and knows it. Residuals of the sums aren't kept here.)
ends_in_one_visit(substepper, model, stage, no_rewind) =
    sums_beside(stage) && stage.Nτ > 1 && no_rewind !== Val(true) && isnothing(recovered_state_residual(model.timestepper)) &&
    fused_divergence_damping(substepper.damping) isa ThermalDivergenceDamping && can_visit_columns(model.grid, 3)

advection_system(substepper, advection) = nothing
function advection_system(substepper, ::AdaptiveImplicitVerticalAdvection)
    (; factors, t) = substepper.implicit_advection_solver
    return (; factors.a, factors.β, factors.identity, t, θᴸ = substepper.linearization_potential_temperature)
end

# The last substep and the end of the stage, from what the substeps before the last one have left
function finish_stage_in_one_visit!(substepper, model, averages, stage, advection, rounding, key, ρχ)
    (; Nτ, Δτ, δτᵐ⁺, δτˢ⁻, Gˢρᵡ) = stage
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)
    ω = FT(substepper.forward_weight)
    Gⁿ = model.timestepper.Gⁿ
    s = after_substeps(Nτ - 1, substepper, stage)
    momentum = map(sum -> latest(sum, Nτ - 1), running_sums(substepper))
    sums = map(sum -> total(sum, Nτ - 1), running_sums(substepper))
    _, dˢ⁻ = implicit_damping_factors(s.damping, ω, grid, FT)
    x_damping_scale, y_damping_scale = horizontal_damping_scales(fused_divergence_damping(s.damping), grid)
    system = advection_system(s, advection)

    # Memory that only the column itself reads: ρ′ and the two predictors, which stay on the chip
    ρθ′ⁿ, ρu′ⁿ, ρv′ⁿ = s.density_perturbation, s.density_predictor, s.density_potential_temperature_predictor

    arguments = (; model.dynamics, Δτ, Δτᵐ = momentum_substep(horizontal_substep_form(model.timestepper), Δτ, Nτ), δτᵐ⁺, δτˢ⁻,
                   inv_Nτ = one(FT) / Nτ, ωˢ⁻ = 1 - substepper.forward_weight, dˢ⁻, x_damping_scale, y_damping_scale, s.sponge,
                   g = convert(FT, model.thermodynamic_constants.gravitational_acceleration),
                   fθ = s.thermodynamic_tendency_factor, fw = s.vertical_momentum_tendency_factor,
                   θᴸ = s.linearization_potential_temperature, Cᴸ = s.linearization_pressure_coefficient,
                   Λᴴ = s.fixed_composition_sensitivity, ρᴸ = s.density_cache, content = s.stage_end_moisture_content,
                   ρ′ = s.density_perturbation, ρw′ = s.momentum_perturbation.w, ρu′ = momentum.u, ρv′ = momentum.v,
                   ρθ′ = s.density_potential_temperature_perturbation, ρθ′ˢ⁻ = s.previous_density_potential_temperature_perturbation,
                   ρθ′ⁿ, ρu′ⁿ, ρv′ⁿ, sums = (; sums..., s.time_averaged_velocities.w), rewind = stored_rewind(s, model),
                   Gρu = Gⁿ.ρu, Gρv = Gⁿ.ρv, Gˢρ = Gⁿ.ρᵈ, Gˢρᵡ, Gˢρw = s.slow_vertical_momentum_tendency,
                   s.vertical_solver.factors.a, s.vertical_solver.factors.β, s.vertical_solver.t, advection_system = system,
                   averages = NamedTuple(averages), model.momentum, ρ = model.dynamics.dry_density, ρχ, rounding, key)

    AtmosphereModels.prepare_cow_write!(averages.w)      # (see `finish_stage_in_one_launch!`)
    visit_columns!(grid, LastSubstep{false}(arguments), Val(3))
    isnothing(system) || visit_columns!(grid, LastSubstep{true}(arguments), Val(3))
    launch!(arch, grid, :xyz, _damp_and_recover_horizontal_momentum!, model.momentum.ρu, model.momentum.ρv, ρu′ⁿ, ρv′ⁿ,
            ρθ′ⁿ, arguments.ρθ′, arguments.θᴸ, grid, Δτ, x_damping_scale, y_damping_scale, rounding, key)

    # Without walls at the sides, only w has faces beyond the cells
    Nx, Ny, Nz = size(grid)
    launch!(arch, grid, velocity_averaging(KernelParameters(1:Nx, 1:Ny, Nz+1:Nz+1), averages, arguments.sums, model.momentum, arguments.ρᴸ, arguments.ρw′,
                                           nothing, nothing, arguments.rewind, grid, model.dynamics, arguments.inv_Nτ, arguments.ωˢ⁻)...)
    fill_horizontal_velocity_halos!(averages)
    return nothing
end
