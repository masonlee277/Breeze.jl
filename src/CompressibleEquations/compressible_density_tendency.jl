#####
##### Tendencies for CompressibleDynamics
#####

using Oceananigans.Operators: ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, ∂zᶜᶜᶠ

##### Pressure gradient
@inline AtmosphereModels.x_pressure_gradient(i, j, k, grid, d::CompressibleDynamics) = ∂xᶠᶜᶜ(i, j, k, grid, d.pressure)
@inline AtmosphereModels.y_pressure_gradient(i, j, k, grid, d::CompressibleDynamics) = ∂yᶜᶠᶜ(i, j, k, grid, d.pressure)

@inline function AtmosphereModels.z_pressure_gradient(i, j, k, grid, d::CompressibleDynamics)
    ∂z_p = ∂zᶜᶜᶠ(i, j, k, grid, d.pressure)
    ∂z_pᵣ = ∂z_reference_pressureᶜᶜᶠ(i, j, k, grid, d.reference_state)
    return ∂z_p - ∂z_pᵣ
end

# For SplitExplicitTimeDiscretization's explicit pressure-gradient interface,
# zero only the vertical PGF and buoyancy. The horizontal pressure gradient
# remains available to ordinary explicit-tendency paths. Acoustic RK stages
# use `SlowDynamics`, which zeros all momentum PGF components and then
# reinstates the stage-entry horizontal PGF plus linearized perturbation PGF
# inside the acoustic substep loop.
@inline AtmosphereModels.explicit_z_pressure_gradient(i, j, k, grid,
        d::CompressibleDynamics{<:SplitExplicitTimeDiscretization}) = zero(grid)
@inline AtmosphereModels.explicit_buoyancy_forceᶜᶜᶠ(i, j, k, grid,
        d::CompressibleDynamics{<:SplitExplicitTimeDiscretization}, args...) = zero(grid)

@inline ∂z_reference_pressureᶜᶜᶠ(i, j, k, grid, ::Nothing) = false
@inline ∂z_reference_pressureᶜᶜᶠ(i, j, k, grid, ref::ExnerReferenceState) = ∂zᶜᶜᶠ(i, j, k, grid, ref.pressure)

##### Density tendency

const HeightCompressibleModel = AtmosphereModel{<:CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing}}

function AtmosphereModels.launch_all_momentum_tendencies!(model::HeightCompressibleModel, G, args)
    grid = model.grid
    launch!(grid.architecture, grid, :xyz, _compute_momentum_and_density_tendencies!,
            G..., model.timestepper.Gⁿ.ρᵈ, grid, args..., AtmosphereModels.advecting_momentum(model))
    return true
end

@kernel function _compute_momentum_and_density_tendencies!(Gρu, Gρv, Gρw, Gρ, grid, u_args, v_args, w_args, momentum)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Gρu[i, j, k] = AtmosphereModels.x_momentum_tendency(i, j, k, grid, u_args...)
        Gρv[i, j, k] = AtmosphereModels.y_momentum_tendency(i, j, k, grid, v_args...)
        Gρw[i, j, k] = AtmosphereModels.z_momentum_tendency(i, j, k, grid, w_args...)
        Gρ[i, j, k]  = - divᶜᶜᶜ(i, j, k, grid, momentum.ρu, momentum.ρv, momentum.ρw)
    end
end

# Continuity equation ∂t ρ = -∇⋅(ρu): fused into vertical momentum tendency for height-coordinate
# models so the momentum divergence shares the vertical-tendency launch.
function AtmosphereModels.compute_vertical_momentum_tendency!(model::HeightCompressibleModel, Gρw, w_args)
    AtmosphereModels.launch_momentum_tendency!(model, Gρw, Val(3), model.velocities.w, :xyz,
                                               _compute_z_momentum_and_density_tendency!,
                                               _complete_z_momentum_and_density_tendency!,
                                               w_args, model.timestepper.Gⁿ.ρᵈ,
                                               AtmosphereModels.advecting_momentum(model))
    return nothing
end

@kernel function _compute_z_momentum_and_density_tendency!(Gρw, grid, w_args, Gρ, momentum)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρw[i, j, k] = AtmosphereModels.z_momentum_tendency(i, j, k, grid, w_args...)
    @inbounds Gρ[i, j, k]  = - divᶜᶜᶜ(i, j, k, grid, momentum.ρu, momentum.ρv, momentum.ρw)
end

@kernel function _complete_z_momentum_and_density_tendency!(Gρw, grid, w_args, Gρ, momentum)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρw[i, j, k] = AtmosphereModels.z_momentum_tendency(i, j, k, grid, w_args..., Gρw[i, j, k])
    @inbounds Gρ[i, j, k]  = - divᶜᶜᶜ(i, j, k, grid, momentum.ρu, momentum.ρv, momentum.ρw)
end

AtmosphereModels.compute_dynamics_tendency!(::HeightCompressibleModel) = nothing
