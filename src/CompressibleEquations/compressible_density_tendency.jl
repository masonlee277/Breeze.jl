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

# Continuity equation ∂t ρ = -∇⋅(ρu): fused into vertical momentum tendency for height-coordinate
# models so the momentum divergence shares the vertical-tendency launch.
AtmosphereModels.vertical_momentum_tendency_launches(model::HeightCompressibleModel, Gρw, w_args) =
    tuple(AtmosphereModels.momentum_tendency_launch(model, Gρw, Val(3), model.velocities.w, :xyz,
                                                    _compute_z_momentum_and_density_tendency!,
                                                    _complete_z_momentum_and_density_tendency!,
                                                    w_args, model.timestepper.Gⁿ.ρᵈ))

# The advecting momentum is the sixth of the arguments that the tendencies of all momenta take (`compute_momentum_tendencies!`). Given
# once more, it would be another pointer to the compiler, which would load the same numbers twice.
@kernel function _compute_z_momentum_and_density_tendency!(Gρw, grid, w_args, Gρ)
    i, j, k = @index(Global, NTuple)
    momentum = w_args[6]
    @inbounds Gρw[i, j, k] = AtmosphereModels.z_momentum_tendency(i, j, k, grid, w_args...)
    @inbounds Gρ[i, j, k]  = - divᶜᶜᶜ(i, j, k, grid, momentum.ρu, momentum.ρv, momentum.ρw)
end

@kernel function _complete_z_momentum_and_density_tendency!(Gρw, grid, w_args, Gρ)
    i, j, k = @index(Global, NTuple)
    momentum = w_args[6]
    @inbounds Gρw[i, j, k] = AtmosphereModels.z_momentum_tendency(i, j, k, grid, w_args..., Gρw[i, j, k])
    @inbounds Gρ[i, j, k]  = - divᶜᶜᶜ(i, j, k, grid, momentum.ρu, momentum.ρv, momentum.ρw)
end

AtmosphereModels.compute_dynamics_tendency!(::HeightCompressibleModel) = nothing
