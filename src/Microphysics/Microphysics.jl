module Microphysics

export
    # Microphysics schemes and utilities
    compute_temperature,
    adjust_thermodynamic_state,
    SaturationAdjustment,
    MixedPhaseEquilibrium,
    WarmPhaseEquilibrium,
    AbstractCondensateFormation,
    ConstantRateCondensateFormation,
    NonEquilibriumCloudFormation,
    BulkMicrophysics,
    FourCategories,
    SaturationSpecificHumidity,
    SaturationSpecificHumidityField,
    DewpointTemperature,
    DewpointTemperatureField,
    DCMIP2016KesslerMicrophysics,
    InstantaneousPrecipitation,
    kessler_terminal_velocity,
    saturation_adjustment_coefficient,
    RelativeHumidity,
    RelativeHumidityField,
    Supersaturation,
    SupersaturationField,
    number_concentration,
    number_concentration_field

using ..AtmosphereModels: AtmosphereModels, moisture_fractions, grid_moisture_fractions,
    materialize_microphysical_fields, update_microphysical_fields!,
    NothingMicrophysicalState, WarmRainState, thermodynamic_state_density,
    specific_prognostic_moisture, total_density, invalid_time_step
using ..TimeSteppers: TimeSteppers

include("saturation_adjustment.jl")
include("bulk_microphysics.jl")
include("microphysics_diagnostics.jl")
include("dcmip2016_kessler.jl")
include("instantaneous_precipitation.jl")

#####
##### Predicted Particle Properties (P3) submodule
#####

include("PredictedParticleProperties/PredictedParticleProperties.jl")
using .PredictedParticleProperties

# Re-export key P3 types
export PredictedParticlePropertiesMicrophysics, P3Microphysics,
       DiagnosticVaporExcess, PrognosticVaporExcess,
       PrognosticLiquidFraction, NoLiquidFraction

const AutonomousMicrophysics = Union{SaturationAdjustment, InstantaneousPrecipitation,
                                     BulkMicrophysics, DCMIP2016KesslerMicrophysics,
                                     PredictedParticlePropertiesMicrophysics}

TimeSteppers.is_autonomous_microphysics(::AutonomousMicrophysics) = true

# Their sources go to the moisture and to their own fields. `BulkMicrophysics` says it only if both of its parts are known to do so
const KnownCloudFormation = Union{SaturationAdjustment, NonEquilibriumCloudFormation}
AtmosphereModels.leaves_thermodynamic_tendency_alone(
    ::Union{SaturationAdjustment, InstantaneousPrecipitation, DCMIP2016KesslerMicrophysics, PredictedParticlePropertiesMicrophysics,
            BulkMicrophysics{<:KnownCloudFormation, <:Union{Nothing, FourCategories}}}) = true
TimeSteppers.uses_stage_timestep(::Union{BulkMicrophysics, PredictedParticlePropertiesMicrophysics}) = true

end # module Microphysics
