using Oceananigans: CenterField, Field
using Oceananigans.Fields: ZeroField
using Oceananigans.Grids: Center
using Oceananigans.Operators: ℑzᵃᵃᶜ

using Breeze.AtmosphereModels: AtmosphereModels as AM
using Breeze.AtmosphereModels: AbstractMicrophysicalState

using Breeze: Microphysics

const P3 = PredictedParticlePropertiesMicrophysics

# Rain and the prognostic ice particles (including their liquid coating) are not
# equilibrating cloud liquid in the saturated displacement used by the closure.
@inline AM.precipitating_mass_fraction(i, j, k, ::P3, μ) =
    @inbounds μ.qʳ[i, j, k] + μ.qⁱ[i, j, k] + μ.qʷⁱ[i, j, k]

@inline function AM.approximate_precipitating_mass_fraction(i, j, k, grid, p3::P3, μ, ρ)
    if AM.behind_wall(i, j, k, grid)
        qᵖ = AM.precipitating_mass_fraction(i, j, k, p3, μ)
        return qᵖ, abs(qᵖ)
    end
    ρqʳ, ρqⁱ, ρqʷⁱ = @inbounds μ.ρqʳ[i, j, k], μ.ρqⁱ[i, j, k], μ.ρqʷⁱ[i, j, k]
    ρ⁻¹ = approximate_inverse(ρ)
    return (ρqʳ + ρqⁱ + ρqʷⁱ) * ρ⁻¹, (abs(ρqʳ) + abs(ρqⁱ) + abs(ρqʷⁱ)) * ρ⁻¹
end

# Liquid (cloud + rain + liquid on ice) and ice, partitioned as in `moisture_fractions`
function AM.liquid_mass_fraction(::P3, model)
    μ = model.microphysical_fields
    return μ.qᶜˡ + μ.qʳ + μ.qʷⁱ
end

AM.ice_mass_fraction(::P3, model) = model.microphysical_fields.qⁱ

#####
##### P3MicrophysicalState
#####

"""
    P3MicrophysicalState{FT} <: AbstractMicrophysicalState{FT}

Microphysical state for P3 (Predicted Particle Properties) microphysics.

Contains the local mixing ratios and number concentrations needed to compute
tendencies for cloud liquid, rain, ice, rime, and predicted liquid fraction.

# Fields
$(TYPEDFIELDS)
"""
struct P3MicrophysicalState{FT} <: AbstractMicrophysicalState{FT}
    "Cloud liquid mixing ratio [kg/kg]"
    qᶜˡ :: FT
    "Cloud number concentration [1/kg]"
    nᶜˡ :: FT
    "Rain mixing ratio [kg/kg]"
    qʳ  :: FT
    "Rain number concentration [1/kg]"
    nʳ  :: FT
    "Ice mixing ratio [kg/kg]"
    qⁱ  :: FT
    "Ice number concentration [1/kg]"
    nⁱ  :: FT
    "Rime mass mixing ratio [kg/kg]"
    qᶠ  :: FT
    "Rime volume [m³/kg]"
    bᶠ  :: FT
    "Liquid water on ice mixing ratio [kg/kg]"
    qʷⁱ :: FT
    "Vapor excess over liquid [kg/kg] (Grabowski & Morrison 2008)"
    δqᵛ⁺ˡ :: FT
    "Unactivated aerosol number concentration [1/kg] (zero when no aerosol prognostic)"
    nᵃ  :: FT
    "Cell-center vertical velocity [m/s]; drives the adiabatic temperature tendency"
    w   :: FT
end

# Aerosol modes specify number per unit mass [kg⁻¹]; multiply by air density
# to initialize the prognostic number density [m⁻³].
@inline AM.initial_aerosol_number(p3::P3) = initial_aerosol_number(p3.aerosol)
@inline initial_aerosol_number(::Nothing) = 0
@inline initial_aerosol_number(aerosol::AerosolActivation) = sum_aerosol_number(aerosol)
@inline AM.initial_aerosol_number_density(p3::P3, ρ) = ρ * AM.initial_aerosol_number(p3)

#####
##### Prognostic field names
#####

# Each optional-field switch must be resolvable to a constant tuple at compile time,
# otherwise the resulting Union return type forces the generic GPU
# `extract_microphysical_prognostics` recursion to allocate.
#
# We therefore dispatch on the *type* of the optional container, so the compiler folds
# the helper down to a static tuple per concrete P3 type. The vapor excess treatment is
# carried by `ProcessRate`'s second type parameter for the same reason.
#
# Every switch here gates allocation as well as transport: the fields a configuration
# does not use are never created (see `materialize_microphysical_fields`), so an
# unguarded read would be a missing-property error rather than a silent zero.

@inline vapor_excess_prognostic_names(::ProcessRate{FT, DiagnosticVaporExcess}) where FT = ()
@inline vapor_excess_prognostic_names(::ProcessRate{FT, PrognosticVaporExcess}) where FT = (:ρδqᵛ⁺ˡ,)

# Droplet number is prognostic iff `p3.aerosol` is a concrete `AerosolActivation`. In the
# prescribed-Nᶜˡ path, `nᶜˡ`
# is the scheme parameter `p3.cloud.number_concentration` at every microphysics call, so
# no rate reads `ρnᶜˡ` or `ρnᵃ`. Advecting them would integrate transport unrelated to the
# number the physics uses, and `materialize_microphysical_fields` does not even allocate
# them in that path.
@inline cloud_prognostic_names(::Nothing) = (:ρqᶜˡ,)
@inline cloud_prognostic_names(::AerosolActivation) = (:ρqᶜˡ, :ρnᶜˡ)

# Carry the aerosol reservoir only with prognostic=true.
@inline aerosol_prognostic_names(::Nothing) = ()
@inline aerosol_prognostic_names(::AerosolActivation{<:Any, false}) = ()
@inline aerosol_prognostic_names(::AerosolActivation{<:Any, true}) = (:ρnᵃ,)

@inline AM.aerosol_field_names(p3::P3) = aerosol_prognostic_names(p3.aerosol)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return prognostic field names for the P3 scheme.

- Cloud mass (always): ρqᶜˡ
- Cloud number (only when `aerosol::AerosolActivation` is set): ρnᶜˡ
- Rain: ρqʳ, ρnʳ
- Ice (always): ρqⁱ, ρnⁱ, ρqᶠ, ρbᶠ, ρqʷⁱ
- Vapor excess over liquid (only when `vapor_excess = PrognosticVaporExcess()`): ρδqᵛ⁺ˡ
- Aerosol (only when `aerosol::AerosolActivation` sets `prognostic`): ρnᵃ
"""
@inline function AM.prognostic_field_names(p3::P3)
    cloud_names = cloud_prognostic_names(p3.aerosol)
    rain_names = (:ρqʳ, :ρnʳ)
    ice_names = (:ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ)
    vapor_excess_names = vapor_excess_prognostic_names(p3.process_rates)
    aero_names = AM.aerosol_field_names(p3)

    return tuple(cloud_names..., rain_names..., ice_names...,
                 vapor_excess_names..., aero_names...)
end

# True condensate partial densities that contribute to total air mass. Number moments,
# supersaturation, and aerosol are not masses. Rime mass is already contained in total
# ice mass, so including ρqᶠ would count it twice; ρbᶠ is an ice property.
@inline AM.condensate_field_names(::P3) = (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ)

#####
##### Negative moisture correction
#####
#
# The advection operator is not positive-definite, so any of P3's prognostic
# densities can come back negative from a stage update. Without this repair the
# negative values persist: the process rates clamp what they read at zero, but
# `total_condensate_density` (and through it the total density, buoyancy, and the
# diagnosed thermodynamic state) keeps seeing the raw negative mass.

AM.negative_moisture_correction(p3::P3) = p3.negative_moisture_correction

# Species-borrowing chain, ordered so that each species borrows from the next and the
# last borrows from vapor: ρqʷⁱ ← ρqⁱ ← ρqʳ ← ρqᶜˡ ← ρqᵛ. A negative liquid-on-ice
# deficit is covered by the ice mass that carries it (implied refreezing), negative ice
# by rain (implied freezing), and the warm-phase tail matches the 1- and 2-moment
# schemes. Rime mass and volume are *components* of the ice state rather than
# independent water reservoirs, so they are repaired by clamping instead of borrowing.
#
# Borrowing searches the whole lighter-species tail, so an empty immediate donor does
# not prevent a deficit from reaching available water farther down the chain.
@inline AM.correction_moisture_fields(::P3, μ) = (μ.ρqʷⁱ, μ.ρqⁱ, μ.ρqʳ, μ.ρqᶜˡ)

# Fields that must vanish with the mass they describe. Ice number, rime mass, and rime
# volume are all properties of the ice population, so zeroing them when `ρqⁱ` is gone
# destroys no water. Liquid on ice is deliberately not paired with `ρqⁱ`: it is real
# water, and the whole-particle clip in `p3_phase2_rates` (Fˡ > 0.99) already sheds it
# to rain when the dry ice mass is gone.
@inline AM.correction_number_mass_pairs(p3::P3, μ) =
    (cloud_number_correction_pairs(p3.aerosol, μ)...,
     (μ.ρnʳ, μ.ρqʳ), (μ.ρnⁱ, μ.ρqⁱ),
     (μ.ρqᶠ, μ.ρqⁱ), (μ.ρbᶠ, μ.ρqⁱ))

# Fields clamped to zero rather than borrowed against, because they carry no water:
# the number moments, the rime properties, and the unactivated aerosol count.
# `ρδqᵛ⁺ˡ` is excluded because the vapor excess over liquid may be negative.
@inline AM.correction_number_fields(p3::P3, μ) =
    (cloud_number_correction_fields(p3.aerosol, μ)...,
     μ.ρnʳ, μ.ρnⁱ, μ.ρqᶠ, μ.ρbᶠ,
     aerosol_correction_fields(p3.aerosol, μ)...)

# Same compile-time switch as `prognostic_field_names`: dispatch on the *type* of the
# aerosol container so each tuple folds to a constant. The prescribed-Nᶜˡ path has no
# `ρnᶜˡ`/`ρnᵃ` fields at all, so there is nothing to repair.
@inline cloud_number_correction_pairs(::Nothing, μ) = ()
@inline cloud_number_correction_pairs(::AerosolActivation, μ) = tuple((μ.ρnᶜˡ, μ.ρqᶜˡ))

@inline cloud_number_correction_fields(::Nothing, μ) = ()
@inline cloud_number_correction_fields(::AerosolActivation, μ) = tuple(μ.ρnᶜˡ)

@inline aerosol_correction_fields(::Nothing, μ) = ()
@inline aerosol_correction_fields(::AerosolActivation{<:Any, false}, μ) = ()
@inline aerosol_correction_fields(::AerosolActivation{<:Any, true}, μ) = (μ.ρnᵃ,)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Effective cloud droplet number concentration [kg⁻¹] seen by P3's process rates.

In the prescribed-Nᶜˡ path (`p3.aerosol === nothing`), the droplet number is always
`p3.cloud.number_concentration` at every microphysics call, so this helper returns
that prescribed value divided by `ρ` and ignores its `ρnᶜˡ` argument. Droplet number is
not a state variable in that configuration: `prognostic_field_names` omits `ρnᶜˡ` and
`materialize_microphysical_fields` does not allocate it.

In the prognostic path (aerosol activation enabled), it returns the advected
per-mass number `μ.ρnᶜˡ / ρ` as usual.
"""
@inline effective_cloud_droplet_number(p3::P3, ρnᶜˡ, ρ) =
    isnothing(p3.aerosol) ? p3.cloud.number_concentration / ρ : ρnᶜˡ / ρ

#####
##### Moisture prognostic name
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

P3 is a non-equilibrium scheme: vapor (`qᵛ`) is the prognostic moisture variable.
"""
AM.moisture_prognostic_name(::P3) = :ρqᵛ

#####
##### Materialize microphysical fields
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Create prognostic and diagnostic fields for P3 microphysics.

The P3 scheme requires the following fields on `grid`:

**Prognostic (density-weighted):**
- `ρqᶜˡ`: Cloud liquid mass density
- `ρqʳ`, `ρnʳ`: Rain mass and number densities
- `ρqⁱ`, `ρnⁱ`: Ice mass and number densities
- `ρqᶠ`, `ρbᶠ`: Rime mass and volume densities
- `ρqʷⁱ`: Liquid water on ice mass density
- `ρnᶜˡ`: Cloud number density, allocated only when `p3.aerosol isa AerosolActivation`.
- `ρnᵃ`: Unactivated aerosol number density, allocated with `AerosolActivation(...; prognostic=true)`.
- `ρδqᵛ⁺ˡ`: Vapor excess over liquid, allocated with `vapor_excess = PrognosticVaporExcess()`.

**Specific diagnostics** (rewritten by `update_microphysical_auxiliaries!`):
- `qᵛ`: Vapor specific humidity (mirrors the prognostic vapor field)
- `qᶜˡ`, `qʳ`, `nʳ`, `qⁱ`, `nⁱ`, `qᶠ`, `bᶠ`, `qʷⁱ`: specific counterparts of the
  density-weighted prognostics
- `nᶜˡ`, `nᵃ`, `δqᵛ⁺ˡ`: specific counterparts of the optional prognostics, each
  allocated alongside its own prognostic

**Surface temperature** (`surface_temperature`): one value per column for
Hallett–Mossop splintering, refreshed by `compute_p3_surface_temperature!` before
each stage's microphysical tendencies.

**Sedimentation velocities** (`wᶜˡ`, `wʳ`, `wⁿʳ`, `wⁱ`, `wⁿⁱ`, and `wⁿᶜˡ` when `p3.aerosol isa AerosolActivation`):
z-Face fields, because the scalar flux divergence consumes them as advecting velocities at
(Center, Center, Face). The surface face carries the precipitation flux out of the domain
unless `precipitation_boundary_condition = ImpenetrableBoundaryCondition()`; the top face
is held at zero so nothing sediments in from above the model top.
"""
function AM.materialize_microphysical_fields(p3::P3, grid, bcs)
    tier_b = AM.tier_b_field_layout()
    use_vmm = AM.vmm_sel48_enabled()

    # Prognostic microphysical densities (Selective Tier-B+ layout and Sel-48 VMM eligible)
    prognostics = AM.with_gpu_field_layout(tier_b; compressed = use_vmm) do
        (; ρqᶜˡ = CenterField(grid),  # Cloud liquid
           ρqʳ  = CenterField(grid),  # Rain mass
           ρnʳ  = CenterField(grid),  # Rain number
           ρqⁱ  = CenterField(grid),  # Ice mass
           ρnⁱ  = CenterField(grid),  # Ice number
           ρqᶠ  = CenterField(grid),  # Rime mass
           ρbᶠ  = CenterField(grid),  # Rime volume
           ρqʷⁱ = CenterField(grid))  # Liquid on ice
    end

    # Diagnostic mixing ratios / number concentrations (keep default layout; Sel-48 VMM eligible)
    diagnostics = AM.with_gpu_field_layout(:default; compressed = use_vmm) do
        (; qᶜˡ = CenterField(grid),  # Cloud liquid specific humidity [kg/kg]
           qʳ  = CenterField(grid),  # Rain specific humidity [kg/kg]
           nʳ  = CenterField(grid),  # Rain number concentration [kg⁻¹]
           qⁱ  = CenterField(grid),  # Ice specific humidity [kg/kg]
           nⁱ  = CenterField(grid),  # Ice number concentration [kg⁻¹]
           qᶠ  = CenterField(grid),  # Rime mass mixing ratio [kg/kg]
           bᶠ  = CenterField(grid),  # Rime volume [m³/kg]
           qʷⁱ = CenterField(grid))  # Liquid water on ice [kg/kg]
    end

    # Diagnostic field for vapor
    qᵛ = CenterField(grid)

    # Sedimentation velocity fields (Selective Tier-B+ layout and Sel-48 VMM eligible)
    fall_speeds = AM.with_gpu_field_layout(tier_b; compressed = use_vmm) do
        (; wᶜˡ = AM.sedimentation_velocity_field(grid),  # Cloud mass-weighted terminal velocity
           wʳ  = AM.sedimentation_velocity_field(grid),  # Rain mass-weighted terminal velocity
           wⁿʳ = AM.sedimentation_velocity_field(grid),  # Rain number-weighted terminal velocity
           wⁱ  = AM.sedimentation_velocity_field(grid),  # Ice mass-weighted terminal velocity
           wⁿⁱ = AM.sedimentation_velocity_field(grid))  # Ice number-weighted terminal velocity
    end

    # Hallett–Mossop uses the temperature at the lowest active atmospheric cell.
    # Store one value per column rather than assuming that local k=1 is active.
    surface_temperature = Field{Center, Center, Nothing}(grid)

    fields = merge(prognostics, diagnostics, (; qᵛ), fall_speeds, (; surface_temperature))

    return merge(fields,
                 cloud_number_fields(p3.aerosol, grid),
                 aerosol_fields(p3.aerosol, grid),
                 vapor_excess_fields(p3.process_rates, grid),
                 p3_ice_dispatch_workspace(p3, grid),
                 p3_sedimentation_workspace(p3, grid))
end

const P3_WARP_SIZE = 32
const P3_MAXIMUM_WARPS_X = 1024  # 10 bits: x_warp ∈ 0:1023
const P3_MAXIMUM_COMPACT_Y = 2048 # 11 bits: j - 1 ∈ 0:2047
const P3_MAXIMUM_COMPACT_Z = 2048 # 11 bits: k - 1 ∈ 0:2047

function p3_supports_warp_compaction(grid)
    arch = child_architecture(grid.architecture)
    supports_warp_compaction(arch) || return false
    isregional(grid) && return false
    isnothing(get_active_cells_map(grid, Val(:xyz))) || return false
    Utils.worksize(grid) == size(grid) || return false
    Nx, Ny, Nz = size(grid)
    warps_x = cld(Nx, P3_WARP_SIZE)
    return Nx >= P3_WARP_SIZE &&
           warps_x <= P3_MAXIMUM_WARPS_X &&
           Ny <= P3_MAXIMUM_COMPACT_Y &&
           Nz <= P3_MAXIMUM_COMPACT_Z &&
           Int64(warps_x) * Int64(Ny) * Int64(Nz) <= typemax(Int32)
end

function p3_supports_sparse_warp_mask(grid)
    arch = child_architecture(grid.architecture)
    arch isa ReactantState && return false
    supports_warp_compaction(arch) && (grid.Nx % P3_WARP_SIZE != 0 || grid.Ny < 4) && return false
    isregional(grid) && return false
    isnothing(get_active_cells_map(grid, Val(:xyz))) || return false
    Utils.worksize(grid) == size(grid) || return false
    return true
end

function p3_ice_dispatch_workspace(p3::P3, grid)
    p3.process_rates isa ProcessRate{<:Any, DiagnosticVaporExcess} || return (;)
    mode = p3_ice_dispatch_mode()
    if mode === :compacted && p3_supports_warp_compaction(grid)
        Nx, Ny, Nz = size(grid)
        maximum_warps = cld(Nx, P3_WARP_SIZE) * Ny * Nz
        ArrayType = array_type(child_architecture(grid.architecture))
        ice_active_warps = ArrayType{Tuple{UInt32, UInt32}}(undef, maximum_warps)
        ice_active_count = fill!(ArrayType{Int32}(undef, 1), Int32(0))
        return (; ice_active_warps, ice_active_count)
    elseif mode === :sparse_warp && p3_supports_sparse_warp_mask(grid)
        return (; ice_warp_mask = AM.allocate_warp_mask(grid.architecture, grid))
    end
    return (;)
end

# What the diagnosis stores where there is no condensate: a ratio of 0, and a fall speed of -0, because it stores `-𝕎`
const NO_CONDENSATE = (; qᶜˡ = 0, qʳ = 0, nʳ = 0, qⁱ = 0, nⁱ = 0, qᶠ = 0, bᶠ = 0, qʷⁱ = 0,
                         wᶜˡ = -0.0, wʳ = -0.0, wⁿʳ = -0.0, wⁱ = -0.0, wⁿⁱ = -0.0)

# What the diagnosis leaves behind for each line of 32 cells, in one word for each question: which of its fields hold nothing there
# (F141), and how fast something falls there at most (F144, F210). Without them a mask says in which warps something falls
function p3_sedimentation_workspace(p3::P3, grid)
    p3_supports_sparse_warp_mask(grid) || return (;)
    arch = grid.architecture
    keeps_book = switched_on("F141") && supports_empty_lines(arch, grid)
    bounds_falls = (switched_on("F144") || switched_on("F210")) && sparse_warp_sedimentation() && supports_warp_maximum(child_architecture(arch))
    number = keeps_book + bounds_falls
    words = number > 0 ? LineWords{number}(arch, grid; levels_above = AM.goes_up_by_words() ? 6 : 1) : nothing

    empty_lines = keeps_book ? (; empty_lines = EmptyLines(words, Val(1), NO_CONDENSATE)) : (;)
    sparse_warp_sedimentation() || return empty_lines
    sedimentation_active_warps = bounds_falls ? AM.FastestFalls{3, number}(words) : AM.allocate_warp_mask(arch, grid)
    return (; sedimentation_active_warps, empty_lines...)
end

@inline AM.microphysical_model_fields(::P3, μ) =
    Base.structdiff(μ, NamedTuple{(:ice_active_warps, :ice_active_count, :ice_warp_mask, :sedimentation_active_warps, :empty_lines)})

# The closure reads vapor, rain, ice and the water on it. Of these only vapor is here, and `F187v` in the environment variable
# `AEOLUS_INFRA_DISABLE` takes it out. With `F200` it reads the other three on a hundredth of its levels only, and `F217` beside that
# in `AEOLUS_INFRA_ENABLE` brings them here, too
function AM.smooth_ratios(::P3, μ)
    names = Utils.switched_off("F187v") ? (:qᶜˡ, :nʳ, :nⁱ, :qᶠ, :bᶠ) : (:qᵛ, :qᶜˡ, :nʳ, :nⁱ, :qᶠ, :bᶠ)
    names = Utils.switched_on("F200") && Utils.switched_on("F217") ? (names..., :qʳ, :qⁱ, :qʷⁱ) : names
    return values(μ[filter(in(keys(μ)), names)])
end

@inline AM.lines_without_condensate(::P3, μ) = get(μ, :empty_lines, nothing)

AM.fall_speeds(::P3, μ) = (μ.wᶜˡ, μ.wʳ, μ.wⁱ, μ.wⁿʳ, μ.wⁿⁱ)
@inline AM.sedimentation_active_warps(::P3, μ) = get(μ, :sedimentation_active_warps, nothing)
@inline AM.should_flush_p3_subfloor(::P3) = p3_floor_flush()

@inline flush_cloud_number!(μ, ::Nothing, i, j, k, zero_density) = nothing
@inline flush_cloud_number!(μ, ::AerosolActivation, i, j, k, zero_density) = (@inbounds μ.ρnᶜˡ[i, j, k] = zero_density; nothing)

# Water that is too little to matter, left where terms nearly cancel. The fluxes carry it on by a cell per stage, and every kernel
# that asks for zeros finds it. In units of each field, so for the numbers and the volume of rime, too
const LARGEST_LEFTOVER = 1.6e-22

@inline clear_leftovers!(::Tuple{}, i, j, k) = nothing
@inline function clear_leftovers!(fields::Tuple, i, j, k)
    x = @inbounds first(fields)[i, j, k]
    leftover = (abs(x) <= convert(typeof(x), LARGEST_LEFTOVER)) & (x !== zero(x))
    leftover && (@inbounds first(fields)[i, j, k] = zero(x))
    return clear_leftovers!(Base.tail(fields), i, j, k)
end

# Changes bits: compare with the reference `b2z`, not with `b2x`. Off unless `F136` is in the environment variable
# `AEOLUS_INFRA_ENABLE` when Julia starts
clears_leftovers() = false

@inline water_fields(μ) = (μ.ρqᶜˡ, μ.ρqʳ, μ.ρnʳ, μ.ρqⁱ, μ.ρnⁱ, μ.ρqᶠ, μ.ρbᶠ, μ.ρqʷⁱ)

@inline function AM.flush_p3_subfloor!(i, j, k, p3::P3, μ, ρqᵛ, ρ, ::Val{true})
    zero_density = zero(ρ)
    threshold = ρ * convert(typeof(ρ), p3.minimum_mass_mixing_ratio)
    @inbounds begin
        cloud_mass = μ.ρqᶜˡ[i, j, k]
        flush_cloud = (cloud_mass > zero_density) & (cloud_mass < threshold)
        rain_mass = μ.ρqʳ[i, j, k]
        flush_rain = (rain_mass > zero_density) & (rain_mass < threshold)
        ice_mass = μ.ρqⁱ[i, j, k] + μ.ρqʷⁱ[i, j, k]
        flush_ice = (ice_mass > zero_density) & (ice_mass < threshold)
        flushed_mass = ifelse(flush_cloud, cloud_mass, zero_density) +
                       ifelse(flush_rain,  rain_mass,  zero_density) +
                       ifelse(flush_ice,   ice_mass,   zero_density)
        flushed_mass > zero_density && (ρqᵛ[i, j, k] += flushed_mass)
        if flush_cloud
            μ.ρqᶜˡ[i, j, k] = zero_density
            flush_cloud_number!(μ, p3.aerosol, i, j, k, zero_density)
        end
        if flush_rain
            μ.ρqʳ[i, j, k] = zero_density
            μ.ρnʳ[i, j, k] = zero_density
        end
        if flush_ice
            μ.ρqⁱ[i, j, k]  = zero_density
            μ.ρqʷⁱ[i, j, k] = zero_density
            μ.ρnⁱ[i, j, k]  = zero_density
            μ.ρqᶠ[i, j, k]  = zero_density
            μ.ρbᶠ[i, j, k]  = zero_density
        end
    end
    clears_leftovers() && clear_leftovers!(water_fields(μ), i, j, k)      # after the masses, which clear their numbers and the rime with them
    return nothing
end

# Type dispatch fixes the optional field set at compile time for GPU kernels.
@inline cloud_number_fields(::Nothing, grid) = (;)

function cloud_number_fields(::AerosolActivation, grid)
    tier_b = AM.tier_b_field_layout()
    use_vmm = AM.vmm_sel48_enabled()
    ρnᶜˡ, wⁿᶜˡ = AM.with_gpu_field_layout(tier_b; compressed = use_vmm) do
        CenterField(grid), AM.sedimentation_velocity_field(grid)
    end
    nᶜˡ = AM.with_gpu_field_layout(:default; compressed = use_vmm) do
        CenterField(grid)
    end
    return (; ρnᶜˡ, nᶜˡ, wⁿᶜˡ)
end

@inline aerosol_fields(::Nothing, grid) = (;)
@inline aerosol_fields(::AerosolActivation{<:Any, false}, grid) = (;)

function aerosol_fields(::AerosolActivation{<:Any, true}, grid)
    tier_b = AM.tier_b_field_layout()
    use_vmm = AM.vmm_sel48_enabled()
    ρnᵃ = AM.with_gpu_field_layout(tier_b; compressed = use_vmm) do
        CenterField(grid)
    end
    nᵃ = AM.with_gpu_field_layout(:default; compressed = use_vmm) do
        CenterField(grid)
    end
    return (; ρnᵃ, nᵃ)
end

# Prognostic vapor excess, off by default. With the switch off every rate that
# would touch `δqᵛ⁺ˡ` is gated to zero, so the prognostic carries no information.
@inline vapor_excess_fields(::ProcessRate{FT, DiagnosticVaporExcess}, grid) where FT = (;)

function vapor_excess_fields(::ProcessRate{FT, PrognosticVaporExcess}, grid) where FT
    tier_b = AM.tier_b_field_layout()
    use_vmm = AM.vmm_sel48_enabled()
    ρδqᵛ⁺ˡ = AM.with_gpu_field_layout(tier_b; compressed = use_vmm) do
        CenterField(grid)
    end
    δqᵛ⁺ˡ = AM.with_gpu_field_layout(:default; compressed = use_vmm) do
        CenterField(grid)
    end
    return (; ρδqᵛ⁺ˡ, δqᵛ⁺ˡ)
end

#####
##### Gridless MicrophysicalState construction
#####
#
# P3 is a non-equilibrium scheme: all condensate comes from prognostic fields μ.

# Compile-time NamedTuple field lookup with a default — used so that the gridless
# `microphysical_state` path works whether or not `μ` carries the optional
# `ρnᶜˡ`/`ρnᵃ` (prognostic aerosol) and `ρδqᵛ⁺ˡ` (vapor excess over liquid) fields.
@generated function get_or_default(μ::NamedTuple{names}, ::Val{key}, default) where {names, key}
    return key in names ? :(μ.$key) : :(default)
end

@inline vertical_velocity(velocities, FT) = FT(velocities.w)

# Interpolate a face-located w field to a cell center.
# All call sites pass face fields (or ZeroField placeholders); no scalar fallback needed.
@inline interpolate_w_to_center(grid, i, j, k, w_field, FT) = FT(ℑzᵃᵃᶜ(i, j, k, grid, w_field))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build a [`P3MicrophysicalState`](@ref) from density-weighted prognostic variables.

P3 is a non-equilibrium scheme, so all cloud and precipitation variables come
from the prognostic fields `μ`, not from the thermodynamic state `𝒰`.
"""
@inline function AM.microphysical_state(p3::P3, ρ, μ, 𝒰, velocities)
    qᶜˡ = μ.ρqᶜˡ / ρ
    # ρnᶜˡ is absent unless the aerosol-activation path is enabled; the prescribed-Nᶜˡ
    # branch of `effective_cloud_droplet_number` ignores the value it is handed.
    nᶜˡ = effective_cloud_droplet_number(p3, get_or_default(μ, Val(:ρnᶜˡ), 0 * ρ), ρ)
    qʳ  = μ.ρqʳ / ρ
    nʳ  = μ.ρnʳ / ρ
    qⁱ  = μ.ρqⁱ / ρ
    nⁱ  = μ.ρnⁱ / ρ
    FT = typeof(ρ)
    qʷⁱ = μ.ρqʷⁱ / ρ
    rime_state = consistent_rime_state(p3, qⁱ, μ.ρqᶠ / ρ, μ.ρbᶠ / ρ)
    qᶠ  = rime_state.qᶠ
    bᶠ  = rime_state.bᶠ
    # ρδqᵛ⁺ˡ is absent unless prognostic vapor excess is enabled; default to 0.
    δqᵛ⁺ˡ = get_or_default(μ, Val(:ρδqᵛ⁺ˡ), 0 * ρ) / ρ
    # ρnᵃ is absent unless the reservoir is prognostic; default to 0.
    nᵃ = get_or_default(μ, Val(:ρnᵃ), 0 * ρ) / ρ
    return P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, δqᵛ⁺ˡ, nᵃ,
                                vertical_velocity(velocities, FT))
end

# Disambiguation for P3 with Nothing or empty microphysical fields
@inline AM.microphysical_state(::P3, ρ, ::Nothing, 𝒰, velocities) = AM.NothingMicrophysicalState(typeof(ρ))
@inline AM.microphysical_state(::P3, ρ, ::NamedTuple{(), Tuple{}}, 𝒰, velocities) = AM.NothingMicrophysicalState(typeof(ρ))

# Write the consistent rime state back to parcel prognostics after each parcel substep.
# The grid path does not: there, the projection is applied only where the state is read
# (see `AM.update_microphysical_fields!`), because writing it back would overwrite the
# prognostics between the stages of a multistage time step.
@inline function AM.postprocess_microphysical_prognostics(p3::P3, μ::NamedTuple, ρ)
    qⁱ = μ.ρqⁱ / ρ
    qᶠ = μ.ρqᶠ / ρ
    bᶠ = μ.ρbᶠ / ρ
    rime_state = consistent_rime_state(p3, qⁱ, qᶠ, bᶠ)
    return merge(μ, (; ρqᶠ = ρ * rime_state.qᶠ,
                     ρbᶠ = ρ * rime_state.bᶠ))
end

# Droplet number and unactivated aerosol on the grid. Dispatch on the *type* of
# `p3.aerosol` rather than indexing behind a runtime branch, because in the prescribed-Nᶜˡ
# path the `ρnᶜˡ`/`ρnᵃ` fields do not exist at all.
@inline grid_cloud_droplet_number(p3::P3, ::Nothing, μ, i, j, k, ρ) =
    p3.cloud.number_concentration / ρ
@inline grid_cloud_droplet_number(p3::P3, ::AerosolActivation, μ, i, j, k, ρ) =
    @inbounds μ.ρnᶜˡ[i, j, k] / ρ

@inline grid_aerosol_number(::Nothing, μ, i, j, k, ρ) = 0 * ρ
@inline grid_aerosol_number(::AerosolActivation{<:Any, false}, μ, i, j, k, ρ) = 0 * ρ

@inline grid_aerosol_number(::AerosolActivation{<:Any, true}, μ, i, j, k, ρ) = @inbounds μ.ρnᵃ[i, j, k] / ρ

# Same for the optional vapor-excess prognostic: absent with prediction
# disabled, where it collapses to zero anyway.
@inline grid_vapor_excess(::ProcessRate{FT, DiagnosticVaporExcess}, μ, i, j, k, ρ) where FT = 0 * ρ
@inline grid_vapor_excess(::ProcessRate{FT, PrognosticVaporExcess}, μ, i, j, k, ρ) where FT =
    @inbounds μ.ρδqᵛ⁺ˡ[i, j, k] / ρ

@inline function AM.grid_microphysical_state(i, j, k, grid, p3::P3, μ, ρ, 𝒰, velocities)
    nᶜˡ = grid_cloud_droplet_number(p3, p3.aerosol, μ, i, j, k, ρ)
    FT = typeof(ρ)
    @inbounds begin
        qᶜˡ = μ.ρqᶜˡ[i, j, k] / ρ
        qʳ  = μ.ρqʳ[i, j, k] / ρ
        nʳ  = μ.ρnʳ[i, j, k] / ρ
        nⁱ  = μ.ρnⁱ[i, j, k] / ρ
    end
    if p3 isa WarmOnlyP3
        qⁱ = qʷⁱ = qᶠ = bᶠ = zero(FT)
    else
        @inbounds begin
            qⁱ  = μ.ρqⁱ[i, j, k] / ρ
            qʷⁱ = μ.ρqʷⁱ[i, j, k] / ρ
            ρqᶠ = μ.ρqᶠ[i, j, k]
            ρbᶠ = μ.ρbᶠ[i, j, k]
        end
        rime_state = consistent_rime_state(p3, qⁱ, ρqᶠ / ρ, ρbᶠ / ρ)
        qᶠ = rime_state.qᶠ
        bᶠ = rime_state.bᶠ
    end
    δqᵛ⁺ˡ = grid_vapor_excess(p3.process_rates, μ, i, j, k, ρ)
    nᵃ   = grid_aerosol_number(p3.aerosol, μ, i, j, k, ρ)
    w = interpolate_w_to_center(grid, i, j, k, velocities.w, FT)
    return P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, δqᵛ⁺ˡ, nᵃ, w)
end

# Bounded ice moments plus the diagnostic Table-1 quantities read at the same bracket
# (λ-limiter bounds per unit mass and bulk mean ice density).
struct P3IceMoments{FT}
    qⁱ_total :: FT
    nⁱ_diagnostic :: FT
    nⁱ :: FT
    nⁱ_minimum_per_mass :: FT
    nⁱ_maximum_per_mass :: FT
    ρ_mean :: FT
end

struct P3IceMomentBounds{FT}
    qⁱ_total :: FT
    nⁱ_diagnostic :: FT
    nⁱ :: FT
    ρ_mean :: FT
end

@inline function lookup_diagnostic_ice_tables(packed::P3PackedIceTables, ice, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ, floors)
    m_mean = mean_total_ice_mass(qⁱ_total, zero(qⁱ_total), nⁱ, floors)
    prep = ice_table_bracket(packed.diagnostic, m_mean, Fᶠ, Fˡ, ρᶠ, floors)
    nⁱ_max_per_mass, nⁱ_min_per_mass, ρ_mean, _ = packed.diagnostic(prep)
    return nⁱ_min_per_mass, nⁱ_max_per_mass, ρ_mean
end

@inline function lookup_diagnostic_ice_tables(::Nothing, ice, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ, floors)
    limiter = ice.lambda_limiter
    prep = diagnostic_ice_bracket(limiter, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ, floors)
    nⁱ_min_per_mass = minimum_ice_number_per_mass(limiter, prep, qⁱ_total)
    nⁱ_max_per_mass = maximum_ice_number_per_mass(limiter, prep, qⁱ_total)
    ρ_mean = isnothing(ice.bulk.mean_density) ? zero(qⁱ_total) : ice_mean_density(ice.bulk, prep)
    return nⁱ_min_per_mass, nⁱ_max_per_mass, ρ_mean
end

@inline function p3_ice_moments(p3::P3, ρ, qⁱ_raw, nⁱ_raw, Fᶠ, Fˡ, ρᶠ)
    FT = typeof(ρ)
    floors = p3.process_rates.floors
    mass_scale = FT(floors.mass_scale)
    has_ice_mass = qⁱ_raw > mass_scale
    qⁱ_total = max(qⁱ_raw, mass_scale)
    nⁱ_global = min(max(0, nⁱ_raw),
                    p3.process_rates.maximum_ice_number_density / ρ)
    nⁱ_diagnostic = max(nⁱ_global, p3.minimum_number_mixing_ratio)
    nⁱ_min_per_mass, nⁱ_max_per_mass, ρ_mean =
        lookup_diagnostic_ice_tables(p3.ice.packed, p3.ice, qⁱ_total, nⁱ_diagnostic, Fᶠ, Fˡ, ρᶠ, floors)
    nⁱ_min = nⁱ_min_per_mass * qⁱ_total
    nⁱ_max = ifelse(isfinite(nⁱ_max_per_mass), nⁱ_max_per_mass * qⁱ_total, oftype(qⁱ_total, Inf))
    nⁱ = ifelse(has_ice_mass, clamp(nⁱ_diagnostic, nⁱ_min, nⁱ_max), zero(FT))
    return P3IceMoments{FT}(qⁱ_total, nⁱ_diagnostic, nⁱ, nⁱ_min_per_mass, nⁱ_max_per_mass, ρ_mean)
end

@inline function p3_ice_moment_bounds(p3::P3, ρ, qⁱ_raw, nⁱ_raw, Fᶠ, Fˡ, ρᶠ)
    FT = typeof(ρ)
    moments = p3_ice_moments(p3, ρ, qⁱ_raw, nⁱ_raw, Fᶠ, Fˡ, ρᶠ)
    return P3IceMomentBounds{FT}(moments.qⁱ_total, moments.nⁱ_diagnostic,
                                 moments.nⁱ, moments.ρ_mean)
end

# The rime state is made consistent where it is read (`consistent_rime_state`, inside
# `grid_microphysical_state`), never written back to the prognostics. Writing it back would
# overwrite the prognostic densities between the stages of a time step, which multistage
# time steppers cannot account for, and would add grid-scale noise wherever it fires.
# Transport stays consistent because the specific rime fields advect the raw prognostics.

# GPU-compatible update_microphysical_fields! for P3.
# Bypasses the generic extract_microphysical_prognostics which uses runtime Symbol
# dispatch that GPU compilers cannot resolve. Instead, directly constructs
# P3MicrophysicalState from @inbounds field access and delegates to
# update_microphysical_auxiliaries!.
@inline function AM.update_microphysical_fields!(μ, i, j, k, grid, p3::P3, ρ, 𝒰, constants,
                                                 sedimentation_mask = nothing)
    @inbounds begin
        # TODO: thread real velocities here once AM.update_microphysical_fields!
        # signature carries them. ℳ.w == 0 is acceptable in this auxiliary path because
        # nothing downstream of it consumes w: the auxiliary writes are copies of the
        # prognostic state, and the fall-speed path reads only the size distributions.
        # `w` enters P3 solely through the adiabatic temperature tendency, which lives
        # in the tendency kernel.
        velocities = (u = ZeroField(), v = ZeroField(), w = ZeroField())
        ℳ = AM.grid_microphysical_state(i, j, k, grid, p3, μ, ρ, 𝒰, velocities)
        AM.update_microphysical_auxiliaries!(μ, i, j, k, grid, p3, ℳ, ρ, 𝒰, constants, sedimentation_mask)
    end
    return nothing
end

#####
##### Update microphysical auxiliary fields
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Update diagnostic microphysical fields after state update.

Writes the specific quantities `qᶜˡ`, `qʳ`, `nʳ`, `qⁱ`, `nⁱ`, `qᶠ`, `bᶠ`, `qʷⁱ`, the
optional number and supersaturation diagnostics, and the z-Face terminal velocities
that sedimentation advects with.

After the moisture refactor, vapor is the prognostic moisture variable.
The diagnostic `qᵛ` field is updated from the thermodynamic state.
"""
# Called from the thermodynamic variables kernel, so every auxiliary field P3 owns is
# established by `update_state!` and carries the same time level as the prognostics it was
# built from. That matters for the terminal velocities in particular: they are diagnostics
# a user can output, and they are also the advecting velocities sedimentation reads, so
# computing them anywhere else would leave them one stage behind the rest of the state.
#
# The process rates are the exception, and legitimately so: they are tendencies, not state.
# `compute_microphysical_tendencies!` evaluates them from the current state with an
# adiabatic-only driver, which also keeps ~1000 lines of P3 process physics out of this
# kernel. The fall-speed path is small by comparison.
@inline function AM.update_microphysical_auxiliaries!(μ, i, j, k, grid, p3::P3, ℳ::P3MicrophysicalState, ρ, 𝒰, constants,
                                                      sedimentation_mask = nothing)
    @inbounds μ.qᵛ[i, j, k]  = 𝒰.moisture_mass_fractions.vapor
    @inbounds μ.qᶜˡ[i, j, k] = ℳ.qᶜˡ
    @inbounds μ.qʳ[i, j, k]  = ℳ.qʳ
    @inbounds μ.nʳ[i, j, k]  = ℳ.nʳ
    @inbounds μ.qⁱ[i, j, k]  = ℳ.qⁱ
    @inbounds μ.nⁱ[i, j, k]  = ℳ.nⁱ
    # The raw prognostic ratios, not the consistent rime state the rates see: these are what
    # transport advects, and they must equal ρqᶠ / ρ and ρbᶠ / ρ.
    @inbounds μ.qᶠ[i, j, k]  = μ.ρqᶠ[i, j, k] / ρ
    @inbounds μ.bᶠ[i, j, k]  = μ.ρbᶠ[i, j, k] / ρ
    @inbounds μ.qʷⁱ[i, j, k] = ℳ.qʷⁱ
    write_cloud_number_diagnostic!(μ, i, j, k, grid, p3.aerosol, ℳ)
    write_aerosol_diagnostic!(μ, i, j, k, grid, p3.aerosol, ℳ)
    write_vapor_excess_diagnostic!(μ, i, j, k, grid, p3.process_rates, ℳ)
    p3_compute_fall_speeds!(μ, i, j, k, grid, p3, ρ, ℳ, 𝒰, constants, sedimentation_mask)

    return nothing
end

# Specific diagnostics must equal ρx / ρ for advection of the prognostic ρx.
@inline write_cloud_number_diagnostic!(μ, i, j, k, grid, ::Nothing, ℳ) = nothing

@inline function write_cloud_number_diagnostic!(μ, i, j, k, grid, ::AerosolActivation, ℳ)
    @inbounds μ.nᶜˡ[i, j, k] = ℳ.nᶜˡ
    return nothing
end

@inline write_aerosol_diagnostic!(μ, i, j, k, grid, ::Nothing, ℳ) = nothing
@inline write_aerosol_diagnostic!(μ, i, j, k, grid, ::AerosolActivation{<:Any, false}, ℳ) = nothing

@inline function write_aerosol_diagnostic!(μ, i, j, k, grid, ::AerosolActivation{<:Any, true}, ℳ)
    @inbounds μ.nᵃ[i, j, k] = ℳ.nᵃ
    return nothing
end

@inline write_vapor_excess_diagnostic!(
    μ, i, j, k, grid, ::ProcessRate{FT, DiagnosticVaporExcess}, ℳ
) where FT = nothing

@inline function write_vapor_excess_diagnostic!(
    μ, i, j, k, grid, ::ProcessRate{FT, PrognosticVaporExcess}, ℳ
) where FT
    @inbounds μ.δqᵛ⁺ˡ[i, j, k] = ℳ.δqᵛ⁺ˡ
    return nothing
end

# GPU-safe property structs (NamedTuples require jl_f_tuple on GPU).
struct P3CoreIceProps{FT}
    qᶠ :: FT
    bᶠ :: FT
    Fᶠ :: FT
    Fˡ :: FT
    ρᶠ :: FT
    qⁱ_total :: FT
    # Number after the global cap, number floor, and λ-limiter in `p3_ice_moments`.
    # `compute_p3_process_rates` reuses it throughout the tabulated process rates.
    nⁱ :: FT
    # Number diagnosed before the lambda limiter; the process payload combines it
    # with mean density to build the volume-equivalent diameter.
    nⁱ_diagnostic :: FT
    nⁱ_minimum_per_mass :: FT
    nⁱ_maximum_per_mass :: FT
    ρ_mean :: FT
end

struct P3FallSpeedProps{FT}
    Fᶠ :: FT
    Fˡ :: FT
    ρᶠ :: FT
    qⁱ_total :: FT
    nⁱ :: FT
    μᶜˡ :: FT
    λᶜˡ :: FT
    ν :: FT
end

struct P3ProcessProps{FT}
    qᶠ :: FT
    bᶠ :: FT
    Fᶠ :: FT
    Fˡ :: FT
    ρᶠ :: FT
    qⁱ_total :: FT
    nⁱ :: FT
    nⁱ_diagnostic :: FT
    nⁱ_minimum_per_mass :: FT  # fewest ice particles per unit ice mass: the lower λ bound [1/kg]
    nⁱ_maximum_per_mass :: FT  # most ice particles per unit ice mass: the upper λ bound [1/kg]
    ρ_mean :: FT
    Nᶜˡ :: FT
    nᶜˡ :: FT
    μᶜˡ :: FT
    λᶜˡ :: FT
    λʳ :: FT
end

# GPU-safe return structs (NamedTuples require jl_f_tuple on GPU). Fall-speed results use
# Breeze's positive-downward 𝕎 convention; `write_p3_fall_speeds!` converts them to the
# signed vertical advection fields `w = -𝕎`.
struct P3FallSpeedResult{FT}
    𝕎ᶜˡ :: FT
    𝕎ⁿᶜˡ :: FT
    𝕎ʳ :: FT
    𝕎ⁿʳ :: FT
    𝕎ⁱ :: FT
    𝕎ⁿⁱ :: FT
end

struct P3TendencyResult{FT}
    tendency_ρqᶜˡ :: FT; tendency_ρnᶜˡ :: FT
    tendency_ρqʳ :: FT; tendency_ρnʳ :: FT
    tendency_ρqⁱ :: FT; tendency_ρnⁱ :: FT
    tendency_ρqᶠ :: FT; tendency_ρbᶠ :: FT
    tendency_ρqʷⁱ :: FT; tendency_ρδqᵛ⁺ˡ :: FT
    tendency_ρqᵛ :: FT; tendency_ρnᵃ :: FT
end

# Terminal velocities must be available before scalar tendency assembly, while
# process rates need the resolved host tendencies assembled during that step.
# Keep both computations scalar and return concrete structs for GPU compilation.
@inline function p3_fall_speed_compute(p3::P3, ρ, ℳ::P3MicrophysicalState,
                                       properties::P3FallSpeedProps, constants)
    Fᶠ = properties.Fᶠ
    ρᶠ = properties.ρᶠ

    # Cloud terminal velocities — cloud mass and number sediment with DSD-integrated
    # Stokes velocities.
    cloud_speeds = cloud_terminal_velocities(p3, ℳ.qᶜˡ, ρ, properties.ν,
                                             properties.μᶜˡ, properties.λᶜˡ, constants)
    𝕎ᶜˡ = cloud_speeds.mass_weighted
    𝕎ⁿᶜˡ = cloud_speeds.number_weighted

    # Rain terminal velocities — fused call shares λ_r, ρ_correction, log10(λ_r)
    # across the two 1D table lookups (mass- and number-weighted).
    rain_speeds = rain_terminal_velocities(p3, ℳ.qʳ, ℳ.nʳ, ρ)
    𝕎ʳ   = rain_speeds.mass_weighted
    𝕎ⁿʳ  = rain_speeds.number_weighted
    # The bounded ice number must be seen consistently by all downstream math —
    # process rates and terminal velocities alike — so use `properties.nⁱ`, which
    # `p3_ice_moments` builds from the raw prognostic by applying the global cap, the
    # number floor, and the λ-limiter clamp, rather than the raw prognostic here.
    # The ice fall-speed lookup is indexed with the total ice mass.
    # `properties.qⁱ_total` includes the liquid coating only when that prognostic
    # mode is active, so a stale restart coating cannot affect the
    # non-liquid-fraction fast branch.
    qⁱ_total = properties.qⁱ_total
    # Fused call: shares m̄, ρ_correction, log(m̄), and the 4D interpolation indices
    # across mass- and number-weighted fall speeds.
    ice_speeds = ice_terminal_velocities(p3, qⁱ_total, properties.nⁱ, Fᶠ, ρᶠ, ρ;
                                         Fˡ = properties.Fˡ)
    𝕎ⁱ, 𝕎ⁿⁱ = ice_speeds.mass_weighted, ice_speeds.number_weighted

    FT = typeof(ρ)
    return P3FallSpeedResult{FT}(𝕎ᶜˡ, 𝕎ⁿᶜˡ, 𝕎ʳ, 𝕎ⁿʳ, 𝕎ⁱ, 𝕎ⁿⁱ)
end

@inline p3_tendency_compute(p3::P3, ρ, ℳ::P3MicrophysicalState, 𝒰,
                            constants, properties::P3ProcessProps,
                            surface_temperature, temperature_tendency, pressure_tendency) =
    p3_tendency_compute(p3, ρ, ℳ, 𝒰, constants, properties,
                        surface_temperature, temperature_tendency, pressure_tendency,
                        nothing)

# `subgrid_statistics` are the statistics of the `condensation` option (`nothing`
# for `GridMeanCondensation`).
@inline function p3_tendency_compute(p3::P3, ρ, ℳ::P3MicrophysicalState, 𝒰,
                                     constants, properties::P3ProcessProps,
                                     surface_temperature, temperature_tendency,
                                     pressure_tendency, subgrid_statistics)
    # Passing `properties` lets compute_p3_process_rates skip the redundant
    # rain_slope_parameter / consistent_rime_state / qⁱ_total / Fˡ recomputation.
    rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                     surface_temperature, temperature_tendency,
                                     pressure_tendency, subgrid_statistics)

    return p3_tendencies(p3, ρ, ℳ, properties, rates)
end

# The tendency of every P3 prognostic from one set of process rates.
@inline function p3_tendencies(p3::P3, ρ, ℳ::P3MicrophysicalState, properties::P3ProcessProps,
                               rates::P3ProcessRates, vapor_excess_tendency = tendency_ρδqᵛ⁺ˡ(rates, ρ, p3.process_rates))
    Fᶠ = properties.Fᶠ
    ρᶠ = properties.ρᶠ

    cloud_mass_tendency = tendency_ρqᶜˡ(rates, ρ)
    # Prescribed-Nᶜˡ path: nc is a scheme parameter (not advected); tendency = 0.
    cloud_number_tendency = isnothing(p3.aerosol) ? zero(typeof(ρ)) :
                            tendency_ρnᶜˡ(rates, ρ, properties.Nᶜˡ, ℳ.qᶜˡ, p3)
    rain_mass_tendency = tendency_ρqʳ(rates, ρ, p3.process_rates)
    rain_number_tendency = tendency_ρnʳ(rates, ρ, p3)
    ice_mass_tendency = tendency_ρqⁱ(rates, ρ)
    ice_number_tendency = tendency_ρnⁱ(rates, ρ)
    rime_mass_tendency = tendency_ρqᶠ(rates, ρ, Fᶠ)
    rime_volume_tendency = tendency_ρbᶠ(rates, ρ, Fᶠ, ρᶠ, ℳ.qⁱ, p3.process_rates)
    coating_mass_tendency = tendency_ρqʷⁱ(rates, ρ, p3.process_rates)
    vapor_mass_tendency = tendency_ρqᵛ(rates, ρ)
    # Aerosol depletion: every activated cloud droplet removes one from ρnᵃ. Zero in the
    # prescribed-Nᶜˡ path, and discarded when the population is fixed rather than prognostic.
    aerosol_number_tendency = tendency_ρnᵃ(rates, ρ)

    FT = typeof(ρ)
    return P3TendencyResult{FT}(cloud_mass_tendency, cloud_number_tendency,
                                rain_mass_tendency, rain_number_tendency,
                                ice_mass_tendency, ice_number_tendency,
                                rime_mass_tendency, rime_volume_tendency,
                                coating_mass_tendency, vapor_excess_tendency,
                                vapor_mass_tendency, aerosol_number_tendency)
end

# Hydrostatic adiabatic temperature and pressure tendencies from the local vertical
# velocity, ∂ₜT = -g w / cᵖᵐ and ∂ₜp = -ρ g w, used as P3's external thermodynamic
# forcing on the gridded and parcel paths alike. This deliberately omits resolved transport,
# turbulent mixing, radiation, and user forcing from the diffusional-growth driver; see
# `_p3_add_tendencies_kernel!`.
@inline function p3_adiabatic_temperature_tendency(ℳ::P3MicrophysicalState, 𝒰, constants)
    cᵖᵐ = mixture_heat_capacity(𝒰.moisture_mass_fractions, constants)
    return -constants.gravitational_acceleration * ℳ.w / cᵖᵐ
end

@inline p3_adiabatic_pressure_tendency(ρ, ℳ::P3MicrophysicalState, constants) =
    -ρ * constants.gravitational_acceleration * ℳ.w

#####
##### Surface precipitation boundary condition
#####
#
# The bottom-face and sign conventions live in `AM.write_sedimentation_velocity!`, shared
# with the CloudMicrophysics-based schemes.

@inline function write_p3_fall_speeds!(μ, i, j, k, p3::P3, result::P3FallSpeedResult)
    bc = p3.precipitation_boundary_condition
    AM.write_sedimentation_velocity!(μ.wᶜˡ, i, j, k, bc, result.𝕎ᶜˡ)
    write_cloud_number_fall_speed!(μ, i, j, k, p3.aerosol, bc, result.𝕎ⁿᶜˡ)
    AM.write_sedimentation_velocity!(μ.wʳ, i, j, k, bc, result.𝕎ʳ)
    AM.write_sedimentation_velocity!(μ.wⁿʳ, i, j, k, bc, result.𝕎ⁿʳ)
    AM.write_sedimentation_velocity!(μ.wⁱ, i, j, k, bc, result.𝕎ⁱ)
    AM.write_sedimentation_velocity!(μ.wⁿⁱ, i, j, k, bc, result.𝕎ⁿⁱ)
    return nothing
end

@inline write_cloud_number_fall_speed!(μ, i, j, k, ::Nothing, bc, 𝕎ⁿᶜˡ) = nothing
@inline write_cloud_number_fall_speed!(μ, i, j, k, ::AerosolActivation, bc, 𝕎ⁿᶜˡ) = AM.write_sedimentation_velocity!(μ.wⁿᶜˡ, i, j, k, bc, 𝕎ⁿᶜˡ)

# `G` is the reduced tuple from `p3_tendency_fields`. The sums land on top of the
# advection, diffusion and forcing the scalar kernels have already written. `relaxations`
# and `rime` are the number relaxations and rime limits (see `p3_driver.jl`), added after
# the process tendency of the field they correct.
#
# Every sum is formed before any is stored. The compiler cannot tell that the tendency
# fields do not alias, so a load that follows a store is issued again; loading first lets
# it reuse the values that the sink fractions, relaxations and rime limits already read.
@inline function add_p3_tendencies!(G, i, j, k, grid, p3::P3, result::P3TendencyResult, relaxations, rime)
    @inbounds begin
        Gρqᶜˡ = G.ρqᶜˡ[i, j, k] + result.tendency_ρqᶜˡ
        Gρqʳ  = G.ρqʳ[i, j, k]  + result.tendency_ρqʳ
        Gρnʳ  = G.ρnʳ[i, j, k]  + result.tendency_ρnʳ + relaxations.rain
        Gρqⁱ  = G.ρqⁱ[i, j, k]  + result.tendency_ρqⁱ
        Gρnⁱ  = G.ρnⁱ[i, j, k]  + result.tendency_ρnⁱ + relaxations.ice
        Gρqᶠ  = G.ρqᶠ[i, j, k]  + result.tendency_ρqᶠ + rime.mass
        Gρbᶠ  = G.ρbᶠ[i, j, k]  + result.tendency_ρbᶠ + rime.volume
        Gρqʷⁱ = G.ρqʷⁱ[i, j, k] + result.tendency_ρqʷⁱ
        Gρqᵛ  = G.ρqᵛ[i, j, k]  + result.tendency_ρqᵛ

        G.ρqᶜˡ[i, j, k] = Gρqᶜˡ
        G.ρqʳ[i, j, k]  = Gρqʳ
        G.ρnʳ[i, j, k]  = Gρnʳ
        G.ρqⁱ[i, j, k]  = Gρqⁱ
        G.ρnⁱ[i, j, k]  = Gρnⁱ
        G.ρqᶠ[i, j, k]  = Gρqᶠ
        G.ρbᶠ[i, j, k]  = Gρbᶠ
        G.ρqʷⁱ[i, j, k] = Gρqʷⁱ
        G.ρqᵛ[i, j, k]  = Gρqᵛ
    end
    add_cloud_number_tendency!(G, i, j, k, grid, p3.aerosol, result, relaxations)
    add_aerosol_tendency!(G, i, j, k, grid, p3.aerosol, result)
    add_vapor_excess_tendency!(G, i, j, k, grid, p3.process_rates, result)
    return nothing
end

@inline function add_p3_tendencies!(G, i, j, k, grid, p3::WarmOnlyP3, result::P3TendencyResult, relaxations, rime)
    @inbounds begin
        Gρqᶜˡ = G.ρqᶜˡ[i, j, k] + result.tendency_ρqᶜˡ
        Gρqʳ  = G.ρqʳ[i, j, k]  + result.tendency_ρqʳ
        Gρnʳ  = G.ρnʳ[i, j, k]  + result.tendency_ρnʳ + relaxations.rain
        Gρnⁱ  = G.ρnⁱ[i, j, k]  + result.tendency_ρnⁱ + relaxations.ice
        Gρqᵛ  = G.ρqᵛ[i, j, k]  + result.tendency_ρqᵛ

        G.ρqᶜˡ[i, j, k] = Gρqᶜˡ
        G.ρqʳ[i, j, k]  = Gρqʳ
        G.ρnʳ[i, j, k]  = Gρnʳ
        G.ρnⁱ[i, j, k]  = Gρnⁱ
        G.ρqᵛ[i, j, k]  = Gρqᵛ
    end
    add_cloud_number_tendency!(G, i, j, k, grid, p3.aerosol, result, relaxations)
    add_aerosol_tendency!(G, i, j, k, grid, p3.aerosol, result)
    return nothing
end

# Match tendency writes to the allocated prognostic fields.
@inline add_cloud_number_tendency!(G, i, j, k, grid, ::Nothing, result, relaxations) = nothing

@inline function add_cloud_number_tendency!(G, i, j, k, grid, ::AerosolActivation, result, relaxations)
    @inbounds G.ρnᶜˡ[i, j, k] = G.ρnᶜˡ[i, j, k] + result.tendency_ρnᶜˡ + relaxations.cloud
    return nothing
end

@inline add_aerosol_tendency!(G, i, j, k, grid, ::Nothing, result) = nothing
@inline add_aerosol_tendency!(G, i, j, k, grid, ::AerosolActivation{<:Any, false}, result) = nothing

@inline function add_aerosol_tendency!(G, i, j, k, grid, ::AerosolActivation{<:Any, true}, result)
    @inbounds G.ρnᵃ[i, j, k] += result.tendency_ρnᵃ
    return nothing
end

@inline add_vapor_excess_tendency!(
    G, i, j, k, grid, ::ProcessRate{FT, DiagnosticVaporExcess}, result
) where FT = nothing

@inline function add_vapor_excess_tendency!(
    G, i, j, k, grid, ::ProcessRate{FT, PrognosticVaporExcess}, result
) where FT
    @inbounds G.ρδqᵛ⁺ˡ[i, j, k] += result.tendency_ρδqᵛ⁺ˡ
    return nothing
end

@inline mark_p3_sedimentation_warps!(::Nothing, i, j, k, grid, p3, result) = nothing

@inline function mark_p3_sedimentation_warps!(falls::AM.FastestFalls, i, j, k, grid, p3, result)
    speeds = (result.𝕎ᶜˡ, result.𝕎ʳ, result.𝕎ⁱ, result.𝕎ⁿʳ, result.𝕎ⁿⁱ)      # as in `fall_speeds`
    at_face(𝕎) = ifelse(k == 1, AM.bottom_sedimentation_velocity(p3.precipitation_boundary_condition, 𝕎), 𝕎)
    AM.store_fastest_falls!(falls, i, j, k, map(at_face, speeds))
    return nothing
end

@inline function mark_p3_sedimentation_warps!(sedimentation_mask, i, j, k, grid, p3, result)
    has_fall_speed = (result.𝕎ᶜˡ != 0) | (result.𝕎ʳ != 0) | (result.𝕎ⁱ != 0)
    open_bottom = AM.bottom_sedimentation_velocity(p3.precipitation_boundary_condition, one(result.𝕎ᶜˡ)) != 0
    active_here = ifelse(k == 1, open_bottom & has_fall_speed, has_fall_speed)
    AM.mark_warp_active!(sedimentation_mask, i, j, k, grid.Nx, grid.Ny, active_here)
    if k > 1
        AM.mark_warp_active!(sedimentation_mask, i, j, k - 1, grid.Nx, grid.Ny, has_fall_speed)
    end
    return nothing
end

# The caller supplies `ℳ` rather than a grid and velocities: `update_microphysical_auxiliaries!`
# has already built the state for this cell, so rebuilding it here would repeat the whole
# `grid_microphysical_state` read for nothing.
@inline function p3_compute_fall_speeds!(μ, i, j, k, grid, p3::P3, ρ, ℳ::P3MicrophysicalState, 𝒰, constants,
                                         sedimentation_mask = nothing)
    FT = typeof(ρ)
    if !(FT <: Base.IEEEFloat)
        properties = p3_fall_speed_properties(p3, ρ, ℳ, 𝒰, constants)
        result = p3_fall_speed_compute(p3, ρ, ℳ, properties, constants)
        return write_p3_fall_speeds!(μ, i, j, k, p3, result)
    end

    𝕎ᶜˡ = ifelse(isnan(ℳ.qᶜˡ), ℳ.qᶜˡ, zero(FT))
    𝕎ⁿᶜˡ = 𝕎ᶜˡ
    if cloud_fall_speed_active(p3, ℳ.qᶜˡ)
        cloud = diagnose_cloud_dsd(p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ρ)
        T = temperature(𝒰, constants)
        P = air_pressure(𝒰, constants, T)
        ν = air_kinematic_viscosity(T, P, constants)
        cloud_speeds = cloud_terminal_velocities(p3, ℳ.qᶜˡ, ρ, ν, cloud.μᶜˡ, cloud.λᶜˡ, constants)
        𝕎ᶜˡ = cloud_speeds.mass_weighted
        𝕎ⁿᶜˡ = cloud_speeds.number_weighted
    end

    𝕎ʳ = ifelse(isnan(ℳ.qʳ), ℳ.qʳ, zero(FT))
    𝕎ⁿʳ = 𝕎ʳ
    if rain_fall_speed_active(p3, ℳ.qʳ)
        rain_speeds = rain_terminal_velocities(p3, ℳ.qʳ, ℳ.nʳ, ρ)
        𝕎ʳ = rain_speeds.mass_weighted
        𝕎ⁿʳ = rain_speeds.number_weighted
    end

    qʷⁱ = active_liquid_on_ice(p3, ℳ.qʷⁱ)
    ice_mass = total_ice_mass(ℳ.qⁱ, qʷⁱ)
    𝕎ⁱ = ifelse(isnan(ice_mass), ice_mass, zero(FT))
    𝕎ⁿⁱ = 𝕎ⁱ
    qⁱ_total = max(ice_mass, FT(p3.process_rates.floors.mass_scale))
    if ice_fall_speed_active(p3, qⁱ_total)
        ice = p3_core_ice_properties(p3, ρ, ℳ)
        ice_speeds = ice_terminal_velocities(p3, ice.qⁱ_total, ice.nⁱ, ice.Fᶠ, ice.ρᶠ, ρ; Fˡ = ice.Fˡ)
        𝕎ⁱ = ice_speeds.mass_weighted
        𝕎ⁿⁱ = ice_speeds.number_weighted
    end

    result = P3FallSpeedResult{FT}(𝕎ᶜˡ, 𝕎ⁿᶜˡ, 𝕎ʳ, 𝕎ⁿʳ, 𝕎ⁱ, 𝕎ⁿⁱ)
    write_p3_fall_speeds!(μ, i, j, k, p3, result)
    mark_p3_sedimentation_warps!(sedimentation_mask, i, j, k, grid, p3, result)
    return nothing
end

#####
##### Moisture fractions (state-based)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute moisture mass fractions from P3 microphysical state.

After the moisture refactor, the first argument `qᵛ` is the prognostic
vapor specific humidity (not total moisture). Returns `MoistureMassFractions`
with vapor, liquid (cloud + rain + liquid on ice), and ice components.
"""
@inline function AM.moisture_fractions(::P3, ℳ::P3MicrophysicalState, qᵛ)
    # Total liquid = cloud + rain + liquid on ice
    qˡ = ℳ.qᶜˡ + ℳ.qʳ + ℳ.qʷⁱ

    # Ice (frozen fraction)
    qⁱ = ℳ.qⁱ

    return MoistureMassFractions(qᵛ, qˡ, qⁱ)
end

# Lightweight marker carrying no lookup tables so moisture fractions read only the four condensate densities.
struct P3MoistureReference end

@inline AM.sedimentation_microphysics(::P3) = P3MoistureReference()
@inline AM.sedimentation_microphysical_fields(::P3, μ) = (; μ.ρqᶜˡ, μ.ρqʳ, μ.ρqⁱ, μ.ρqʷⁱ)

@inline function AM.grid_moisture_fractions(i, j, k, grid, ::Union{P3, P3MoistureReference}, ρ, qᵛ, μ)
    @inbounds begin
        qᶜˡ = μ.ρqᶜˡ[i, j, k] / ρ
        qʳ  = μ.ρqʳ[i, j, k] / ρ
        qʷⁱ = μ.ρqʷⁱ[i, j, k] / ρ
        qⁱ  = μ.ρqⁱ[i, j, k] / ρ
    end
    return MoistureMassFractions(qᵛ, qᶜˡ + qʳ + qʷⁱ, qⁱ)
end

# (the diagnosis changes these densities only before it asks for the fractions, and nobody does between it and the next stage)
AM.keeps_diagnosed_moisture_fractions(::P3) = true

#####
##### Sedimentation velocities
#####
#
# Terminal velocities are diagnosed in update_microphysical_auxiliaries! and stored in
# diagnostic fields, so they are current whenever `update_state!` has run. The generic
# `microphysical_velocities` wrapper turns each of these into the `(u, v, w)` NamedTuple
# that the advection operator adds to the transport velocity.

# Cloud mass and number: mass- and number-weighted Stokes fall speeds
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqᶜˡ}) = μ.wᶜˡ
@inline AM.sedimentation_velocity(p3::P3, μ, ::Val{:ρnᶜˡ}) = cloud_number_sedimentation_velocity(p3.aerosol, μ)
@inline cloud_number_sedimentation_velocity(::Nothing, μ) = nothing
@inline cloud_number_sedimentation_velocity(::AerosolActivation, μ) = μ.wⁿᶜˡ

# Rain mass and number
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqʳ}) = μ.wʳ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρnʳ}) = μ.wⁿʳ

# Ice mass and number
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqⁱ}) = μ.wⁱ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρnⁱ}) = μ.wⁿⁱ

# Rime mass, rime volume, and liquid on ice all ride on the ice particle, so they fall
# at the ice mass-weighted speed.
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqᶠ}) = μ.wⁱ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρbᶠ}) = μ.wⁱ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqʷⁱ}) = μ.wⁱ

@inline AM.sedimentation_velocity_key(::P3, ::Val{:ρqᶠ})  = Val(:ρqⁱ)
@inline AM.sedimentation_velocity_key(::P3, ::Val{:ρbᶠ})  = Val(:ρqⁱ)
@inline AM.sedimentation_velocity_key(::P3, ::Val{:ρqʷⁱ}) = Val(:ρqⁱ)

# Liquid fraction of each sedimenting condensate mass (1 liquid, 0 ice), which routes its mass flux to the
# right latent heat in the sedimentation transport of ρθ and ρs.
#
# Liquid on ice `ρqʷⁱ` rides on an ice particle and falls at `wⁱ`, but its enthalpy is liquid:
# no fusion enthalpy has been released for it, and `moisture_fractions` counts it in qˡ. The
# velocity and the phase are independent declarations, so this is one tracer with two
# properties, not a contradiction. Rime mass `ρqᶠ` and rime volume `ρbᶠ` need no phase: the
# interface consults only `condensate_field_names`, which excludes them (`ρqᶠ` is a portion of
# `ρqⁱ`, Fᶠ = qᶠ / qⁱ, and `ρbᶠ` is not a mass), so neither can double-count the ice.
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqᶜˡ}) = 1
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqʳ})  = 1
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqʷⁱ}) = 1
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqⁱ})  = 0

#####
##### Microphysical tendencies
#####
#
# Two paths, both evaluating the process-rate bundle once per cell:
#   1. Grid-based (AtmosphereModel): the fused driver builds the state with the
#      adiabatic-only forcing and adds every tendency straight into Gⁿ.
#   2. Gridless (ParcelModel): microphysical_tendencies builds state and computes rates directly.

# Ice properties shared within each specialized consumer payload.
@inline function p3_core_ice_properties(p3, ρ, ℳ::P3MicrophysicalState)
    FT = typeof(ρ)
    qʷⁱ = active_liquid_on_ice(p3, ℳ.qʷⁱ)
    qⁱ_raw = total_ice_mass(ℳ.qⁱ, qʷⁱ)
    rime_state = consistent_rime_state(p3, ℳ.qⁱ, ℳ.qᶠ, ℳ.bᶠ)
    Fˡ = liquid_fraction_on_ice(ℳ.qⁱ, qʷⁱ, p3.process_rates.floors)
    moments = p3_ice_moments(p3, ρ, qⁱ_raw, ℳ.nⁱ,
                             rime_state.Fᶠ, Fˡ, rime_state.ρᶠ)
    return P3CoreIceProps{FT}(rime_state.qᶠ, rime_state.bᶠ,
                              rime_state.Fᶠ, Fˡ, rime_state.ρᶠ,
                              moments.qⁱ_total, moments.nⁱ,
                              moments.nⁱ_diagnostic,
                              moments.nⁱ_minimum_per_mass,
                              moments.nⁱ_maximum_per_mass,
                              moments.ρ_mean)
end

@inline function p3_fall_speed_properties(p3, ρ, ℳ::P3MicrophysicalState, 𝒰, constants)
    FT = typeof(ρ)
    ice = p3_core_ice_properties(p3, ρ, ℳ)
    cloud = diagnose_cloud_dsd(p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ρ)
    T = temperature(𝒰, constants)
    P = air_pressure(𝒰, constants, T)
    ν = air_kinematic_viscosity(T, P, constants)
    return P3FallSpeedProps{FT}(ice.Fᶠ, ice.Fˡ, ice.ρᶠ, ice.qⁱ_total, ice.nⁱ,
                                cloud.μᶜˡ, cloud.λᶜˡ, ν)
end

@inline function process_droplet_sizes(p3, ρ, ℳ, ask_first)
    FT = typeof(ρ)
    if asks(ask_first, ρ) && !droplet_sizes_are_read(p3, ℳ.qᶜˡ)
        return (; Nᶜˡ = zero(FT), nᶜˡ = zero(FT), μᶜˡ = zero(FT), λᶜˡ = one(FT))
    end
    return diagnose_cloud_dsd(p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ρ)
end

@inline function p3_process_properties(p3::WarmOnlyP3, ρ, ℳ::P3MicrophysicalState, ask_first = Val(false))
    FT = typeof(ρ)
    cloud = process_droplet_sizes(p3, ρ, ℳ, ask_first)
    λʳ = (!allow_sparse_branches(ρ) || (ℳ.qʳ > 0) | (ℳ.nʳ > 0)) ?
        rain_slope_parameter(ℳ.qʳ, ℳ.nʳ, p3.process_rates) : p3.process_rates.minimum_rain_slope
    return P3ProcessProps{FT}(zero(FT), zero(FT), zero(FT), zero(FT), zero(FT),
                              zero(FT), zero(FT), zero(FT), zero(FT), zero(FT),
                              zero(FT), cloud.Nᶜˡ, cloud.nᶜˡ, cloud.μᶜˡ, cloud.λᶜˡ, λʳ)
end

@inline function p3_process_properties(p3, ρ, ℳ::P3MicrophysicalState, ask_first = Val(false))
    FT = typeof(ρ)
    ice = p3_core_ice_properties(p3, ρ, ℳ)
    cloud = process_droplet_sizes(p3, ρ, ℳ, ask_first)
    λʳ = (!allow_sparse_branches(ρ) || (ℳ.qʳ > 0) | (ℳ.nʳ > 0)) ?
        rain_slope_parameter(ℳ.qʳ, ℳ.nʳ, p3.process_rates) : p3.process_rates.minimum_rain_slope
    return P3ProcessProps{FT}(ice.qᶠ, ice.bᶠ, ice.Fᶠ, ice.Fˡ, ice.ρᶠ,
                              ice.qⁱ_total, ice.nⁱ, ice.nⁱ_diagnostic,
                              ice.nⁱ_minimum_per_mass, ice.nⁱ_maximum_per_mass,
                              ice.ρ_mean,
                              cloud.Nᶜˡ, cloud.nᶜˡ, cloud.μᶜˡ, cloud.λᶜˡ, λʳ)
end

# Every P3 tendency from one process-rate evaluation, for callers with no grid. With no
# column below, the local temperature stands in for the surface temperature.
@inline function p3_state_tendencies(p3, ρ, ℳ::P3MicrophysicalState, 𝒰, constants)
    # Build process properties once, then reuse them when computing rates to avoid
    # redundant rain-slope, consistent-rime-state, total-ice-mass, and liquid-fraction
    # diagnoses inside compute_p3_process_rates.
    properties = p3_process_properties(p3, ρ, ℳ)
    surface_temperature = temperature(𝒰, constants)
    temperature_tendency = p3_adiabatic_temperature_tendency(ℳ, 𝒰, constants)
    pressure_tendency = p3_adiabatic_pressure_tendency(ρ, ℳ, constants)
    return p3_tendency_compute(p3, ρ, ℳ, 𝒰, constants, properties,
                               surface_temperature, temperature_tendency, pressure_tendency)
end

# Name-to-slot map for `P3TendencyResult`. Names P3 does not evolve (`:s`, `:qᵗ`, host
# tracers) take the zero fallback. Leave the result type unparameterized in every method,
# or the fallback becomes ambiguous with the named slots.
@inline p3_tendency_component(result::P3TendencyResult, ::Val) = zero(result.tendency_ρqᵛ)
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqᶜˡ}) = result.tendency_ρqᶜˡ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnᶜˡ}) = result.tendency_ρnᶜˡ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqʳ})  = result.tendency_ρqʳ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnʳ})  = result.tendency_ρnʳ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqⁱ})  = result.tendency_ρqⁱ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnⁱ})  = result.tendency_ρnⁱ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqᶠ})  = result.tendency_ρqᶠ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρbᶠ})  = result.tendency_ρbᶠ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqʷⁱ}) = result.tendency_ρqʷⁱ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρδqᵛ⁺ˡ}) = result.tendency_ρδqᵛ⁺ˡ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqᵛ})  = result.tendency_ρqᵛ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnᵃ})  = result.tendency_ρnᵃ
