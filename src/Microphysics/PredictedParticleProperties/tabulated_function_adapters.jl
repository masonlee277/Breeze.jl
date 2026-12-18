using Oceananigans.Utils: Utils,
                          PreparedInterpolation,
                          TabulatedFunction,
                          TabulatedFunction1D,
                          TabulatedFunction4D,
                          TabulatedFunction5D,
                          prepare_interpolation

#####
##### Table wrappers carrying an indexed rime-density axis
#####
##### The ASCII lookup tables sample rime density on the non-uniform grid
##### {50, 250, 450, 650, 900} kg/m³. Rather than resample, the wrappers below
##### keep the table on its native index axis (1..5) and map a physical ρᶠ onto
##### that index with the same piecewise-linear transform the reference
##### implementation applies at runtime. This is the only thing that
##### distinguishes them from plain `TabulatedFunction4D`/`5D` objects.
#####

# Inverse of the {50, 250, 450, 650, 900} kg/m³ axis: 200 kg/m³ per index step up
# to index 4 at 650 (hence 1/200 = 0.005), then 250 kg/m³ per step (1/250 = 0.004).
@inline function rime_density_index(ρᶠ::FT) where FT
    return ifelse(ρᶠ ≤ FT(650),
                  (ρᶠ - FT(50))  * FT(0.005) + FT(1),
                  (ρᶠ - FT(650)) * FT(0.004) + FT(4))
end

struct RimeDensityIndexedTable4D{T}
    table :: T
end

@inline (f::RimeDensityIndexedTable4D)(log_m, Fᶠ, Fˡ, ρᶠ) = f.table(log_m, Fᶠ, Fˡ, rime_density_index(ρᶠ))
@inline (f::RimeDensityIndexedTable4D)(p::PreparedInterpolation{4}) = f.table(p)

struct RimeDensityIndexedTable5D{T}
    table :: T
end

@inline (f::RimeDensityIndexedTable5D)(log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ) = f.table(log_m, log_λʳ, Fᶠ, Fˡ, rime_density_index(ρᶠ))
@inline (f::RimeDensityIndexedTable5D)(p::PreparedInterpolation{5}) = f.table(p)

# Union alias for dispatch: accept either bare or rime-density-indexed ice tables.
const P3Table4D = Union{TabulatedFunction4D, RimeDensityIndexedTable4D}

@inline Utils.prepare_interpolation(f::RimeDensityIndexedTable4D, log_m, Fᶠ, Fˡ, ρᶠ) = prepare_interpolation(f.table, log_m, Fᶠ, Fˡ, rime_density_index(ρᶠ))
@inline Utils.prepare_interpolation(f::RimeDensityIndexedTable5D, log_m, log_λʳ, Fᶠ, Fˡ, ρᶠ) = prepare_interpolation(f.table, log_m, log_λʳ, Fᶠ, Fˡ, rime_density_index(ρᶠ))
