using Oceananigans.Architectures: AbstractArchitecture
using Oceananigans.Fields: Field
using Oceananigans.Grids: AbstractGrid

#####
##### What recorded work depends on
#####
##### A recorded step repeats its launches with the numbers that they had, so the key that finds it again has to change when a parameter
##### does. A model isn't enough for that: it stays the same object when somebody gives it another part, as `model.coriolis = FPlane(f = 2e-4)`.
#####

mutable struct NeverTheSame end      # (`===` tells two of them apart)

# What a kernel can read of a field. (When it was computed last is no business of a kernel, and its grid is a part of the model)
const PARTS_OF_A_FIELD = (:data, :boundary_conditions, :operand)

# Types of which `===` compares all that matters. A field is an array, too, but one with parameters
compares_contents(T) = T isa Union ? compares_contents(T.a) && compares_contents(T.b) :
    T <: Field && isconcretetype(T) ? all(name -> compares_contents(fieldtype(T, name)), PARTS_OF_A_FIELD) :
    T <: Union{AbstractArray, AbstractGrid, AbstractArchitecture, Symbol, String, Module, Type} || isbitstype(T) ||
    isconcretetype(T) && !ismutabletype(T) && all(compares_contents, fieldtypes(T))

# (written out for a whole type, so that a replay allocates nothing)
function contents_expression(x, T)
    compares_contents(T) && return x
    isconcretetype(T) || return :(contents($x))
    T <: Base.RefValue && isbitstype(eltype(T)) && return :($x[])
    T <: Base.RefValue && return :(isassigned($x) ? contents($x[]) : nothing)
    T <: Field && return Expr(:tuple, (contents_expression(:($x.$name), fieldtype(T, name)) for name in PARTS_OF_A_FIELD)...)
    ismutabletype(T) && return :(NeverTheSame())
    return Expr(:tuple, (contents_expression(:(getfield($x, $n)), fieldtype(T, n)) for n in 1:fieldcount(T))...)
end

"""
    contents(x)

What `===` has to compare to see any change of `x` that a launch would see: numbers by their values and arrays by which array it is, also
inside of a `Ref`. An object that can change in another way is `NeverTheSame`, so that work with it isn't replayed.
"""
@generated contents(x) = contents_expression(:x, x)

"""
    parts(model)

The [`contents`](@ref) of all parts of a model, for the key of work that is recorded from it. Without its clock, which changes in every
step: the key has what a step reads of it. And without its time stepper: another one has no records yet.
"""
@generated parts(model) = Expr(:tuple, (contents_expression(:(getfield(model, $n)), fieldtype(model, n))
                                        for (n, name) in enumerate(fieldnames(model)) if !(name in (:clock, :timestepper)))...)

# The way to the first object in something of type `T` that can change without that `contents` sees it, and its type. `nothing` without one
function find_unseen(T, way)
    (compares_contents(T) || !isconcretetype(T)) && return nothing
    T <: Base.RefValue && return find_unseen(eltype(T), "$way[]")
    ismutabletype(T) && return "`$way`, a `$(nameof(T))`"
    for name in (T <: Field ? PARTS_OF_A_FIELD : fieldnames(T))
        found = find_unseen(fieldtype(T, name), "$way.$name")
        isnothing(found) || return found
    end
    return nothing
end

@generated function unseen_part(model)
    ways = (find_unseen(fieldtype(model, name), "model.$name") for name in fieldnames(model) if !(name in (:clock, :timestepper)))
    return something(ways..., Some(nothing))
end

"""
    sees_every_change(model)

Whether [`parts`](@ref) shows every change of `model` that a launch would see. Says once what stands in the way if it doesn't: steps of
such a model aren't recorded.
"""
function sees_every_change(model)
    unseen = unseen_part(model)
    isnothing(unseen) || @warn "Steps of this model aren't recorded, which makes them slower on a GPU: $unseen, can change without notice" maxlog = 1
    return isnothing(unseen)
end
