using KernelAbstractions: Backend
using Oceananigans.Architectures: AbstractArchitecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.Fields: Field
using Oceananigans.Grids: AbstractGrid
using Oceananigans.Utils: DeviceRuntimeObject

#####
##### What recorded work depends on
#####
##### A recorded step repeats its launches with the numbers that they had, so the key that finds it again has to change when a parameter
##### does. A model isn't enough for that: it stays the same object when somebody gives it another part, as `model.coriolis = FPlane(f = 2e-4)`.
#####

mutable struct NeverTheSame end      # (`===` tells two of them apart)

# What a launch can depend on. Not on when a field was computed last, and its grid is a part of the model. The kernels that fill the halos
# are made from the conditions
parts_that_count(T) = T <: Field ? (:data, :boundary_conditions, :operand) :
    T <: FieldBoundaryConditions ? filter(!=(:kernels), fieldnames(T)) : fieldnames(T)

# Of these `===` is enough. (A backend has options for the compiler, in a `NamedTuple` whose type isn't known)
const ByIdentity = Union{AbstractGrid, AbstractArchitecture, Backend, DeviceRuntimeObject, Symbol, String, Module, Type}

# Arrays that are memory: a recorded step reads what is in it. The others, as fields, operations and views, can have parameters
is_memory(T) = T <: AbstractArray && isconcretetype(T) && ismutabletype(T)

# Types of which `===` compares all that matters
compares_contents(T) = T isa Union ? compares_contents(T.a) && compares_contents(T.b) :
    T <: ByIdentity || isbitstype(T) || is_memory(T) ||
    isconcretetype(T) && !ismutabletype(T) && all(name -> compares_contents(fieldtype(T, name)), parts_that_count(T))

# Types that can change without that anybody sees it. (`within` are those that hold it: an object can hold one of its own kind)
changes_unseen(T, within) = !isconcretetype(T) || T <: AbstractDict || T in within

# (written out for a whole type, so that a replay allocates nothing)
function contents_expression(x, T, within = ())
    compares_contents(T) && return x
    T isa Union && return :(contents($x))
    changes_unseen(T, within) && return :(NeverTheSame())
    T <: Base.RefValue && isbitstype(eltype(T)) && return :($x[])
    parts = map(parts_that_count(T)) do name
        part = contents_expression(:(getfield($x, $(QuoteNode(name)))), fieldtype(T, name), (within..., T))
        return ismutabletype(T) ? :(isdefined($x, $(QuoteNode(name))) ? $part : nothing) : part
    end
    return Expr(:tuple, parts...)
end

# The way to the first of these in something of type `T`, and what it is. `nothing` without one
function find_unseen(T, way, within = ())
    compares_contents(T) && return nothing
    T isa Union && return something(find_unseen(T.a, way, within), find_unseen(T.b, way, within), Some(nothing))
    changes_unseen(T, within) && return "`$way`, a `$(isconcretetype(T) ? nameof(T) : T)`"
    ways = (find_unseen(fieldtype(T, name), "$way.$name", (within..., T)) for name in parts_that_count(T))
    return something(ways..., Some(nothing))
end

# Without the clock, which changes in every step: the key has what a step reads of it. And without the time stepper: another one has no
# records yet
recorded_names(model, without) = filter(name -> !(name in (:clock, :timestepper, without...)), fieldnames(model))

"""
    contents(x)

What `===` has to compare to see any change of `x` that a launch would see: numbers by their values and arrays by which array it is, also
inside of an object that can change. What can change unseen is `NeverTheSame`, so that work with it isn't replayed.
"""
@generated contents(x) = contents_expression(:x, x)

"""
    parts(model, ::Val{without} = Val(()))

The [`contents`](@ref) of all parts of a model but its clock and its time stepper, for the key of work that is recorded from it. The names
in `without` are of other parts that this work doesn't read.
"""
@generated parts(model, ::Val{without} = Val(())) where without =
    Expr(:tuple, (contents_expression(:(getfield(model, $(QuoteNode(name)))), fieldtype(model, name)) for name in recorded_names(model, without))...)

@generated unseen_part(model, ::Val{without} = Val(())) where without =
    something((find_unseen(fieldtype(model, name), "model.$name") for name in recorded_names(model, without))..., Some(nothing))

"""
    sees_every_change(model, ::Val{without} = Val(()))

Whether [`parts`](@ref) shows every change of `model` that a launch would see. Says once what stands in the way if it doesn't: steps of
such a model aren't recorded.
"""
function sees_every_change(model, without = Val(()))
    unseen = unseen_part(model, without)
    isnothing(unseen) || @warn "Steps of this model aren't recorded, which makes them slower on a GPU: $unseen, can change without notice" maxlog = 1
    return isnothing(unseen)
end
