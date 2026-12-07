# Block coordinates expand into the scalar parameter order already understood
# by both graph evaluators. Scalar transforms stay in the wrapped density.
block_transform(transform) = false
block_transform(::TransformVariables.UnitSimplex) = true
block_transform(::TransformVariables.CorrCholeskyFactor) = true

struct CoordinateBlock{T}
    transform::T
    input::UnitRange{Int}
    output::UnitRange{Int}
end

# An array of equally sized simplex variables, such as `θ[m] ~ Dirichlet(α)` for
# each m: one block that transforms each variable's coordinates in turn, so
# that neither its type nor the generated code grows with the number of variables.
struct SimplexArrayBlock
    transform::TransformVariables.UnitSimplex
    input::UnitRange{Int}
    output::UnitRange{Int}
    count::Int
end

struct BlockTransformedLogDensity{P, B}
    problem::P
    blocks::B
    dimension::Int
    nparameters::Int
end

LogDensityProblems.dimension(p::BlockTransformedLogDensity) = p.dimension
LogDensityProblems.capabilities(::Type{<:BlockTransformedLogDensity}) = LogDensityProblems.LogDensityOrder{0}()

@inline function expand_coordinates!(parameters, x, block::CoordinateBlock{typeof(identity)})
    @inbounds for (output, input) in zip(block.output, block.input)
        parameters[output] = x[input]
    end
    return zero(eltype(parameters))
end

@inline function expand_coordinates!(parameters, x, block::CoordinateBlock{TransformVariables.UnitSimplex})
    # A fresh vector keeps the native transform's workspace private to this
    # evaluation and differentiates through ordinary array copying.
    values, logjac = TransformVariables.transform_and_logjac(block.transform, x[block.input])
    isfinite(logjac) || return oftype(logjac, -Inf)
    @inbounds for (output, value) in zip(block.output, values)
        isfinite(value) || return oftype(logjac, -Inf)
        parameters[output] = value
    end
    return logjac
end

function expand_coordinates!(parameters, x, block::SimplexArrayBlock)
    dimension = TransformVariables.dimension(block.transform)
    logjac = zero(eltype(parameters))
    for j in 1:block.count
        input = first(block.input) + (j - 1) * dimension
        offset = first(block.output) + (j - 1) * (dimension + 1) - 1
        values, l = TransformVariables.transform_and_logjac(block.transform, x[input:(input + dimension - 1)])
        isfinite(l) || return oftype(logjac, -Inf)
        @inbounds for (i, value) in enumerate(values)
            isfinite(value) || return oftype(logjac, -Inf)
            parameters[offset + i] = value
        end
        logjac += l
    end
    return logjac
end

@inline function expand_coordinates!(parameters, x, block::CoordinateBlock{TransformVariables.CorrCholeskyFactor})
    # TransformVariables returns the upper factor U of the correlation matrix
    # U'U. The graph holds the lower factor L = U' column-major, the layout of
    # `cholesky_coordinates`; only U's upper triangle is defined.
    U, logjac = TransformVariables.transform_and_logjac(block.transform, x[block.input])
    isfinite(logjac) || return oftype(logjac, -Inf)
    n = block.transform.n
    offset = first(block.output) - 1
    @inbounds for j in 1:n, i in 1:n
        value = i >= j ? U[j, i] : zero(eltype(parameters))
        isfinite(value) || return oftype(logjac, -Inf)
        parameters[offset + (j - 1) * n + i] = value
    end
    return logjac
end

@inline expand_coordinates!(parameters, x, ::Tuple{}) = zero(eltype(parameters))
@inline function expand_coordinates!(parameters, x, blocks::Tuple)
    logjac = expand_coordinates!(parameters, x, first(blocks))
    isfinite(logjac) || return logjac
    return logjac + expand_coordinates!(parameters, x, Base.tail(blocks))
end

function LogDensityProblems.logdensity(problem::BlockTransformedLogDensity, x::AbstractVector{<:Real})
    Base.require_one_based_indexing(x)
    length(x) == problem.dimension || throw(DimensionMismatch("expected $(problem.dimension) parameters"))
    parameters = Vector{float(eltype(x))}(undef, problem.nparameters)
    logjac = expand_coordinates!(parameters, x, problem.blocks)
    isfinite(logjac) || return logjac
    return logjac + LogDensityProblems.logdensity(problem.problem, parameters)
end

function prepare_coordinate_blocks(model, data, parameters, transforms, evaluation)
    # Preparing the graph with identity coordinates for each block retains all
    # existing parameter and factor validation. Each block's outputs are already
    # constrained there: simplex entries, or the entries of a Cholesky factor.
    scalar_transforms = map(t -> block_transform(t) ? identity : t, transforms)
    cholesky_blocks = Dict{Symbol, Int}(
        name => t.n for (name, t) in pairs(transforms) if t isa TransformVariables.CorrCholeskyFactor
    )
    sizes = Any[]
    problem = prepare_graph(model, data, parameters, scalar_transforms, evaluation, cholesky_blocks, sizes)
    context = GraphPPL.getcontext(model)
    blocks = Any[]
    ninputs = 0
    noutputs = 0
    for (name, size) in zip(parameters, sizes)
        transform = get(transforms, name, identity)
        noutput = size.total
        if transform isa TransformVariables.UnitSimplex && !isempty(size.vector_lengths)
            # Multivariate variables, such as `θ ~ Dirichlet(α)` or an array of
            # them: one block, in which each variable is one simplex.
            dimension = TransformVariables.dimension(transform)
            length(size.vector_lengths) * (dimension + 1) == noutput && all(==(dimension + 1), size.vector_lengths) ||
                throw(DimensionMismatch("UnitSimplex size does not match each variable of parameter $name"))
            count = length(size.vector_lengths)
            push!(blocks, SimplexArrayBlock(deepcopy(transform), (ninputs + 1):(ninputs + count * dimension),
                (noutputs + 1):(noutputs + count * (dimension + 1)), count))
            ninputs += count * dimension
            noutputs += count * (dimension + 1)
            continue
        elseif transform isa TransformVariables.UnitSimplex
            # An array of scalar variables is one simplex.
            context[name] isa GraphPPL.NodeLabel &&
                throw(ArgumentError("UnitSimplex requires a multivariate variable or an array parameter: $name"))
            dimension = TransformVariables.dimension(transform)
            dimension + 1 == noutput || throw(DimensionMismatch("UnitSimplex size does not match parameter $name"))
        elseif transform isa TransformVariables.CorrCholeskyFactor
            # prepare_graph checked that this is one LKJCholesky variable of this size.
            dimension = TransformVariables.dimension(transform)
        else
            # The wrapped graph applies this parameter's scalar transform and
            # its Jacobian, so the wrapper only copies its input coordinates.
            transform = identity
            dimension = noutput
        end
        push!(blocks, CoordinateBlock(deepcopy(transform), (ninputs + 1):(ninputs + dimension), (noutputs + 1):(noutputs + noutput)))
        ninputs += dimension
        noutputs += noutput
    end
    return BlockTransformedLogDensity(problem, Tuple(blocks), ninputs, noutputs)
end
