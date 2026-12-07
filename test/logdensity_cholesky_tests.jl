using Test, RxInfer, LogDensityProblems, Enzyme, LinearAlgebra
import TransformVariables as TV
import RxInfer: Distributions

# A correlation Cholesky factor sampled by a prebuilt LKJCholesky prior, read by
# the model through its lower factor or its correlation matrix. GraphPPL indexes
# a single variable through `getindex` calls.
lower_factor(L) = L.L
correlation(L) = L.L * L.U

@model function lkj_regression(y, x, prior, N)
    L ~ prior
    C := correlation(L)
    r := getindex(C, 2, 1)
    for i in 1:N
        y[i] ~ Normal(mean = r * x[i], var = 1.0)
    end
end

@model function lkj_with_vector(y, x, prior, N)
    beta ~ MvNormalMeanScalePrecision(zeros(2), 1.0)
    s ~ Normal(mean = 0.0, var = 1.0)
    L ~ prior
    F := lower_factor(L)
    r := getindex(F, 2, 1)
    for i in 1:N
        y[i] ~ Normal(mean = getindex(beta, 1) + getindex(beta, 2) * x[i] + r * s, var = 1.0)
    end
end

@model function lkj_scalar(y)
    a ~ Normal(mean = 0.0, var = 1.0)
    y ~ Normal(mean = a, var = 1.0)
end

lognormal(y, m, v) = -(log(2π) + log(v) + abs2(y - m) / v) / 2

# The density in the coordinates of TransformVariables' CorrCholeskyFactor, written
# without the adapter: the factor U, its log Jacobian, LKJCholesky's logpdf of the
# lower factor U', and the likelihood through the correlation U'U.
function lkj_reference(q, y, x, prior)
    U, logjac = TV.transform_and_logjac(TV.CorrCholeskyFactor(prior.d), q)
    L = Matrix(U')
    C = L * L'
    lp = logjac + Distributions.logpdf(prior, Cholesky(L, 'L', 0))
    return lp + sum(lognormal(y[i], C[2, 1] * x[i], 1.0) for i in eachindex(y))
end

# Central differences; the adapter's Enzyme gradient is checked against these.
function central_gradient(f, q; h = 1.0e-6)
    return map(eachindex(q)) do j
        e = zeros(length(q))
        e[j] = h
        (f(q .+ e) - f(q .- e)) / 2h
    end
end

function enzyme_gradient(problem, q)
    g = zeros(length(q))
    _, value = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity, Active, Const(problem), Duplicated(q, g))
    return value, g
end

@testset "LKJCholesky variables with CorrCholeskyFactor coordinates" begin
    for (d, η, N) in ((2, 2.0, 5), (3, 4.0, 5), (2, 2.0, 200), (3, 0.7, 200))
        prior = Distributions.LKJCholesky(d, η)
        x = [sin(0.37i) for i in 1:N]
        y = [cos(0.21i) for i in 1:N]
        p = logdensity_model(
            lkj_regression(; x, prior, N); data = (; y), parameters = (:L,),
            transforms = (L = TV.CorrCholeskyFactor(d),)
        )
        k = d * (d - 1) ÷ 2
        @test LogDensityProblems.dimension(p) == k
        N >= 128 && @test nameof(typeof(p.problem)) == :BatchedGraphLogDensity
        for q in ([0.3, -0.8, 1.1][1:k], [-1.4, 0.2, -0.5][1:k], zeros(k))
            before = copy(q)
            expected = lkj_reference(q, y, x, prior)
            @test LogDensityProblems.logdensity(p, q) ≈ expected rtol = 1.0e-12 atol = 1.0e-10
            value, g = enzyme_gradient(p, q)
            @test value ≈ expected rtol = 1.0e-12 atol = 1.0e-10
            @test g ≈ central_gradient(q -> lkj_reference(q, y, x, prior), q) rtol = 1.0e-6 atol = 1.0e-6
            @test q == before
        end
    end
end

@testset "LKJCholesky density for d = 2 in closed form" begin
    # For d = 2 the factor is [1 0; z sqrt(1 - z²)] with z = tanh(q), and the
    # density of z is c (1 - z²)^(η - 1), so the log density in q is
    # log c + η log(1 - z²) with the Jacobian log(1 - z²). As 1 - z² = sech(q)²,
    # it is log c - 2η log cosh(q), finite also where tanh(q) rounds to ±1.
    η = 2.0
    prior = Distributions.LKJCholesky(2, η)
    p = logdensity_model(
        lkj_regression(; x = [0.0], prior, N = 1); data = (; y = [0.0]), parameters = (:L,),
        transforms = (L = TV.CorrCholeskyFactor(2),)
    )
    logc = Distributions.logpdf(prior, Cholesky([1.0 0.0; 0.0 1.0], 'L', 0))
    logcosh(q) = abs(q) + log1p(exp(-2abs(q))) - log(2)
    for q in (-2.0, -0.3, 0.0, 0.9, 3.0, 40.0)
        expected = logc - 2η * logcosh(q) + lognormal(0.0, 0.0, 1.0)
        @test LogDensityProblems.logdensity(p, [q]) ≈ expected rtol = 1.0e-12 atol = 1.0e-12
        _, g = enzyme_gradient(p, [q])
        @test g[1] ≈ -2η * tanh(q) rtol = 1.0e-10 atol = 1.0e-12
    end
end

@testset "LKJCholesky with vector and scalar parameters, across evaluation modes" begin
    prior = Distributions.LKJCholesky(2, 2.0)
    for N in (5, 200)
        x = [sin(0.37i) for i in 1:N]
        y = [cos(0.21i) for i in 1:N]
        function reference(q)
            beta, s = q[1:2], q[3]
            U, logjac = TV.transform_and_logjac(TV.CorrCholeskyFactor(2), q[4:4])
            L = Matrix(U')
            r = (L * L')[2, 1]
            lp = logjac + Distributions.logpdf(prior, Cholesky(L, 'L', 0)) + sum(lognormal.(beta, 0.0, 1.0)) + lognormal(s, 0.0, 1.0)
            return lp + sum(lognormal(y[i], beta[1] + beta[2] * x[i] + r * s, 1.0) for i in 1:N)
        end
        q = [0.2, -0.4, 0.7, 0.5]
        values = map((:traced, :fused, :nodes)) do evaluation
            p = logdensity_model(
                lkj_with_vector(; x, prior, N); data = (; y), parameters = (:beta, :s, :L),
                transforms = (L = TV.CorrCholeskyFactor(2),), evaluation
            )
            @test LogDensityProblems.dimension(p) == 4
            value, g = enzyme_gradient(p, copy(q))
            @test value ≈ reference(q) rtol = 1.0e-12 atol = 1.0e-10
            @test g ≈ central_gradient(reference, q) rtol = 1.0e-6 atol = 1.0e-6
            value
        end
        @test values[2] ≈ values[1] rtol = 1.0e-13
        @test values[3] ≈ values[1] rtol = 1.0e-13
    end
end

@model function lkj_matrix_regression(y, x, prior, N)
    L ~ prior
    C := Matrix(L)
    r := getindex(C, 2, 1)
    for i in 1:N
        y[i] ~ Normal(mean = r * x[i], var = 1.0)
    end
end

@testset "Matrix(L) in a batched graph keeps the density intact after a gradient" begin
    # Registered Enzyme's ordinary Reverse writes derivatives into this density's
    # constants, an Enzyme defect. Enzyme dogfood's repair `boxed_constant_record`
    # keeps them intact, and so does the same call with runtime activity.
    N = 200
    x = [sin(0.37i) for i in 1:N]
    y = [cos(0.21i) for i in 1:N]
    prior = Distributions.LKJCholesky(2, 2.0)
    build() = logdensity_model(
        lkj_matrix_regression(; x, prior, N); data = (; y), parameters = (:L,),
        transforms = (L = TV.CorrCholeskyFactor(2),)
    )
    expected = lkj_reference([-1.4], y, x, prior)
    gradient = central_gradient(q -> lkj_reference(q, y, x, prior), [0.3])
    p = build()
    @test nameof(typeof(p.problem)) == :BatchedGraphLogDensity
    @test LogDensityProblems.logdensity(p, [-1.4]) ≈ expected rtol = 1.0e-12
    _, g = enzyme_gradient(p, [0.3])
    @test g ≈ gradient rtol = 1.0e-6
    intact = isapprox(LogDensityProblems.logdensity(p, [-1.4]), expected; rtol = 1.0e-12)
    if isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:boxed_constant_record)
        @test intact
    else
        @test_broken intact
    end
    p = build()
    g = zeros(1)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(ReverseWithPrimal), LogDensityProblems.logdensity,
        Active, Const(p), Duplicated([0.3], g)
    )
    @test g ≈ gradient rtol = 1.0e-6
    @test LogDensityProblems.logdensity(p, [-1.4]) ≈ expected rtol = 1.0e-12
end

@testset "LKJCholesky coordinates are declared and checked" begin
    prior = Distributions.LKJCholesky(2, 2.0)
    model = lkj_regression(; x = [0.1, 0.2], prior, N = 2)
    data = (; y = [0.3, 0.4])
    # Coordinates are explicit: without CorrCholeskyFactor the factor's entries
    # would be unconstrained reals.
    @test_throws ArgumentError logdensity_model(model; data, parameters = (:L,))
    @test_throws ArgumentError logdensity_model(model; data, parameters = (:L,), transforms = (L = TV.CorrCholeskyFactor(3),))
    @test_throws ArgumentError logdensity_model(
        lkj_scalar(); data = (; y = 0.5), parameters = (:a,), transforms = (a = TV.CorrCholeskyFactor(2),)
    )
end
