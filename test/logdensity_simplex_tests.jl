using Test, RxInfer, LogDensityProblems, Enzyme
import TransformVariables as TV
using SpecialFunctions: loggamma

# Independent high-precision formula for the centered stick-breaking chart.
# This is the Stan 2.36 convention; Stan >= 2.37 uses a different chart.
function simplex_reference(q)
    K = length(q) + 1
    return setprecision(256) do
        e = exp.(BigFloat.(q))
        denominators = [K - j + e[j] for j in eachindex(q)]
        theta = [
            e[j] * prod(BigFloat(K - i) for i in 1:(j - 1); init = big"1") /
                prod(denominators[1:j]) for j in eachindex(q)
        ]
        push!(
            theta, prod(BigFloat(K - i) for i in eachindex(q); init = big"1") /
                prod(denominators; init = big"1")
        )
        z = e ./ denominators
        return Float64.(theta), Float64(sum(log, theta)), Float64.(z)
    end
end

function simplex_pullback(theta, z, gradient)
    K = length(theta)
    return [
        theta[j] * (1 - z[j]) * gradient[j] -
            z[j] * sum(theta[i] * gradient[i] for i in (j + 1):K) +
            1 - (K - j + 1) * z[j] for j in eachindex(z)
    ]
end

# Registered Enzyme raises EnzymeRuntimeActivityError when a Dirichlet factor's
# constructor stores its constant parameter vector into the active result
# (upstream EnzymeAD/Enzyme.jl#2386). Enzyme's dogfood line, whose commits define
# `Enzyme.dogfood_repairs`, gives the stored constant a zero shadow.
const enzyme_dogfood_line = isdefined(Enzyme, :dogfood_repairs)

function check_simplex_gradient(problem, q, expected, gradient; registered_enzyme_defect = false)
    before = copy(q)
    @test LogDensityProblems.logdensity(problem, q) ≈ expected atol = 2.0e-9 rtol = 2.0e-12
    if registered_enzyme_defect && !enzyme_dogfood_line
        @test_broken (Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity, Active, Const(problem), Duplicated(copy(q), zeros(length(q)))); true)
        return nothing
    end
    g = zeros(length(q))
    _, value = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity, Active, Const(problem), Duplicated(q, g))
    @test value ≈ expected atol = 2.0e-9 rtol = 2.0e-12
    @test g ≈ gradient atol = 3.0e-8 rtol = 3.0e-10
    @test q == before
    return g
end

@model function flat_simplex_coordinates(K)
    for k in 1:K
        theta[k] ~ Uninformative()
    end
end

@testset "Native UnitSimplex block dimensions and Jacobians" begin
    for K in (1, 2, 3, 5, 17)
        problem = logdensity_model(flat_simplex_coordinates(; K); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(K),))
        @test LogDensityProblems.dimension(problem) == K - 1
        @test LogDensityProblems.capabilities(typeof(problem)) == LogDensityProblems.LogDensityOrder{0}()
        for scale in (-6.0, 0.0, 4.0)
            q = [scale * sin(i) for i in 1:(K - 1)]
            theta, logjac, z = simplex_reference(q)
            check_simplex_gradient(problem, q, logjac, simplex_pullback(theta, z, zeros(K)))
        end
        @test_throws DimensionMismatch LogDensityProblems.logdensity(problem, zeros(K))
    end
end

@model function interleaved_simplex_coordinates(K, L)
    scale ~ Uninformative()
    for k in 1:K
        theta[k] ~ Uninformative()
    end
    offset ~ Normal(mean = 0.0, var = 4.0)
    for k in 1:L
        phi[k] ~ Uninformative()
    end
end

@testset "Multiple blocks with scalar coordinates and validation" begin
    for (K, L) in ((1, 1), (1, 3), (3, 1), (3, 5))
        problem = logdensity_model(
            interleaved_simplex_coordinates(; K, L); parameters = (:scale, :theta, :offset, :phi),
            transforms = (scale = exp, theta = TV.UnitSimplex(K), phi = TV.UnitSimplex(L))
        )
        qtheta, qphi = [sin(i) for i in 1:(K - 1)], [cos(i) for i in 1:(L - 1)]
        theta, jtheta, ztheta = simplex_reference(qtheta)
        phi, jphi, zphi = simplex_reference(qphi)
        q = [-0.4; qtheta; 1.2; qphi]
        expected = -0.4 + jtheta - log(8pi) / 2 - 1.2^2 / 8 + jphi
        gradient = [1.0; simplex_pullback(theta, ztheta, zeros(K)); -1.2 / 4; simplex_pullback(phi, zphi, zeros(L))]
        @test LogDensityProblems.dimension(problem) == K + L
        check_simplex_gradient(problem, q, expected, gradient)
    end
    @test_throws DimensionMismatch logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(4),))
    @test_throws ArgumentError logdensity_model(interleaved_simplex_coordinates(K = 3, L = 3); parameters = (:scale, :theta, :offset, :phi), transforms = (scale = TV.UnitSimplex(2),))
    @test_throws ArgumentError logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta,), transforms = (missing = TV.UnitSimplex(3),))
    @test_throws ArgumentError logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta, :theta), transforms = (theta = TV.UnitSimplex(3),))
    problem = logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(3),))
    @test LogDensityProblems.logdensity(problem, [NaN, 0.0]) == -Inf
    @test LogDensityProblems.logdensity(problem, [Inf, 0.0]) == -Inf
end

@model function simplex_normal_mixture(y, K, N)
    local mu, sigma, theta
    for k in 1:K
        mu[k] ~ Normal(mean = 0.0, var = 100.0)
        sigma[k] ~ Uninformative()
        theta[k] ~ Uninformative()
    end
    for i in 1:N
        y[i] ~ MixtureModel([Normal(mean = mu[k], var = sigma[k]^2) for k in 1:K], theta)
    end
end

function simplex_mixture_reference(q, y, K)
    mu = q[1:K]
    s = 1 ./ (1 .+ exp.(-q[(K + 1):(2K)]))
    sigma = 10 .* s
    theta, logjac, z = simplex_reference(q[(2K + 1):end])
    value = -K * log(200pi) / 2 - sum(abs2, mu) / 200 + logjac + sum(log.(10 .* s .* (1 .- s)))
    gmu, gsigma, gtheta = -mu ./ 100, zeros(K), zeros(K)
    for observation in y
        terms = log.(theta) .- log.(sigma) .- log(2pi) / 2 .- ((observation .- mu) ./ sigma) .^ 2 / 2
        m = maximum(terms)
        score = m + log(sum(exp.(terms .- m)))
        responsibility = exp.(terms .- score)
        value += score
        gmu .+= responsibility .* (observation .- mu) ./ sigma .^ 2
        gsigma .+= responsibility .* (((observation .- mu) ./ sigma) .^ 2 .- 1) ./ sigma
        gtheta .+= responsibility ./ theta
    end
    return value, [gmu; gsigma .* (10 .* s .* (1 .- s)) .+ 1 .- 2 .* s; simplex_pullback(theta, z, gtheta)]
end

@testset "Simplex mixture weights with bounded scalar scales" begin
    for K in (1, 3, 5), N in (0, 1, 7, 129)
        y = [sin(i) for i in 1:N]
        problem = logdensity_model(
            simplex_normal_mixture(; K, N); data = (; y), parameters = (:mu, :sigma, :theta),
            transforms = (theta = TV.UnitSimplex(K), sigma = TV.as(Real, 0.0, 10.0))
        )
        @test LogDensityProblems.dimension(problem) == 3K - 1
        for shift in (-0.7, 0.3)
            q = [[shift + sin(i) for i in 1:K]; [shift + cos(i) for i in 1:K]; [shift * i for i in 1:(K - 1)]]
            expected, gradient = simplex_mixture_reference(q, y, K)
            g = check_simplex_gradient(problem, q, expected, gradient)
            if N == 1
                for j in eachindex(q)
                    h = zeros(length(q))
                    h[j] = 1.0e-5
                    difference = (LogDensityProblems.logdensity(problem, q + h) - LogDensityProblems.logdensity(problem, q - h)) / 2.0e-5
                    @test g[j] ≈ difference atol = 3.0e-7 rtol = 3.0e-7
                end
            end
        end
        if N > 0
            q = zeros(3K - 1)
            before = LogDensityProblems.logdensity(problem, q)
            y[1] += 100
            @test LogDensityProblems.logdensity(problem, q) == before
        end
    end
end

@model function dirichlet_vectors(alpha, M)
    local theta
    for m in 1:M
        theta[m] ~ Dirichlet(alpha)
    end
end

@model function dirichlet_vector(alpha)
    theta ~ Dirichlet(alpha)
end

dirichlet_reference(theta, alpha) =
    loggamma(sum(alpha)) - sum(loggamma, alpha) + sum((alpha .- 1) .* log.(theta))

@testset "Dirichlet vector variables on UnitSimplex coordinates" begin
    for K in (2, 3, 6)
        alpha = [0.5 + i / 2 for i in 1:K]
        problem = logdensity_model(dirichlet_vector(; alpha); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(K),))
        @test LogDensityProblems.dimension(problem) == K - 1
        q = [0.3 * sin(i) for i in 1:(K - 1)]
        theta, logjac, z = simplex_reference(q)
        check_simplex_gradient(problem, q, dirichlet_reference(theta, alpha) + logjac, simplex_pullback(theta, z, (alpha .- 1) ./ theta); registered_enzyme_defect = true)
        # One simplex block per variable of an array of Dirichlet variables.
        for M in (1, 4)
            problem = logdensity_model(dirichlet_vectors(; alpha, M); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(K),))
            @test LogDensityProblems.dimension(problem) == M * (K - 1)
            q = [0.4 * cos(i) for i in 1:(M * (K - 1))]
            expected, gradient = 0.0, Float64[]
            for m in 1:M
                theta, logjac, z = simplex_reference(q[((m - 1) * (K - 1) + 1):(m * (K - 1))])
                expected += dirichlet_reference(theta, alpha) + logjac
                append!(gradient, simplex_pullback(theta, z, (alpha .- 1) ./ theta))
            end
            check_simplex_gradient(problem, q, expected, gradient; registered_enzyme_defect = true)
        end
    end
    @test_throws DimensionMismatch logdensity_model(dirichlet_vectors(; alpha = ones(3), M = 2); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(4),))
    @test_throws DimensionMismatch logdensity_model(dirichlet_vector(; alpha = ones(3)); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(2),))
end

# A latent Dirichlet allocation: each word is a mixture over topics of the
# topics' word distributions, weighted by its document's topic proportions.
@model function dirichlet_topic_mixture(w, doc, alpha, beta, M, K)
    local theta, phi
    for m in 1:M
        theta[m] ~ Dirichlet(alpha)
    end
    for k in 1:K
        phi[k] ~ Dirichlet(beta)
    end
    for n in eachindex(w)
        w[n] ~ MixtureModel([Categorical(phi[k]) for k in 1:K], theta[doc[n]])
    end
end

function topic_mixture_reference(q, w, doc, alpha, beta, M, K)
    V = length(beta)
    blocks = [simplex_reference(q[((m - 1) * (K - 1) + 1):(m * (K - 1))]) for m in 1:M]
    offset = M * (K - 1)
    append!(blocks, [simplex_reference(q[(offset + (k - 1) * (V - 1) + 1):(offset + k * (V - 1))]) for k in 1:K])
    theta, phi = [first(b) for b in blocks[1:M]], [first(b) for b in blocks[(M + 1):end]]
    value = sum(b -> b[2], blocks) + sum(t -> dirichlet_reference(t, alpha), theta) + sum(p -> dirichlet_reference(p, beta), phi)
    gtheta = [(alpha .- 1) ./ t for t in theta]
    gphi = [(beta .- 1) ./ p for p in phi]
    for (word, m) in zip(w, doc)
        probability = sum(theta[m][k] * phi[k][word] for k in 1:K)
        value += log(probability)
        for k in 1:K
            gtheta[m][k] += phi[k][word] / probability
            gphi[k][word] += theta[m][k] / probability
        end
    end
    gradient = reduce(vcat, [simplex_pullback(b[1], b[3], g) for (b, g) in zip(blocks, [gtheta; gphi])])
    return value, gradient
end

@testset "Mixtures of vector-argument components weighted by a Dirichlet variable" begin
    for (M, K, V, N) in ((1, 2, 2, 1), (3, 2, 3, 12), (4, 5, 7, 140))
        w = [1 + (3i) % V for i in 1:N]
        doc = [1 + i % M for i in 1:N]
        alpha, beta = [0.7 + k / 4 for k in 1:K], [1.1 + v / 5 for v in 1:V]
        problem = logdensity_model(
            dirichlet_topic_mixture(; doc, alpha, beta, M, K); data = (; w), parameters = (:theta, :phi),
            transforms = (theta = TV.UnitSimplex(K), phi = TV.UnitSimplex(V))
        )
        @test LogDensityProblems.dimension(problem) == M * (K - 1) + K * (V - 1)
        q = [0.5 * sin(1.3i) for i in 1:LogDensityProblems.dimension(problem)]
        expected, gradient = topic_mixture_reference(q, w, doc, alpha, beta, M, K)
        check_simplex_gradient(problem, q, expected, gradient; registered_enzyme_defect = true)
    end
end

@testset "Many Dirichlet variables keep the evaluator's size fixed" begin
    # One coordinate block for the array of Dirichlet variables, and one row batch
    # for their coordinates, whatever the number of documents.
    K, V, N = 3, 4, 240
    alpha, beta = [0.8 + k / 4 for k in 1:K], [1.2 + v / 5 for v in 1:V]
    w = [1 + (5i) % V for i in 1:N]
    batch_counts = map((3, 60)) do M
        doc = [1 + (7i) % M for i in 1:N]
        problem = logdensity_model(
            dirichlet_topic_mixture(; doc, alpha, beta, M, K); data = (; w), parameters = (:theta, :phi),
            transforms = (theta = TV.UnitSimplex(K), phi = TV.UnitSimplex(V))
        )
        @test length(problem.blocks) == 2
        if M == 60
            q = [0.5 * sin(0.7i) for i in 1:LogDensityProblems.dimension(problem)]
            expected, gradient = topic_mixture_reference(q, w, doc, alpha, beta, M, K)
            check_simplex_gradient(problem, q, expected, gradient; registered_enzyme_defect = true)
        end
        fieldcount(typeof(problem.problem.batches))
    end
    @test allequal(batch_counts)
end
