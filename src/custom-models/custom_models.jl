using TNRKit
using TensorKit
using CairoMakie
using LinearAlgebra: Hermitian

# Data and figures for the Custom Models tutorial (src/custom-models/index.ipynb).
#
# Run from the repository root with `julia -t 4 --project src/custom-models/custom_models.jl`.
# Results are stored as CSV in src/data/custom-models and only computed if they are missing: delete a
# file to recompute it. Every figure is saved in src/figures/custom-models as `<name>.svg` (dark
# theme) and `<name>_light.svg` (light theme), which is the pair nb_to_md.jl expects.

const DATA_DIR = joinpath(@__DIR__, "..", "data", "custom-models")
const FIGURE_DIR = joinpath(@__DIR__, "..", "figures", "custom-models")

# ---------------------------------------------------------------------------------------------
# Plot style: the same as in src/tnr/tnr.jl
# ---------------------------------------------------------------------------------------------

# Same colours as the Typst figures (src/typst/util.typ)
const julia_colors = ["#4063D8", "#389826", "#9558B2", "#CB3C33"]

function tutorial_theme(dark::Bool)
    fg = dark ? :white : :black
    return merge(
        Theme(
            backgroundcolor = :transparent,
            textcolor = fg,
            fontsize = 20, # large, because the docs show the 1000 px wide figures scaled down
            palette = (color = julia_colors,),
            Axis = (
                backgroundcolor = :transparent,
                xlabelsize = 24, ylabelsize = 24, titlesize = 22,
                xgridcolor = (fg, 0.15), ygridcolor = (fg, 0.15),
                leftspinecolor = fg, rightspinecolor = fg,
                bottomspinecolor = fg, topspinecolor = fg,
                xtickcolor = fg, ytickcolor = fg,
            ),
            Legend = (backgroundcolor = :transparent, framecolor = (fg, 0.3)),
        ),
        theme_latexfonts(),
    )
end

# Save the figure in both themes: FIGURE_DIR/<name>.svg (dark) and <name>_light.svg (light).
# `makefig` must create the figure (so it picks up the theme) and return it.
function save_themed(makefig, name)
    mkpath(FIGURE_DIR)
    for (dark, suffix) in ((true, ""), (false, "_light"))
        with_theme(tutorial_theme(dark)) do
            save(joinpath(FIGURE_DIR, "$(name)$(suffix).svg"), makefig())
        end
    end
    @info "Saved $(name).svg and $(name)_light.svg"
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Ashkin-Teller model
# ---------------------------------------------------------------------------------------------

# Partition function tensor of two Ising models σ and τ with bond weight
#     w = exp(J (σσ' + ττ') + U σσ'ττ').
# It only depends on the relative spins s = σσ' and t = ττ', so it is diagonal in the ℤ₂ × ℤ₂ charges
# (a, b), with eigenvalues ŵ(a, b) ≥ 0 for J, U ≥ 0. Summing over σ and τ on a site conserves the charge.
function ashkin_teller(J, U)
    I = Z2Irrep ⊠ Z2Irrep
    w(s, t) = exp(J * (s + t) + U * s * t)
    ŵ(a, b) = sum(w(s, t) * s^a * t^b for s in (1, -1), t in (1, -1)) / 4
    half_weight = Dict(I(a, b) => sqrt(max(ŵ(a, b), 0)) for a in 0:1, b in 0:1) # max: rounding errors

    V = Vect[I]((a, b) => 1 for a in 0:1, b in 0:1)
    T = zeros(Float64, V ⊗ V ← V ⊗ V)
    for (f₁, f₂) in fusiontrees(T)
        T[f₁, f₂] .= 4 * prod(c -> half_weight[c], (f₁.uncoupled..., f₂.uncoupled...))
    end
    return T
end

# The same tensor without symmetry, with an operator `O(σ, τ)` inserted on the site: an impurity
# tensor. Without an operator it is the partition function tensor.
function ashkin_teller_dense(J, U, O = (σ, τ) -> 1)
    w(s, t) = exp(J * (s + t) + U * s * t)
    charges = [(a, b) for a in 0:1 for b in 0:1]
    spins = [(σ, τ) for σ in (1, -1) for τ in (1, -1)]
    ŵ(a, b) = sum(w(s, t) * s^a * t^b for (s, t) in spins) / 4
    M = [sqrt(max(ŵ(a, b), 0)) * σ^a * τ^b for (a, b) in charges, (σ, τ) in spins] # w = Mᵀ M
    T = [
        sum(O(spins[k]...) * M[l, k] * M[d, k] * M[u, k] * M[r, k] for k in 1:4)
            for l in 1:4, d in 1:4, u in 1:4, r in 1:4
    ]
    return TensorMap(T, ℂ^4 ⊗ ℂ^4 ← ℂ^4 ⊗ ℂ^4)
end

# ⟨m²⟩ for the operator `O`, with m its average over the lattice, for L = 2^0, 2^1, ..., 2^steps.
# Needs a TNRKit with `impurity_moment`, which is not in version 0.8.0. O² = 1, so the impurity tensor
# of second order is the tensor itself.
function ashkin_teller_m2(J, U, O; χ, steps)
    T = ashkin_teller_dense(J, U)
    data = run!(ImpurityHOTRG(T, [ashkin_teller_dense(J, U, O), T]), truncrank(χ), maxiter(steps); verbosity = 0)
    return impurity_moment(data, 2; iteration = :)
end

# Ground state degeneracy with BTRG. The flow stops as soon as the degeneracy is within `tol` of 1, 2 or 4
# for two steps in a row (from step 8 on), with at most `steps` steps. Points close to a transition need
# more steps than others, but a fixed large number is not possible: about ten steps after reaching the
# ordered phase, BTRG becomes unstable and the degeneracy moves away from 4.
function ashkin_teller_gsd(J, U; χ, steps, tol = 0.01)
    scheme = BTRG(ashkin_teller(J, U))
    previous, degeneracy = 0, NaN
    for n in 1:steps
        run!(scheme, truncrank(χ), maxiter(1); verbosity = 0)
        n < 8 && continue
        degeneracy = ground_state_degeneracy(scheme)
        plateau = something(findfirst(g -> abs(degeneracy - g) < tol, (1, 2, 4)), 0)
        plateau != 0 && plateau == previous && break
        previous = plateau
    end
    return degeneracy
end

# Computes `f(x, y)` on the grid `xs` × `ys`, but only where it matters: first on every `stride`-th
# point, then the grid is refined step by step in cells whose corners differ by more than `tol`.
# Points inside the other cells get the value interpolated from the corners. The computed points are
# stored in DATA_DIR/<name>.csv after every batch, and not computed again. The file does not know
# with which settings it was made: delete it after changing those.
function refined_grid(f, name, xs, ys, header; stride, tol = 0.05)
    file = joinpath(DATA_DIR, "$(name).csv")
    key(i, j) = (round(xs[i]; digits = 6), round(ys[j]; digits = 6))
    known = Dict{Tuple{Float64, Float64}, Float64}()
    if isfile(file)
        for line in readlines(file)[2:end]
            x, y, value = parse.(Float64, split(line, ','))
            known[(x, y)] = value
        end
    end
    function compute!(points)
        todo = [p for p in unique(points) if !haskey(known, key(p...))]
        isempty(todo) && return
        for batch in Iterators.partition(todo, 200)
            values = Vector{Float64}(undef, length(batch))
            t = @elapsed Threads.@threads :greedy for k in eachindex(batch)
                values[k] = Base.invokelatest(f, key(batch[k]...)...)
            end
            for (p, value) in zip(batch, values)
                known[key(p...)] = value
            end
            mkpath(DATA_DIR)
            # Write to a temporary file first, so that a crash cannot leave a damaged file
            lines = ["$x,$y,$(known[(x, y)])" for (x, y) in sort!(collect(keys(known)))]
            write(file * ".tmp", join([join(header, ","); lines], "\n") * "\n")
            mv(file * ".tmp", file; force = true)
            @info "$name: $(length(batch)) points in $(round(t; digits = 1)) s"
            flush(stderr)
        end
    end

    grid = fill(NaN, length(xs), length(ys))
    first_step = true
    cells = [(i, j) for i in 1:stride:(length(xs) - 1), j in 1:stride:(length(ys) - 1)] |> vec
    while true
        corners(i, j) = [(i, j), (i + stride, j), (i, j + stride), (i + stride, j + stride)]
        compute!([p for c in cells for p in corners(c...)])
        refine = empty(cells)
        for (i, j) in cells
            a, b, c, d = [known[key(p...)] for p in corners(i, j)]
            if stride > 1 && maximum((a, b, c, d)) - minimum((a, b, c, d)) > tol
                push!(refine, (i, j))
                continue
            end
            for k in 0:stride, l in 0:stride
                x, y = k / stride, l / stride
                grid[i + k, j + l] = (1 - x) * (1 - y) * a + x * (1 - y) * b + (1 - x) * y * c + x * y * d
            end
        end
        isempty(refine) && return grid
        stride ÷= 2
        # In the first step also refine the neighbouring cells, in case a boundary only clips their edge
        subcells = first_step ? (-1:2) : (0:1)
        first_step = false
        cells = unique([
            (i + k * stride, j + l * stride) for (i, j) in refine for k in subcells for l in subcells
                if 1 <= i + k * stride < length(xs) && 1 <= j + l * stride < length(ys)
        ])
    end
end

χ_at = 32
steps_at = 30
Js_at = 0:0.00125:0.5
Us_at = 0:0.00125:0.7
gsd_at = refined_grid("ashkin_teller_gsd", Js_at, Us_at, ["J", "U", "gsd"]; stride = 16) do J, U
    ashkin_teller_gsd(J, U; χ = χ_at, steps = steps_at)
end

# First position where `values` rises above `level`, halfway between two of the points `xs`
function crossing(xs, values, level)
    k = findfirst(>(level), values)
    return isnothing(k) || k == 1 ? NaN : (xs[k - 1] + xs[k]) / 2
end

# Kramers-Wannier duality of the Ashkin-Teller model. It leaves the exact critical line sinh(2J) = exp(-2U)
# invariant, and maps the two Ising lines onto each other.
function ashkin_teller_dual(J, U)
    x, y = exp(-2J - 2U), exp(-4J)
    norm = 1 + 2x + y
    J_dual = -log((1 - 2x + y) / norm) / 4
    return J_dual, -log((1 - y) / norm) / 2 - J_dual
end

# There is no exact expression for the two Ising lines, so we fit a smooth function to the data. The line
# where the degeneracy changes from 1 to 2 is written as
#     exp(-2U) = sinh(2J) + (√2 - 1) exp(-2J / (√2 - 1) + c₁ t² + c₂ t³ - c₃ t² / (1 - t)),  t = J / U_potts,
# which starts in the exact point J = 0, U = log(1 + √2) / 2, is even in J there, and joins the exact
# critical line in the Potts point without crossing it. The line where it changes from 2 to 4 is its dual.
# Returns the function U(J) of the first line.
function fit_ising_line(Js, Us, gsd)
    U_potts, s = log(3) / 4, sqrt(2) - 1
    first_line = [(J, crossing(Us, gsd[i, :], 1.5)) for (i, J) in enumerate(Js)]
    second_line = [(crossing(Js, gsd[:, j], 3), U) for (j, U) in enumerate(Us) if U > 0.335]
    # Closer to the Potts point, the grid does not resolve the intermediate phase
    points = filter(((J, U),) -> J < 0.25, [first_line; [ashkin_teller_dual(J, U) for (J, U) in second_line if !isnan(J)]])

    terms(t) = [t^2, t^3, -t^2 / (1 - t)]
    # Linear least squares for the logarithm, with weights that turn its error into the error of U
    g(J, U) = exp(-2U) - sinh(2J)
    weight(J, U) = g(J, U) / (2 * exp(-2U))
    A = reduce(vcat, [weight(J, U) * terms(J / U_potts)' for (J, U) in points])
    b = [weight(J, U) * (log(g(J, U) / s) + 2J / s) for (J, U) in points]
    c = A \ b
    line(J) = -log(sinh(2J) + s * exp(-2J / s + sum(c .* terms(J / U_potts)))) / 2
    @info "Ising line: c = $(round.(c; digits = 3)), largest distance to the data $(maximum(abs(line(J) - U) for (J, U) in points))"
    return line
end

# Text on the upper side of a line through the points `p` and `q`, rotated along with the line
function label_on_line!(ax, text, p, q; color = :white, distance = 3, fontsize = 22)
    # The angle on the screen depends on the size of the axis
    angle = lift(ax.scene.viewport, ax.finallimits) do viewport, limits
        dx, dy = (q .- p) .* Tuple(viewport.widths ./ limits.widths)
        atan(dy / dx)
    end
    offset = lift(φ -> distance .* (-sin(φ), cos(φ)), angle)
    return text!(ax, p...; text, color, fontsize, offset, rotation = angle, align = (:center, :bottom))
end

# Phase diagram: ground state degeneracy as a colour map. `gsd[i, j]` belongs to `Js[i]` and `Us[j]`.
function plot_ashkin_teller(Js, Us, gsd; χ)
    fg = Makie.theme(:textcolor)[]
    disordered = fg == :white ? "#2B3131" : "#F0F0F0" # GSD = 1: close to the background
    fig = Figure(size = (760, 640))
    ax = Axis(
        fig[1, 1]; xlabel = L"J", ylabel = L"U", title = L"\text{BTRG},\; \chi = %$χ",
        xticks = 0:0.1:0.5, yticks = 0:0.1:0.7, xgridvisible = false, ygridvisible = false,
    )
    # `rasterize`: thousands of separate cells would make a large SVG, with thin lines between them
    heatmap!(
        ax, Js, Us, log2.(gsd);
        colormap = [disordered, julia_colors[1], julia_colors[4]], colorrange = (0, 2), rasterize = 4,
    )
    limits!(ax, first(Js), last(Js), first(Us), last(Us))

    # Exact critical line sinh(2J) = exp(-2U), from two decoupled Ising models to the 4-state Potts model
    U_potts = log(3) / 4
    U_line = range(0, U_potts; length = 200)
    lines!(ax, asinh.(exp.(-2 .* U_line)) ./ 2, U_line; color = fg, linewidth = 3)
    # The two Ising lines
    ising_line = fit_ising_line(Js, Us, gsd)
    first_line = [(J, ising_line(J)) for J in range(1.0e-3, 0.999 * U_potts; length = 500)]
    second_line = [ashkin_teller_dual(J, U) for (J, U) in first_line]
    lines!(ax, [(0, log(1 + sqrt(2)) / 2); first_line; (U_potts, U_potts)]; color = fg, linewidth = 3)
    lines!(ax, [second_line; (U_potts, U_potts)]; color = fg, linewidth = 3)
    scatter!(ax, [U_potts, ising_βc], [U_potts, 0]; color = fg, markersize = 16)

    label!(J, U, text; color = :white, kwargs...) = text!(ax, J, U; text, color, align = (:center, :center), kwargs...)
    for (J, U, order, g, color) in (
            (0.13, 0.2, "disordered", 1, fg), (0.11, 0.59, L"\text{only } \sigma\tau \text{ ordered}", 2, :white),
            (0.37, 0.5, L"\sigma,\, \tau \text{ and } \sigma\tau \text{ ordered}", 4, :white),
        )
        label!(J, U + 0.018, order; color, fontsize = 24)
        label!(J, U - 0.018, "GSD = $g"; color, fontsize = 20)
    end
    text!(ax, U_potts, U_potts; text = "4-state Potts", color = :white, align = (:left, :center), offset = (14, 4), fontsize = 20)
    text!(ax, ising_βc, 0; text = L"\text{Ising}^2", color = :white, align = (:left, :bottom), offset = (8, 8), fontsize = 20)
    # Central charges, resting on their line
    exact_line(J) = -log(sinh(2J)) / 2
    label_on_line!(ax, L"c = 1", (0.355, exact_line(0.355)), (0.365, exact_line(0.365)))
    label_on_line!(ax, L"c = 1/2", (0.1, ising_line(0.1)), (0.11, ising_line(0.11)))
    k = findmin(((J, U),) -> abs(U - 0.62), second_line)[2]
    label_on_line!(ax, L"c = 1/2", second_line[k], second_line[k + 1])
    return fig
end
save_themed(() -> plot_ashkin_teller(Js_at, Us_at, gsd_at; χ = χ_at), "ashkin_teller_gsd")

# ---------------------------------------------------------------------------------------------
# Ashkin-Teller model: order parameters along the line J = 0.4 U, which crosses all three phases
# ---------------------------------------------------------------------------------------------
# Computing the data needs a TNRKit newer than 0.8.0, drawing the figure from the stored data does not.

# Store the rows `compute(x)` for all `xs` in DATA_DIR/<name>.csv, every row starting with x. Only
# computed if the file does not exist: delete it after changing the settings.
function cached_rows(compute, name, xs, header)
    file = joinpath(DATA_DIR, "$(name).csv")
    if !isfile(file)
        rows = Vector{Vector{Float64}}(undef, length(xs))
        t = @elapsed Threads.@threads :greedy for k in eachindex(xs)
            rows[k] = Base.invokelatest(compute, xs[k])
        end
        mkpath(DATA_DIR)
        # Write to a temporary file first, so that a crash cannot leave a damaged file
        lines = [join([round(x; digits = 6); row], ",") for (x, row) in zip(xs, rows)]
        write(file * ".tmp", join([join(header, ","); lines], "\n") * "\n")
        mv(file * ".tmp", file; force = true)
        @info "$name: $(length(xs)) points in $(round(t; digits = 1)) s"
        flush(stderr)
    end
    return [parse.(Float64, split(line, ',')[2:end]) for line in readlines(file)[2:end]]
end

# ⟨m²⟩ of σ and of στ for the largest system, on top of the phases according to the ground state
# degeneracy `gsd` (on the grid `Js` × `Us`) along the same line J = `ratio` * U
function plot_order_parameters(Us_line, rows, Js, Us, gsd; ratio, χ, steps)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (760, 520))
    ax = Axis(
        fig[1, 1]; xlabel = L"U \; \text{(with } J = %$ratio\, U)", ylabel = L"\langle m^2 \rangle",
        title = L"\text{ImpurityHOTRG},\; \chi = %$χ,\; L = %$(2^steps)", xgridvisible = false,
        yticks = 0:0.2:1, limits = ((first(Us_line), last(Us_line)), (-0.03, 1.15)),
    )
    # Where the degeneracy changes along the line
    line = [(U, gsd[argmin(abs.(Js .- ratio * U)), j]) for (j, U) in enumerate(Us)]
    U₁, U₂ = first(U for (U, g) in line if g > 1.5), first(U for (U, g) in line if g > 3)
    vspan!(ax, [U₁, U₂], [U₂, last(Us_line)]; color = [(julia_colors[1], 0.18), (julia_colors[4], 0.18)])
    for (from, to, g) in ((first(Us_line), U₁, 1), (U₁, U₂, 2), (U₂, last(Us_line), 4))
        text!(ax, (from + to) / 2, 1.075; text = "GSD = $g", align = (:center, :center), fontsize = 20)
    end
    series = ((L"\sigma", julia_colors[4], :circle, 1), (L"\sigma\tau", julia_colors[1], :utriangle, 2))
    for (label, color, marker, k) in series
        scatterlines!(ax, Us_line, [row[k * (steps + 1)] for row in rows]; color, marker, label, markersize = 9, linewidth = 2)
    end
    axislegend(ax; position = :lc, labelsize = 24)
    return fig
end

χ_m = 16
steps_m = 10
ratio_m = 0.4
Us_m = 0.3:0.0025:0.7
header_m = ["U"; ["m2_sigma_L$(2^n)" for n in 0:steps_m]; ["m2_sigmatau_L$(2^n)" for n in 0:steps_m]]
rows_m = cached_rows("ashkin_teller_order_parameters", Us_m, header_m) do U
    [ashkin_teller_m2(ratio_m * U, U, O; χ = χ_m, steps = steps_m) for O in ((σ, τ) -> σ, (σ, τ) -> σ * τ)] |> splat(vcat)
end
save_themed("ashkin_teller_order_parameters") do
    plot_order_parameters(Us_m, rows_m, Js_at, Us_at, gsd_at; ratio = ratio_m, χ = χ_m, steps = steps_m)
end

# ---------------------------------------------------------------------------------------------
# Ashkin-Teller model: CFT data along the critical line sinh(2J) = exp(-2U), from two decoupled
# Ising models (U = 0) to the 4-state Potts model (J = U = log(3) / 4)
# ---------------------------------------------------------------------------------------------

# [c, Δ_σ, Δ_τ, Δ_στ, Δ_ε] on the critical line. The operators are the lowest ones in their charge
# sector, except for ε, which has the same charges as the identity. Compiling takes a few minutes.
function ashkin_teller_cft(U; χ, steps)
    scheme = LoopTNR(ashkin_teller(asinh(exp(-2U)) / 2, U))
    run!(scheme, truncrank(χ), maxiter(steps); verbosity = 0)
    data = CFTData(scheme)
    Δ(a, b, k) = real(data.scaling_dimensions[(Z2Irrep ⊠ Z2Irrep)(a, b)][k])
    return [real(data.central_charge), Δ(1, 0, 1), Δ(0, 1, 1), Δ(1, 1, 1), Δ(0, 0, 2)]
end

# Exact scaling dimension of ε on the critical line. Furthermore, Δ_στ = Δ_ε / 4 and Δ_σ = Δ_τ = 1/8.
exact_Δ_ε(U) = π / (2 * (π - acos(clamp((exp(4U) - 1) / 2, -1, 1))))

function plot_critical_line(Us, rows; χ, steps)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (760, 520))
    U_potts = last(Us)
    ax = Axis(
        fig[1, 1]; xlabel = L"U \; \text{(with } \sinh 2J = \mathrm{e}^{-2U})", ylabel = L"\Delta",
        title = L"\text{LoopTNR},\; \chi = %$χ,\; %$steps \text{ steps}", xgridvisible = false,
        xticks = 0:0.05:0.25, yticks = ([1 / 8, 1 / 4, 1 / 2, 1], ["1/8", "1/4", "1/2", "1"]),
        limits = ((-0.012, U_potts + 0.012), (0, 1.17)),
    )
    # The endpoints
    vlines!(ax, [0, U_potts]; color = (fg, 0.4), linestyle = :dash)
    text!(ax, 0, 1.1; text = L"\text{Ising}^2", align = (:left, :center), offset = (8, 0), fontsize = 20)
    text!(ax, U_potts, 1.1; text = "4-state Potts", align = (:right, :center), offset = (-8, 0), fontsize = 20)

    U_line = range(0, U_potts; length = 400)
    series = (
        (L"\varepsilon", julia_colors[2], :diamond, 5, exact_Δ_ε),
        (L"\sigma\tau", julia_colors[1], :utriangle, 4, U -> exact_Δ_ε(U) / 4),
        (L"\sigma", julia_colors[4], :circle, 2, U -> 1 / 8),
    )
    for (label, color, marker, k, exact) in series
        lines!(ax, U_line, exact.(U_line); color, linewidth = 2)
        scatter!(ax, Us, [row[k] for row in rows]; color, marker, label, markersize = 13)
    end
    lines!(ax, [NaN], [NaN]; color = fg, linewidth = 2, label = "exact")
    axislegend(ax; position = (0.09, 0.52), labelsize = 22)
    return fig
end

χ_c = 16
steps_c = 6
Us_c = range(0, log(3) / 4; length = 21)
header_c = ["U", "c", "Delta_sigma", "Delta_tau", "Delta_sigmatau", "Delta_epsilon"]
rows_c = cached_rows("ashkin_teller_critical_line", Us_c, header_c) do U
    ashkin_teller_cft(U; χ = χ_c, steps = steps_c)
end
save_themed(() -> plot_critical_line(Us_c, rows_c; χ = χ_c, steps = steps_c), "ashkin_teller_critical_line")

# ---------------------------------------------------------------------------------------------
# Ashkin-Teller model: more scaling dimensions along the same critical line, per charge sector
# ---------------------------------------------------------------------------------------------

# The lowest `levels` scaling dimensions with charges (0, 0), (1, 0) and (1, 1), one after the other. The
# sector (0, 1) is the same as (1, 0). Sectors with fewer levels are filled up with NaN.
function ashkin_teller_spectrum(U; χ, steps, levels)
    scheme = LoopTNR(ashkin_teller(asinh(exp(-2U)) / 2, U))
    run!(scheme, truncrank(χ), maxiter(steps); verbosity = 0)
    data = CFTData(scheme)
    return mapreduce(vcat, ((0, 0), (1, 0), (1, 1))) do (a, b)
        Δ = sort(real.(collect(data.scaling_dimensions[(Z2Irrep ⊠ Z2Irrep)(a, b)])))
        return [get(Δ, k, NaN) for k in 1:levels]
    end
end

# Exact scaling dimensions below about 2 as functions of x = Δ_ε, from the S¹/ℤ₂ orbifold of the free
# boson: n² x / 4 + m² / x plus integers for the charges (0, 0) and (1, 1), constant for (1, 0).
exact_spectrum = (
    (0, 0) => (x -> 0, x -> x, x -> 1 / x, x -> x + 1, x -> 2, x -> 4x),
    (1, 0) => (x -> 1 / 8, x -> 9 / 8),
    (1, 1) => (x -> x / 4, x -> x / 4 + 1, x -> x / 4 + 1 / x, x -> 9x / 4),
)

function plot_spectrum(Us, rows; χ, steps, levels, Δ_max = 2.1)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (1000, 520))
    U_line = range(0, last(Us); length = 400)
    colors, markers = (julia_colors[2], julia_colors[4], julia_colors[1]), (:diamond, :circle, :utriangle)
    titles = (L"(0, 0)\text{: } \varepsilon", L"(1, 0)\text{: } \sigma", L"(1, 1)\text{: } \sigma\tau")
    for (k, (_, exact)) in enumerate(exact_spectrum)
        limits = ((-0.012, last(Us) + 0.012), (-0.06, Δ_max))
        # A second axis on top, only to write the names of the endpoints above the dashed lines
        top = Axis(
            fig[1, k]; title = titles[k], limits, xaxisposition = :top, xticksvisible = false, xgridvisible = false,
            xticks = ([0, last(Us)], [L"\text{Ising}^2", L"\text{Potts}"]), xticklabelsize = 18, xticklabelpad = 4,
        )
        hideydecorations!(top)
        hidespines!(top)
        ax = Axis(
            fig[1, k]; limits, xlabel = L"U", ylabel = L"\Delta", xgridvisible = false,
            xticks = 0:0.1:0.2, yticks = ([1 / 8, 1 / 4, 1 / 2, 1, 9 / 8, 5 / 4, 2], ["1/8", "1/4", "1/2", "1", "", "5/4", "2"]),
        )
        k > 1 && hideydecorations!(ax; grid = false)
        vlines!(ax, [0, last(Us)]; color = (fg, 0.4), linestyle = :dash)
        for Δ in exact
            lines!(ax, U_line, Δ.(exact_Δ_ε.(U_line)); color = colors[k], linewidth = 2)
        end
        for l in 1:levels
            Δ = [row[(k - 1) * levels + l] for row in rows]
            scatter!(ax, Us, Δ; color = colors[k], marker = markers[k], markersize = 10)
        end
    end
    colgap!(fig.layout, 40)
    Label(fig[0, 1:3], L"\text{LoopTNR},\; \chi = %$χ,\; %$steps \text{ steps}"; fontsize = 22)
    return fig
end

levels_c = 12
header_s = ["U"; ["Delta_$(a)$(b)_$l" for (a, b) in ((0, 0), (1, 0), (1, 1)) for l in 1:levels_c]]
rows_s = cached_rows("ashkin_teller_spectrum", Us_c, header_s) do U
    ashkin_teller_spectrum(U; χ = χ_c, steps = steps_c, levels = levels_c)
end
save_themed(() -> plot_spectrum(Us_c, rows_s; χ = χ_c, steps = steps_c, levels = levels_c), "ashkin_teller_spectrum")

# ---------------------------------------------------------------------------------------------
# 3-state Potts chain
# ---------------------------------------------------------------------------------------------

# Trotter gate exp(-dt h) of the 3-state Potts chain (J = 1)
#     H = -Σ (Zᵢ† Zᵢ₊₁ + Zᵢ Zᵢ₊₁†) - g Σ (Xᵢ + Xᵢ†) - Σ (h̄ Zᵢ + h Zᵢ†)
# in the basis where X is diagonal: Z raises the ℤ₃ charge by one. The field h breaks the symmetry.
const potts_Z = [0.0 0 1; 1 0 0; 0 1 0]
const potts_X = [2.0 0 0; 0 -1 0; 0 0 -1] # X + X†
function potts_gate(g, h = 0.0; dt, symmetric = iszero(h))
    Z, 𝟙 = potts_Z, one(potts_Z)
    on_site = -g * potts_X - conj(h) * Z - h * Z'
    # kron: the last factor is the first site
    H = -kron(Z, Z') - kron(Z', Z) + (kron(𝟙, on_site) + kron(on_site, 𝟙)) / 2
    V = symmetric ? Vect[Z3Irrep](0 => 1, 1 => 1, 2 => 1) : ℂ^3
    gate = exp(-dt * Hermitian(H))
    return TensorMap(symmetric ? reshape(gate, 3, 3, 3, 3) : Array(reshape(gate, 3, 3, 3, 3)), V ⊗ V ← V ⊗ V)
end

# One gate tensor covers 2 sites and an imaginary time dt. Stacking 2^n of them makes the tensor
# isotropic: the velocity is 3√3/2 at the critical point, so 2^n dt = 0.8 gives the modular parameter 1.04i.
dt_p = 0.025
stacks_p = 5
function potts_tensor(g, h = 0.0; χ, dt = dt_p, stacks = stacks_p, symmetric = iszero(h))
    T = gate_to_tensor(potts_gate(g, h; dt, symmetric))
    return vertical_stack_exp(T, stacks, truncrank(χ))
end

# Ground state degeneracy, as for the Ashkin-Teller model but with the plateaus 1, 2 and 3
function potts_gsd(g, h; χ, steps, tol = 0.01, symmetric = false)
    scheme = BTRG(potts_tensor(g, h; χ, symmetric))
    previous, degeneracy = 0, NaN
    for n in 1:steps
        run!(scheme, truncrank(χ), maxiter(1); verbosity = 0)
        n < 8 && continue
        degeneracy = ground_state_degeneracy(scheme)
        plateau = something(findfirst(k -> abs(degeneracy - k) < tol, (1, 2, 3)), 0)
        plateau != 0 && plateau == previous && break
        previous = plateau
    end
    return degeneracy
end

# Transition point g_c(h) between GSD = 2 and GSD = 1 for h < 0, by bisection
function potts_critical_g(h; χ, steps, width)
    lower, upper = 0.9, 1.6
    while upper - lower > width
        g = (lower + upper) / 2
        potts_gsd(g, h; χ, steps) > 1.5 ? (lower = g) : (upper = g)
    end
    return (lower + upper) / 2
end

gs_p = 0:0.0125:2
hs_p = -2:0.0125:1
χ_p = 16
gsd_p = refined_grid("potts_gsd", gs_p, hs_p, ["g", "h", "gsd"]; stride = 16) do g, h
    potts_gsd(g, h; χ = χ_p, steps = 30)
end
# The computation takes about 20 minutes
hs_line = -[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 1.75, 2, 3, 5]
line_p = cached_rows("potts_ising_line", hs_line, ["h", "g_c"]) do h
    [potts_critical_g(h; χ = 24, steps = 30, width = 1.0e-4)]
end

# Phase diagram: the ground state degeneracy on the grid `gs` × `hs`, with the Ising line through the
# points `line` = [(h, g_c)]
function plot_potts_gsd(gs, hs, gsd, line; χ)
    fg = Makie.theme(:textcolor)[]
    disordered = fg == :white ? "#2B3131" : "#F0F0F0"
    fig = Figure(size = (760, 640))
    ax = Axis(
        fig[1, 1]; xlabel = L"g", ylabel = L"h", title = L"\text{BTRG},\; \chi = %$χ",
        xticks = 0:0.5:2, yticks = -2:0.5:1, xgridvisible = false, ygridvisible = false,
    )
    # GSD = 3 only occurs on the line h = 0, which is drawn separately below
    heatmap!(ax, gs, hs, min.(gsd, 2); colormap = [disordered, julia_colors[1]], colorrange = (1, 2), rasterize = 4)
    limits!(ax, first(gs), last(gs), first(hs), last(hs))
    lines!(ax, [0, 1], [0, 0]; color = julia_colors[4], linewidth = 6)
    lines!(ax, [(1, 0); [(g, h) for (h, g) in line if h >= first(hs)]]; color = fg, linewidth = 3)
    scatter!(ax, 1, 0; color = fg, markersize = 16)
    label!(g, h, text; kwargs...) = text!(ax, g, h; text, align = (:center, :center), fontsize = 20, kwargs...)
    label!(0.5, 0.6, L"\text{state } 0"; fontsize = 24)
    label!(0.5, 0.48, "GSD = 1")
    label!(0.55, -1.0, L"\text{states } 1 \text{ and } 2"; fontsize = 24, color = :white)
    label!(0.55, -1.12, "GSD = 2"; color = :white)
    label!(1.65, -1.0, "disordered"; fontsize = 24)
    label!(1.65, -1.12, "GSD = 1")
    text!(ax, 0.5, 0; text = "GSD = 3", color = julia_colors[4], align = (:center, :bottom), offset = (0, 6), fontsize = 20)
    text!(ax, 1, 0; text = rich("3-state Potts, ", rich("c"; font = :italic), " = 4/5"), align = (:left, :bottom), offset = (10, 6), fontsize = 22)
    # Resting on the line; it goes down, so from the lower to the upper point
    k = findfirst(((h, g),) -> h <= -1, line)
    label_on_line!(ax, L"\text{Ising},\; c = 1/2", reverse(line[k]), reverse(line[k - 1]); color = fg, distance = 6)
    return fig
end
save_themed(() -> plot_potts_gsd(gs_p, hs_p, gsd_p, [(h, row[1]) for (h, row) in zip(hs_line, line_p)]; χ = χ_p), "potts_gsd")

# ---------------------------------------------------------------------------------------------
# 3-state Potts chain: order parameters
# ---------------------------------------------------------------------------------------------

# Computing the data needs a TNRKit newer than 0.8.0, drawing the figures from the stored data does not.

# Tensors of the Potts chain with an operator on one site: the product of the four pieces of the gate
# as in `gate_to_tensor`, with `O` on the world line of the first site. The operators are stacked together
# with the tensor, and end up in one time slice of every isotropic tensor.
function potts_impurities(g, h, operators; χ, dt = dt_p, stacks = stacks_p)
    gate = potts_gate(g, h; dt, symmetric = false)
    trunc = truncerror(; rtol = 1.0e-8)
    s1, s3 = TNRKit.SVD12(permute(gate, ((1, 3), (2, 4))), trunc)
    s2, s4 = TNRKit.SVD12(gate, trunc)
    tensors = map(operators) do O
        o = TensorMap(collect(O), ℂ^3 ← ℂ^3)
        @tensor T[-1 -2; -3 -4] := s3[-1 a b] * o[a2; a] * s4[-2 a2 d] * s2[b c -3] * s1[d c -4]
    end
    T = gate_to_tensor(gate)
    for _ in 1:stacks
        Ux, = TNRKit._get_hotrg_xproj(T, T, truncrank(χ))
        tensors = map(S -> TNRKit._step_hotrg_y(S, T, Ux), tensors)
        T = TNRKit._step_hotrg_y(T, T, Ux)
    end
    return T, tensors
end

# ⟨|m|²⟩ at h = 0, with m the average of Z over the lattice, for blocks of 1, 2, 4, ... tensors.
# Z Z† = 1, so the tensor with both operators is the tensor itself.
function potts_m2(g; χ, steps)
    T, (S, S̄) = potts_impurities(g, 0.0, (potts_Z, potts_Z'); χ)
    data = run!(ImpurityHOTRG(T, S, S̄, T), truncrank(χ), maxiter(steps); verbosity = 0)
    return real.(impurity_moment(data, (1, 1); iteration = :))
end

# ⟨Z⟩ in a complex field h
function potts_Z_expectation(g, h; χ, steps)
    T, (S, S̄) = potts_impurities(g, h, (potts_Z, potts_Z'); χ)
    data = run!(ImpurityHOTRG(T, S, S̄, T), truncrank(χ), maxiter(steps); verbosity = 0)
    return complex(impurity_moment(data, (1, 0); iteration = steps))
end

# ⟨|m|²⟩ against g, and against the distance to the critical point on logarithmic axes
function plot_potts_m2(gs, rows; χ, L)
    fg = Makie.theme(:textcolor)[]
    m2 = last.(rows)
    fig = Figure(size = (1000, 480))
    ax = Axis(
        fig[1, 1]; xlabel = L"g", ylabel = L"\langle |m|^2 \rangle", xgridvisible = false,
        yticks = 0:0.2:1, limits = ((first(gs), last(gs)), (-0.03, 1.15)),
    )
    vspan!(ax, first(gs), 1; color = (julia_colors[4], 0.18))
    for (from, to, g) in ((first(gs), 1, 3), (1, last(gs), 1))
        text!(ax, (from + to) / 2, 1.075; text = "GSD = $g", align = (:center, :center), fontsize = 20)
    end
    scatterlines!(ax, gs, m2; color = julia_colors[4], markersize = 9, linewidth = 2)
    ax = Axis(
        fig[1, 2]; xlabel = L"1 - g", ylabel = L"\langle |m|^2 \rangle", xscale = log10, yscale = log10,
        xticks = ([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"]), yticks = ([0.3, 0.5, 0.7, 1], ["0.3", "0.5", "0.7", "1"]),
    )
    ordered = [(1 - g, m) for (g, m) in zip(gs, m2) if g < 0.995]
    # The exponent 2β = 2/9 is exact, only the prefactor is fitted
    near = filter(((x, m),) -> 0.02 < x < 0.08, ordered)
    A = exp(sum(log(m) - 2 / 9 * log(x) for (x, m) in near) / length(near))
    x = [minimum(first.(ordered)), 1.0]
    lines!(ax, x, A .* x .^ (2 / 9); color = fg, linewidth = 2, linestyle = :dash, label = L"\propto (1 - g)^{2/9}")
    scatter!(ax, ordered; color = julia_colors[4], markersize = 9)
    axislegend(ax; position = :rb, labelsize = 22)
    Label(fig[0, 1:2], L"\text{ImpurityHOTRG},\; \chi = %$χ,\; L = %$L"; fontsize = 22)
    return fig
end

χ_pm = 16
steps_pm = 12
gs_pm = [0.5:0.02:0.88; 0.9:0.005:1.05; 1.06:0.02:1.3]
rows_pm = cached_rows("potts_order_parameter", gs_pm, ["g"; ["m2_$n" for n in 0:steps_pm]]) do g
    potts_m2(g; χ = χ_pm, steps = steps_pm)
end
# One tensor covers two sites
save_themed(() -> plot_potts_m2(gs_pm, rows_pm; χ = χ_pm, L = 2^(steps_pm + 1)), "potts_order_parameter")

# ---------------------------------------------------------------------------------------------
# 3-state Potts chain: CFT data
# ---------------------------------------------------------------------------------------------

# Store the rows of numbers that `compute()` returns in DATA_DIR/<name>.csv. Only computed if the file
# does not exist: delete it after changing the settings.
function cached_table(compute, name, header)
    file = joinpath(DATA_DIR, "$(name).csv")
    if !isfile(file)
        t = @elapsed rows = Base.invokelatest(compute)
        mkpath(DATA_DIR)
        # Write to a temporary file first, so that a crash cannot leave a damaged file
        write(file * ".tmp", join([join(header, ","); [join(row, ",") for row in rows]], "\n") * "\n")
        mv(file * ".tmp", file; force = true)
        @info "$(name).csv: computed in $(round(t; digits = 1)) s"
        flush(stderr)
    end
    return [parse.(Float64, split(line, ',')) for line in readlines(file)[2:end]]
end

# Rows [charge, Δ, s] at the critical point
function potts_conformal_tower(; χ, steps)
    scheme = LoopTNR(potts_tensor(1.0; χ))
    run!(scheme, truncrank(χ), maxiter(steps); verbosity = 0)
    data = CFTData(scheme; shape = [1, 8, 1], trunc = truncrank(16))
    @info "Potts chain: central charge $(data.central_charge)"
    return [[charge, real(x), imag(x)] for charge in 0:2 for x in data.scaling_dimensions[Z3Irrep(charge)]]
end

# States of the 3-state Potts CFT. The Virasoro character of the primary h_{r,s} of the minimal model with
# c = 4/5 gives the number of descendants at every level.
potts_h(r, s) = ((6r - 5s)^2 - 1) // 120
function virasoro_levels(r, s; levels = 6)
    counts = zeros(Int, levels + 1)
    for k in -2:2, (sign, a) in ((1, 6r - 5s), (-1, 6r + 5s))
        n = ((60k + a)^2 - (6r - 5s)^2) ÷ 120
        n <= levels && (counts[n + 1] += sign)
    end
    for m in 1:levels, n in m:levels # divide by ∏ (1 - q^m)
        counts[n + 1] += counts[n - m + 1]
    end
    return counts
end
# Primary fields (left, right) per ℤ₃ charge
const potts_primaries = let I = (1, 1), ε = (2, 1), ε′ = (3, 1), Y = (4, 1), σ = (2, 3), σ′ = (1, 3)
    (neutral = [(I, I), (ε, ε), (ε′, ε′), (Y, Y), (I, Y), (Y, I), (ε, ε′), (ε′, ε)], charged = [(σ, σ), (σ′, σ′)])
end
function potts_exact_tower(primaries; Δmax)
    tower = Dict{Tuple{Rational{Int}, Int}, Int}()
    for (left, right) in primaries
        h, h̄ = potts_h(left...), potts_h(right...)
        for (n, a) in enumerate(virasoro_levels(left...)), (m, b) in enumerate(virasoro_levels(right...))
            state = (h + h̄ + n + m - 2, Int(h - h̄) + n - m)
            a * b > 0 && state[1] <= Δmax && (tower[state] = get(tower, state, 0) + a * b)
        end
    end
    return tower
end

function plot_potts_tower(rows; χ, Δmax = 3.3)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (1000, 640))
    sectors = (
        ("charge 0", potts_primaries.neutral, julia_colors[1], :circle, [0], [(0, L"1"), (4 // 5, L"\varepsilon"), (14 // 5, L"\varepsilon'")]),
        ("charges 1 and 2", potts_primaries.charged, julia_colors[4], :utriangle, [1, 2], [(2 // 15, L"\sigma"), (4 // 3, L"\sigma'")]),
    )
    for (k, (title, primaries, color, marker, charges, names)) in enumerate(sectors)
        exact = potts_exact_tower(primaries; Δmax)
        ticks = sort(unique(first.(keys(exact))))
        ax = Axis(
            fig[1, k]; title, xlabel = L"\text{conformal spin } s", ylabel = k == 1 ? L"\text{scaling dimension } \Delta" : "",
            xticks = -3:3, yticks = (Float64.(ticks), [Δ.den == 1 ? "$(Δ.num)" : "$(Δ.num)/$(Δ.den)" for Δ in ticks]),
            limits = ((-3.7, 3.7), (-0.2, Δmax)),
        )
        scatter!(
            ax, [(s, Float64(Δ)) for (Δ, s) in keys(exact)];
            marker, markersize = 20, color = :transparent, strokecolor = (fg, 0.7), strokewidth = 1.2,
        )
        for ((Δ, s), degeneracy) in exact
            degeneracy > 1 || continue
            side = s > 0 ? -1 : 1
            text!(ax, s, Float64(Δ); text = L"\times %$degeneracy", align = (s > 0 ? :right : :left, :center), offset = (14 * side, 0), fontsize = 18)
        end
        # The charges 1 and 2 are related by Z ↔ Z†: draw them next to each other
        for q in charges
            shift = length(charges) == 1 ? 0 : 0.07 * (2q - 3)
            points = [(s + shift, Δ) for (charge, Δ, s) in rows if charge == q && Δ <= Δmax]
            scatter!(ax, points; color, marker, markersize = 10)
        end
        for (Δ, name) in names
            text!(ax, 0, Float64(Δ); text = name, align = (:right, :center), offset = (-16, 0), fontsize = 24)
        end
    end
    Label(fig[0, 1:2], L"\text{LoopTNR},\; \chi = %$χ"; fontsize = 22)
    return fig
end

χ_pt = 16
rows_pt = cached_table("potts_conformal_tower", ["charge", "delta", "spin"]) do
    potts_conformal_tower(; χ = χ_pt, steps = 6)
end
save_themed(() -> plot_potts_tower(rows_pt; χ = χ_pt), "potts_conformal_tower")

# ---------------------------------------------------------------------------------------------
# 3-state Potts chain: Trotter error
# ---------------------------------------------------------------------------------------------

# Error of the ground state energy per site at g = 1 against the size of the Trotter step
const potts_energy = -(4 / 3 + 2 * sqrt(3) / π)
function plot_potts_trotter_error(rows)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (760, 520))
    ax = Axis(
        fig[1, 1]; xlabel = L"\Delta\tau", ylabel = L"|e_0 - e_0^{\text{exact}}|", title = L"\text{BTRG},\; g = 1,\; h = 0", xscale = log10, yscale = log10,
        xticks = ([0.4 / 2^n for n in 0:6], string.([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625])),
        yticks = LogTicks(-6:-1),
    )
    dts = [0.4, 0.4 / 2^6]
    lines!(ax, dts, 0.0212 .* (dts ./ 0.4) .^ 2; color = fg, linestyle = :dash, linewidth = 2, label = L"\propto \Delta\tau^2")
    for (χ, color, marker) in zip((16, 24, 32), julia_colors[[1, 2, 4]], (:circle, :utriangle, :diamond))
        points = [(dt, abs(e - potts_energy)) for (x, dt, e) in rows if x == χ]
        scatterlines!(ax, points; color, marker, markersize = 13, label = L"\chi = %$χ")
    end
    axislegend(ax; position = :rb, labelsize = 22)
    return fig
end

rows_pe = cached_table("potts_trotter_error", ["chi", "dt", "energy"]) do
    map([(χ, n) for χ in (16, 24, 32) for n in 1:7]) do (χ, n)
        dt = 0.8 / 2^n # the stacked tensor always covers 2 sites and an imaginary time 0.8
        data = run!(BTRG(potts_tensor(1.0; χ, dt, stacks = n)), truncrank(χ), maxiter(25); verbosity = 0)
        [χ, dt, free_energy(data, 1.0) / (2 * 0.8)]
    end
end
save_themed(() -> plot_potts_trotter_error(rows_pe), "potts_trotter_error")

# ---------------------------------------------------------------------------------------------
# 3-state Potts chain: central charge along the RG flow
# ---------------------------------------------------------------------------------------------

# The gate for real h with charge conjugation Z ↔ Z† as ℤ₂ symmetry, in the basis |0⟩, |1⟩ + |2⟩ (even) and
# |1⟩ - |2⟩ (odd), with |q⟩ the eigenstates of X. This symmetry survives in the field h.
function potts_gate_conjugation(g, h; dt)
    W = [1 0 0; 0 1/√2 1/√2; 0 1/√2 -1/√2]
    gate = reshape(convert(Array, potts_gate(g, h; dt, symmetric = false)), 9, 9)
    V = Vect[Z2Irrep](0 => 2, 1 => 1)
    return TensorMap(reshape(kron(W, W)' * gate * kron(W, W), 3, 3, 3, 3), V ⊗ V ← V ⊗ V)
end

# Central charge after every step of LoopTNR, for critical points `points` = [(g, h)]. The rows [h, step, c] are
# stored after every step. If the computation is interrupted, only the last unfinished point is repeated.
function potts_central_charge_flow(points; χ, steps)
    file = joinpath(DATA_DIR, "potts_central_charge_flow.csv")
    rows = isfile(file) ? [parse.(Float64, split(line, ',')) for line in readlines(file)[2:end]] : Vector{Float64}[]
    for (g, h) in points
        count(row -> row[1] == h, rows) > steps && continue
        filter!(row -> row[1] != h, rows)
        T = vertical_stack_exp(gate_to_tensor(potts_gate_conjugation(g, h; dt = dt_p)), stacks_p, truncrank(χ))
        scheme = LoopTNR(T)
        for step in 0:steps
            t = @elapsed begin
                step > 0 && run!(scheme, truncrank(χ), maxiter(1); finalize_beginning = false, verbosity = 0)
                c = real(CFTData(scheme).central_charge)
            end
            push!(rows, [h, step, c])
            write(file * ".tmp", join(["h,step,c"; join.(rows, ",")], "\n") * "\n")
            mv(file * ".tmp", file; force = true)
            @info "h = $h, step $step: c = $c ($(round(t; digits = 1)) s)"
            flush(stderr)
        end
    end
    return rows
end

function plot_potts_flow(hs, rows; χ)
    fig = Figure(size = (760, 520))
    fg = Makie.theme(:textcolor)[]
    ax = Axis(
        fig[1, 1]; xlabel = L"\text{step}", ylabel = L"c", title = L"\text{LoopTNR},\; \chi = %$χ", xgridvisible = false,
        yticks = ([0.5, 0.6, 0.7, 0.8], ["1/2", "0.6", "0.7", "4/5"]), xticks = 0:2:20,
    )
    hlines!(ax, [0.5, 0.8]; color = (fg, 0.6), linestyle = :dash)
    for (h, color, marker) in zip(hs, [julia_colors[4], "#E8890C", julia_colors[3], julia_colors[1], julia_colors[2]], (:circle, :dtriangle, :rect, :utriangle, :diamond))
        points = [(step, c) for (x, step, c) in rows if x == h]
        scatterlines!(ax, points; color, marker, markersize = 12, linewidth = 2, label = L"h = %$(isinteger(h) ? Int(h) : h)")
    end
    axislegend(ax; position = (0.98, 0.55), labelsize = 20)
    return fig
end

# The Potts point h = 0, and points on the Ising line
χ_pc = 16
steps_pc = 14
hs_pc = [0.0, -1.0, -0.1, -0.01, -0.001]
points_pc = [(h == 0 ? 1.0 : line_p[findfirst(==(h), hs_line)][1], h) for h in hs_pc]
rows_pc = potts_central_charge_flow(points_pc; χ = χ_pc, steps = steps_pc)
save_themed(() -> plot_potts_flow(sort(hs_pc; rev = true), rows_pc; χ = χ_pc), "potts_central_charge_flow")

# ---------------------------------------------------------------------------------------------
# 3-state Potts chain: a figure that is not finished yet. Its data do not exist, so running this part starts
# a long computation: it is at the end, such that all other figures are drawn first.
# ---------------------------------------------------------------------------------------------

# ⟨Z⟩ in the plane of complex fields, one disk per value of g. The colour is the phase and the brightness
# the absolute value. `Z[k][i, j]` belongs to the k-th g, the radius rs[i] and the angle φs[j] (in degrees) of
# one sextant 0 < φ < 60: the other angles follow from the ℤ₃ symmetry and Z ↔ Z†.
function plot_potts_field(gs, rs, φs, Z; χ)
    fg = Makie.theme(:textcolor)[]
    background = fg == :white ? RGBf(0.12, 0.14, 0.14) : RGBf(1, 1, 1)
    dr, dφ = step(rs), step(φs)
    # Cyclic colours: the three states are blue, red and green
    states = [Makie.to_color(julia_colors[k]) for k in (1, 4, 2)]
    function color(z)
        θ = mod(rad2deg(angle(z)), 360) / 120
        k, x = floor(Int, θ), θ - floor(θ)
        a, b = states[mod1(k + 1, 3)], states[mod1(k + 2, 3)]
        mix(a, b, x) = RGBf((1 - x) * a.r + x * b.r, (1 - x) * a.g + x * b.g, (1 - x) * a.b + x * b.b)
        return mix(background, mix(a, b, x), clamp(abs(z), 0, 1))
    end
    fig = Figure(size = (1000, 470))
    for (k, g) in enumerate(gs)
        ax = Axis(
            fig[1, k]; aspect = DataAspect(), title = L"g = %$g", xlabel = L"\text{Re}\, h", ylabel = k == 1 ? L"\text{Im}\, h" : "",
            xticks = -1:0.5:1, yticks = -1:0.5:1, xgridvisible = false, ygridvisible = false, limits = (-1.08, 1.08, -1.08, 1.08),
        )
        polygons, colors = Vector{Point2f}[], RGBf[]
        for n in 0:2, mirror in (false, true), (i, r) in enumerate(rs), (j, φ) in enumerate(φs)
            z = (mirror ? conj : identity)(Z[k][i, j]) * cispi(2n / 3)
            center = (mirror ? -φ : φ) + 120n
            r₁, r₂ = r - 0.5dr, r + 0.5dr
            angles = range(center - 0.5dφ, center + 0.5dφ; length = 4)
            push!(polygons, [[Point2f(r₂ .* reverse(sincosd(a))) for a in angles]; [Point2f(r₁ .* reverse(sincosd(a))) for a in reverse(angles)]])
            push!(colors, color(z))
        end
        poly!(ax, polygons; color = colors, strokecolor = colors, strokewidth = 0.4, rasterize = 4)
    end
    # Colour wheel for ⟨Z⟩
    ax = Axis(fig[1, length(gs) + 1]; aspect = DataAspect(), title = L"\langle Z \rangle", limits = (-1.35, 1.35, -1.35, 1.35), width = 130)
    hidedecorations!(ax)
    hidespines!(ax)
    x = range(-1, 1; length = 201)
    image!(ax, -1 .. 1, -1 .. 1, [abs(a + im * b) <= 1 ? RGBAf(color(a + im * b), 1) : RGBAf(0, 0, 0, 0) for a in x, b in x])
    arc!(ax, Point2f(0), 1, 0, 2π; color = fg)
    for (n, name) in enumerate((L"1", L"\omega", L"\omega^2"))
        text!(ax, 1.2 .* reverse(sincosd(120 * (n - 1)))...; text = name, align = (:center, :center), fontsize = 22)
    end
    Label(fig[0, 1:length(gs)], L"\text{ImpurityHOTRG},\; \chi = %$χ"; fontsize = 22)
    return fig
end

χ_pf = 12
steps_pf = 8
gs_pf = [0.7, 1.2, 1.7]
rs_pf = 0.025:0.05:0.975
φs_pf = 2.5:5:57.5
points_pf = [(g, r, φ) for φ in φs_pf, r in rs_pf, g in gs_pf]
rows_pf = cached_rows("potts_field", 1:length(points_pf), ["n", "g", "abs_h", "phase_h", "re_Z", "im_Z"]) do n
    g, r, φ = points_pf[Int(n)]
    Z = potts_Z_expectation(g, r * cispi(φ / 180); χ = χ_pf, steps = steps_pf)
    [g, r, φ, real(Z), imag(Z)]
end
Z_pf = permutedims(reshape([complex(row[4], row[5]) for row in rows_pf], size(points_pf)), (2, 1, 3))
save_themed(() -> plot_potts_field(gs_pf, rs_pf, φs_pf, eachslice(Z_pf; dims = 3); χ = χ_pf), "potts_field")
