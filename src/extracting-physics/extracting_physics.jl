using TNRKit
using TensorKit
using CairoMakie
using LinearAlgebra: diag

# Data and figures for the Extracting Physics tutorial (src/extracting-physics/index.ipynb).
#
# Run from the repository root with `julia --project src/extracting-physics/extracting_physics.jl`.
# Results are stored as CSV in src/data/extracting-physics and only computed if the file is missing:
# delete a file to recompute it. Every figure is saved in src/figures/extracting-physics as `<name>.svg`
# (dark theme) and `<name>_light.svg` (light theme), which is the pair nb_to_md.jl expects.

const DATA_DIR = joinpath(@__DIR__, "..", "data", "extracting-physics")
const FIGURE_DIR = joinpath(@__DIR__, "..", "figures", "extracting-physics")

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
# Stored data
# ---------------------------------------------------------------------------------------------

# One line per β in DATA_DIR/<name>.csv: β, followed by the values of `compute(β)`. Every line is
# saved as soon as it is computed, and stored lines are not computed again. The file does not know
# with which settings (χ, number of steps) it was made: delete it after changing those.
function cached_rows(compute, name, βs, header)
    file = joinpath(DATA_DIR, "$(name).csv")
    rows = Dict{Float64, String}()
    if isfile(file)
        for line in readlines(file)[2:end]
            rows[parse(Float64, first(split(line, ',')))] = line
        end
    end
    for β in βs
        haskey(rows, β) && continue
        t = @elapsed values = Base.invokelatest(compute, β)
        rows[β] = join([β; values], ",")
        mkpath(DATA_DIR)
        # Write to a temporary file first, so that a crash cannot leave a damaged file
        write(file * ".tmp", join([join(header, ","); [rows[k] for k in sort!(collect(keys(rows)))]], "\n") * "\n")
        mv(file * ".tmp", file; force = true)
        @info "$name: β = $β, $(round(t; digits = 1)) s"
        flush(stderr)
    end
    return [parse.(Float64, split(rows[β], ',')[2:end]) for β in βs]
end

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

# ---------------------------------------------------------------------------------------------
# Magnetization squared and Binder cumulant at h = 0
# ---------------------------------------------------------------------------------------------
# Computing the data needs a TNRKit with `impurity_moment` and `binder_cumulant`, which are not in
# version 0.8.0. Drawing the figure from the stored data works with 0.8.0 as well.

# ⟨m²⟩ and the Binder cumulant for L = 2^0, 2^1, ..., 2^steps: one run gives all sizes
function m2_and_binder(β; χ, steps)
    T = classical_ising(Trivial, β)
    S = [classical_ising_impurity(β; order = k) for k in 1:4]
    data = run!(ImpurityHOTRG(T, S), truncrank(χ), maxiter(steps); verbosity = 0)
    return [impurity_moment(data, 2; iteration = :); binder_cumulant(data; iteration = :)]
end

# Spontaneous magnetization squared of the infinite system (Onsager, Yang)
m2_exact(β) = β > ising_βc ? (1 - sinh(2β)^-4)^(1 / 4) : 0.0

# ⟨m²⟩ (left) and Binder cumulant (right) against β, one colour per system size L = 2^n
function plot_magnetization(βs, rows; ns, steps)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (1000, 480))
    xlabel, xticks = L"\beta", 0.40:0.02:0.48
    ax_m = Axis(fig[1, 1]; xlabel, xticks, ylabel = L"\langle m^2 \rangle", limits = (nothing, (-0.03, 1)))
    ax_U = Axis(fig[1, 2]; xlabel, xticks, ylabel = L"\text{Binder cumulant } U_L", limits = (nothing, (-0.03, 0.7)))
    for ax in (ax_m, ax_U)
        vlines!(ax, ising_βc; color = (fg, 0.4), linestyle = :dash)
    end
    for (n, color) in zip(ns, julia_colors)
        label = L"L = %$(2^n)"
        scatterlines!(ax_m, βs, [row[n + 1] for row in rows]; color, label, markersize = 7)
        scatterlines!(ax_U, βs, [row[steps + 1 + n + 1] for row in rows]; color, label, markersize = 7)
    end
    fine = range(first(βs), last(βs); length = 1000)
    lines!(ax_m, fine, m2_exact.(fine); color = fg, label = L"L = \infty \text{ (exact)}")
    Legend(fig[0, 1:2], ax_m; orientation = :horizontal, framevisible = false)
    return fig
end

χ_m = 16
steps_m = 10
βs_m = collect(0.40:0.002:0.48)
header_m = ["beta"; ["m2_L$(2^n)" for n in 0:steps_m]; ["binder_L$(2^n)" for n in 0:steps_m]]
rows_m = cached_rows(β -> m2_and_binder(β; χ = χ_m, steps = steps_m), "magnetization_binder", βs_m, header_m)
save_themed(() -> plot_magnetization(βs_m, rows_m; ns = 2:2:8, steps = steps_m), "magnetization_binder")

# ---------------------------------------------------------------------------------------------
# Phase diagram: magnetization against β and h
# ---------------------------------------------------------------------------------------------
# Computing the data needs a TNRKit newer than 0.8.0, as above.

# ⟨m⟩ in a magnetic field, after `steps` steps
function magnetization(β, h; χ, steps)
    T = classical_ising(Trivial, β; h)
    S₁ = classical_ising_impurity(β; h)
    data = run!(ImpurityHOTRG(T, S₁), truncrank(χ), maxiter(steps); verbosity = 0)
    return impurity_moment(data, 1)
end

# ⟨m⟩ as a colour map. `m[i, j]` belongs to `βs[i]` and `hs[j]`, with `hs` symmetric around 0.
function plot_phase_diagram(βs, hs, m)
    fg = Makie.theme(:textcolor)[]
    middle = fg == :white ? "#2B3131" : "#F7F7F7" # m = 0: close to the background
    fig = Figure(size = (760, 480))
    ax = Axis(fig[1, 1]; xlabel = L"\beta", ylabel = L"h", xgridvisible = false, ygridvisible = false)
    # `rasterize`: thousands of separate cells would make a large SVG, with thin lines between them
    hm = heatmap!(
        ax, βs, hs, m;
        colormap = [julia_colors[1], middle, julia_colors[4]], colorrange = (-1, 1), rasterize = 4,
    )
    # First-order transition line, which ends in the critical point
    βmax = last(βs) + step(βs) / 2
    lines!(ax, [ising_βc, βmax], [0, 0]; color = fg, linewidth = 2.5)
    scatter!(ax, [ising_βc], [0]; color = fg, markersize = 14)
    text!(ax, ising_βc, 0; text = L"\beta_c", align = (:right, :center), offset = (-12, 0), fontsize = 24, color = fg)
    limits!(ax, first(βs) - step(βs) / 2, βmax, first(hs) - step(hs) / 2, last(hs) + step(hs) / 2)
    Colorbar(fig[1, 2], hm; label = L"\langle m \rangle", labelsize = 24, ticks = -1:0.5:1, tickcolor = fg, spinewidth = 1,
        topspinecolor = fg, bottomspinecolor = fg, leftspinecolor = fg, rightspinecolor = fg)
    return fig
end

# Only h > 0 is computed: ⟨m⟩ is odd in h. h = 0 itself is not on the grid, because ⟨m⟩ jumps there.
χ_phase = 8
steps_phase = 25
βs_phase = 0.30:0.005:0.60
hs_phase = -0.09875:0.0025:0.09875
hs_positive = [h for h in hs_phase if h > 0]
rows_phase = cached_rows("phase_diagram", collect(βs_phase), ["beta"; ["m_h$(round(h; digits = 5))" for h in hs_positive]]) do β
    [magnetization(β, h; χ = χ_phase, steps = steps_phase) for h in hs_positive]
end
m_positive = reduce(hcat, rows_phase)' # one row per β
m_phase = [-reverse(m_positive; dims = 2) m_positive]
save_themed(() -> plot_phase_diagram(βs_phase, hs_phase, m_phase), "phase_diagram")

# ---------------------------------------------------------------------------------------------
# Ground state degeneracy (GSD)
# ---------------------------------------------------------------------------------------------

# Normalize the tensors as usual, then return the GSD. TNRKit's `GSDegeneracy_Finalizer` does the
# same, but only works for BTRG in version 0.8.0.
function gsd!(scheme)
    TNRKit.finalize!(scheme)
    return ground_state_degeneracy(scheme)
end

# GSD at every step, starting with the initial tensors (step 0)
function gsd_flow(scheme, β; χ, steps)
    return run!(scheme(classical_ising(β)), truncrank(χ), maxiter(steps), Finalizer(gsd!, Float64); verbosity = 0)
end

# exp(entropy) of the exact spectrum λₙ ∝ exp(-2πΔₙ) of the Ising CFT on a square torus
const gsd_critical = 1.8963138961892685

# GSD against the RG step, one line per inverse temperature: `rows[i]` belongs to `βs[i]`
function plot_gsd(βs, rows; name, χ)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (760, 480))
    ax = Axis(
        fig[1, 1]; xlabel = "RG step", ylabel = "ground state degeneracy", yticks = 1:0.25:2,
        limits = (nothing, (0.95, 2.05)), title = L"\text{%$name},\; \chi = %$χ",
    )
    hlines!(ax, gsd_critical; color = (fg, 0.6), linestyle = :dash, label = "Ising CFT")
    for (β, row, color) in zip(βs, rows, (julia_colors[1], fg, julia_colors[4]))
        label = β == Float64(ising_βc) ? L"\beta = \beta_c" : L"\beta = %$β"
        scatterlines!(ax, 0:(length(row) - 1), row; color, label, markersize = 8)
    end
    Legend(fig[0, 1], ax; orientation = :horizontal, framevisible = false)
    return fig
end

# LoopTNR, because it stays on the critical plateau: with TRG and BTRG the value at βc drifts away
# after about ten steps, also at χ = 24
χ_gsd = 12
steps_gsd = 30
βs_gsd = [0.42, Float64(ising_βc), 0.46]
rows_gsd = cached_rows(
    β -> gsd_flow(LoopTNR, β; χ = χ_gsd, steps = steps_gsd), "gsd_looptnr", βs_gsd, ["beta"; ["step$n" for n in 0:steps_gsd]],
)
save_themed(() -> plot_gsd(βs_gsd, rows_gsd; name = "LoopTNR", χ = χ_gsd), "gsd")

# ---------------------------------------------------------------------------------------------
# Conformal tower: scaling dimensions against conformal spins at βc
# ---------------------------------------------------------------------------------------------

# Rows [charge, Δ, s] of both ℤ₂ sectors (charge 0: even, 1: odd) from `CFTData`
function conformal_tower(; χ, steps, shape, trunc)
    scheme = LoopTNR(classical_ising(ising_βc))
    run!(scheme, truncrank(χ), maxiter(steps); verbosity = 0)
    data = CFTData(scheme; shape, trunc)
    @info "Conformal tower: central charge $(data.central_charge)"
    return [[charge, real(x), imag(x)] for charge in 0:1 for x in data.scaling_dimensions[Z2Irrep(charge)]]
end

# States of the Ising CFT up to `Δmax`, as (Δ, s) => degeneracy. Every primary field (h, h) comes
# with descendants (h + n, h + m): their number is the product of the coefficients of q^n and q^m
# in the Virasoro character of h, which are listed here up to q^5.
const ising_levels = (
    even = [(0, [1, 0, 1, 1, 2, 2]), (1 / 2, [1, 1, 1, 1, 2, 2])], # identity and ε
    odd = [(1 / 16, [1, 1, 1, 2, 2, 3])], # σ
)
function exact_tower(primaries; Δmax)
    tower = Dict{Tuple{Float64, Int}, Int}()
    for (h, levels) in primaries, (n, a) in enumerate(levels), (m, b) in enumerate(levels)
        state = (2h + (n - 1) + (m - 1), n - m)
        a * b > 0 && state[1] <= Δmax && (tower[state] = get(tower, state, 0) + a * b)
    end
    return tower
end

function plot_conformal_tower(rows; χ, Δmax = 3.5)
    fg = Makie.theme(:textcolor)[]
    ticks = [
        (0, L"0"), (1 / 8, L"1/8"), (1, L"1"), (9 / 8, L"9/8"),
        (2, L"2"), (17 / 8, L"17/8"), (3, L"3"), (25 / 8, L"25/8"),
    ]
    fig = Figure(size = (760, 640))
    ax = Axis(
        fig[1, 1]; xlabel = L"\text{conformal spin } s", ylabel = L"\text{scaling dimension } \Delta",
        xticks = -4:4, yticks = (first.(ticks), last.(ticks)),
        yticklabelsize = 17, # 1 and 9/8 are close together
        limits = ((-3.9, 3.9), (-0.25, Δmax)), title = L"\text{LoopTNR},\; \chi = %$χ",
    )
    sectors = ((ising_levels.even, julia_colors[1], :circle), (ising_levels.odd, julia_colors[4], :utriangle))
    for (charge, (primaries, color, marker)) in enumerate(sectors)
        exact = exact_tower(primaries; Δmax)
        scatter!(
            ax, [(s, Δ) for (Δ, s) in keys(exact)];
            marker, markersize = 20, color = :transparent, strokecolor = (fg, 0.7), strokewidth = 1.2,
        )
        for ((Δ, s), degeneracy) in exact
            degeneracy > 1 || continue
            # on the inside of the tower
            side = s > 0 ? -1 : 1
            align = (s > 0 ? :right : :left, :center)
            text!(ax, s, Δ; text = L"\times %$degeneracy", align, offset = (14 * side, 0), fontsize = 18)
        end
        points = [(s, Δ) for (q, Δ, s) in rows if q == charge - 1 && Δ <= Δmax]
        scatter!(ax, points; color, marker, markersize = 10)
    end
    # Primary fields; 1 and σ are close together, so their labels are moved apart
    for (Δ, name, dy) in ((0, L"1", -6), (1 / 8, L"\sigma", 8), (1, L"\varepsilon", 0))
        text!(ax, 0, Δ; text = name, align = (:left, :center), offset = (16, dy), fontsize = 24)
    end
    entries = [
        [MarkerElement(; color, marker, markersize = 12) for (_, color, marker) in sectors];
        MarkerElement(; color = :transparent, marker = :circle, markersize = 18, strokecolor = (fg, 0.7), strokewidth = 1.2)
    ]
    Legend(
        fig[0, 1], entries, [L"\mathbb{Z}_2\text{ even}", L"\mathbb{Z}_2\text{ odd}", "exact"];
        orientation = :horizontal, framevisible = false,
    )
    return fig
end

# The shape [1, 8, 1] gives the spins modulo 8, so the tower is only drawn for |s| < 4
χ_tower = 12
steps_tower = 10
rows_tower = cached_table("conformal_tower_looptnr", ["charge", "delta", "spin"]) do
    conformal_tower(; χ = χ_tower, steps = steps_tower, shape = [1, 8, 1], trunc = truncrank(16))
end
save_themed(() -> plot_conformal_tower(rows_tower; χ = χ_tower), "conformal_tower")

# ---------------------------------------------------------------------------------------------
# Stability of the fixed point: scaling dimensions at every step
# ---------------------------------------------------------------------------------------------

tensors(scheme) = (scheme.T, scheme.T)
tensors(scheme::LoopTNR) = (scheme.TA, scheme.TB) # checkerboard of two tensors

# The `n` lowest scaling dimensions in the ℤ₂-even and ℤ₂-odd sector (the identity, Δ = 0, is left
# out), from the transfer matrix of a 2 × 2 block of tensors on a torus: λ/λ₀ = exp(-2πΔ).
# This uses that the model is isotropic (modular parameter i). `CFTData` determines the modular
# parameter from the tensor, which only works as long as the tensor looks critical.
function scaling_dimensions(scheme; n = 6)
    A, B = tensors(scheme)
    @tensor M[-1 -2; -3 -4] := A[-1 1; 3 2] * B[2 6; 4 -3] * B[-2 3; 1 5] * A[5 4; 6 -4]
    D, _ = eig_full(M)
    λ(charge) = sort(abs.(diag(block(D, Z2Irrep(charge)))); rev = true)
    λ_even, λ_odd = λ(0), λ(1)
    λ₀ = first(λ_even)
    Δ(λs) = [k <= length(λs) ? log(λ₀ / λs[k]) / 2π : Inf for k in 1:n]
    return [Δ(λ_even[2:end]); Δ(λ_odd)]
end

function scaling_dimensions!(scheme)
    TNRKit.finalize!(scheme)
    return scaling_dimensions(scheme)
end

# Scaling dimensions at βc for every step, starting with the initial tensor (step 0)
function scaling_flow(scheme; χ, steps)
    finalizer = Finalizer(scaling_dimensions!, Vector{Float64})
    return run!(scheme(classical_ising(ising_βc)), truncrank(χ), maxiter(steps), finalizer; verbosity = 0)
end

# Store the result of `compute()` in DATA_DIR/<name>.csv, one line per step: the step, followed by
# the scaling dimensions of the even and of the odd sector. The file does not know with which
# settings (χ, number of steps) it was made: delete it after changing those.
function cached_flow(compute, name)
    file = joinpath(DATA_DIR, "$(name).csv")
    if !isfile(file)
        # `invokelatest`: compile the scheme only when it has to run, not to read a stored file
        t = @elapsed data = Base.invokelatest(compute)::Vector{Vector{Float64}}
        n = length(first(data)) ÷ 2
        header = join(["step"; ["even$k" for k in 1:n]; ["odd$k" for k in 1:n]], ",")
        mkpath(DATA_DIR)
        # Write to a temporary file first, so that a crash cannot leave a damaged file
        write(file * ".tmp", join([header; [join([i - 1; Δ], ",") for (i, Δ) in enumerate(data)]], "\n") * "\n")
        mv(file * ".tmp", file; force = true)
        @info "$(name).csv: computed in $(round(t; digits = 1)) s"
        flush(stderr)
    end
    return [parse.(Float64, split(line, ',')[2:end]) for line in readlines(file)[2:end]]
end

# Exact scaling dimensions of the Ising CFT below 2.5: ε, T and descendants (even), σ and
# descendants (odd)
const exact_even = [(1, L"1"), (2, L"2")]
const exact_odd = [(1 / 8, L"1/8"), (9 / 8, L"9/8"), (17 / 8, L"17/8")]

# One panel per scheme, `flows` = [name => scaling dimensions at every step]. Dashed lines: exact.
function plot_stability(flows; χ, ymax = 2.5)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (1000, 480))
    ticks = sort([exact_even; exact_odd]; by = first)
    sectors = ((exact_even, julia_colors[1], :circle), (exact_odd, julia_colors[4], :utriangle))
    for (j, (name, flow)) in enumerate(flows)
        steps = 0:(length(flow) - 1)
        ax = Axis(
            fig[1, j]; xlabel = "RG step", title = L"\text{%$name},\; \chi = %$χ",
            ylabel = j == 1 ? L"\text{scaling dimension } \Delta" : "",
            yticks = (first.(ticks), last.(ticks)), ygridvisible = false,
            yticklabelsize = 17, # 1 and 9/8 are close together
            limits = ((-0.5, last(steps) + 0.5), (-0.08, ymax)),
        )
        n = length(first(flow)) ÷ 2
        for (s, (exact, color, marker)) in enumerate(sectors)
            hlines!(ax, first.(exact); color = (color, 0.7), linestyle = :dash, linewidth = 1)
            for k in 1:n
                values = [Δ[(s - 1) * n + k] for Δ in flow]
                # points above the panel are left out: they would only be cut off at the edge
                scatter!(
                    ax, steps, [v <= ymax ? v : NaN for v in values];
                    color, marker, markersize = 7,
                )
            end
        end
    end
    entries = [
        [MarkerElement(; color, marker, markersize = 9) for (_, color, marker) in sectors];
        LineElement(; color = (fg, 0.7), linestyle = :dash, linewidth = 1)
    ]
    labels = [L"\mathbb{Z}_2\text{ even}", L"\mathbb{Z}_2\text{ odd}", "exact"]
    Legend(fig[0, 1:length(flows)], entries, labels; orientation = :horizontal, framevisible = false)
    return fig
end

χ_flow = 16
steps_flow = 40
flows = map([("TRG", TRG), ("LoopTNR", LoopTNR)]) do (name, scheme)
    id = "scaling_dimensions_$(lowercase(name))"
    name => cached_flow(() -> scaling_flow(scheme; χ = χ_flow, steps = steps_flow), id)
end
save_themed(() -> plot_stability(flows; χ = χ_flow), "stability")
