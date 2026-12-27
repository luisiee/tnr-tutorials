using TNRKit
using TensorKit
using CairoMakie
using LinearAlgebra: diag

# Data and figures for the Extracting Physics tutorial (src/extracting-physics/index.ipynb).
#
# Run from the repository root with `julia --project src/extracting-physics/figures.jl`. Results are
# stored as CSV in src/data/extracting-physics and only computed if the file is missing: delete a
# file to recompute it. Every figure is saved in src/figures/extracting-physics as `<name>.svg`
# (dark theme) and `<name>_light.svg` (light theme), which is the pair nb_to_md.jl expects.

const DATA_DIR = joinpath(@__DIR__, "..", "data", "extracting-physics")
const FIGURE_DIR = joinpath(@__DIR__, "..", "figures", "extracting-physics")

# ---------------------------------------------------------------------------------------------
# Scaling dimensions at every step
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
# Figure: stability of the fixed point
# ---------------------------------------------------------------------------------------------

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
