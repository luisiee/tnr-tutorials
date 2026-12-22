# [Exploring the TNR zoo: more sophisticated TNR algorithms](@id tnr)

*Section notes, replace with content:*

- Recap TRG from the previous tutorial and name its three limitations: accuracy at fixed χ, being tied to 2D (it splits tensors on a rotated lattice), and [internal correlations](@ref tnr-internal-correlations).
- Each section climbs one step on a ladder from simple to complex schemes and removes one limitation.
- Schemes are used through TNRKit and explained with figures; only BTRG is built by hand.

```@example trg
using TNRKit
using TensorKit
using CairoMakie
nothing # hide
```

```@setup trg
CairoMakie.activate!(type = "svg")
# Same colours as the Typst figures (src/typst/util.typ)
const julia_colors = ["#4063D8", "#389826", "#9558B2", "#CB3C33"]

function tutorial_theme(dark::Bool)
    fg = dark ? :white : :black
    return merge(
        Theme(
            backgroundcolor = :transparent,
            textcolor = fg,
            palette = (color = julia_colors,),
            Axis = (
                backgroundcolor = :transparent,
                xgridcolor = (fg, 0.15), ygridcolor = (fg, 0.15),
                xminorgridcolor = (fg, 0.05), yminorgridcolor = (fg, 0.05),
                leftspinecolor = fg, rightspinecolor = fg,
                bottomspinecolor = fg, topspinecolor = fg,
                xtickcolor = fg, ytickcolor = fg,
                xminortickcolor = fg, yminortickcolor = fg,
            ),
            Legend = (backgroundcolor = :transparent, framecolor = (fg, 0.3)),
        ),
        theme_latexfonts(),
    )
end

# In the docs: build the figure in both themes and show the one matching the docs theme.
# `makefig` must create the figure (so it picks up the theme) and return it.
function themed(makefig, name)
    # Outside a Documenter build (e.g. in the notebook): show the figure on a white background
    isdefined(Main, :Documenter) || return with_theme(makefig, theme_latexfonts())
    for (dark, suffix) in ((false, "_light"), (true, ""))
        with_theme(tutorial_theme(dark)) do
            save("$(name)$(suffix).svg", makefig())
        end
    end
    return HTML("""
        <div style="text-align: center;">
        <img class="docs-light-only" src="$(name)_light.svg" width="80%">
        <img class="docs-dark-only" src="$(name).svg" width="80%">
        </div>""")
end

# Colour per scheme in the benchmark charts; TRG, the baseline, uses the text colour
const scheme_colors = Dict(
    "BTRG" => julia_colors[1], "HOTRG" => julia_colors[2],
    "GILTTNR" => julia_colors[3], "LoopTNR" => julia_colors[4],
)
const scheme_order = ["TRG", "BTRG", "HOTRG", "GILTTNR", "LoopTNR"]

# Error vs χ for every scheme in `errors` (name => errors); `highlight` in full colour, the rest faded
function plot_errors(χs, errors; highlight)
    # one tick per power of ten spanned by the data
    lo, hi = extrema(reduce(vcat, values(errors)))
    ks = floor(Int, log10(lo)):ceil(Int, log10(hi))
    fig = Figure(size = (600, 400))
    ax = Axis(
        fig[1, 1]; xlabel = L"\chi", ylabel = "relative error of the free energy",
        yscale = log10, yticks = (10.0 .^ ks, [L"10^{%$k}" for k in ks]), xticks = χs,
        limits = (nothing, (10.0^first(ks), 10.0^last(ks))),
    )
    for name in filter(in(keys(errors)), scheme_order)
        color = get(scheme_colors, name, Makie.theme(:textcolor)[])
        alpha = name == highlight ? 1.0 : 0.45
        scatterlines!(ax, χs, errors[name]; label = name, color = (color, alpha))
    end
    axislegend(ax; position = :rt)
    return fig
end

# Results of slow computations are stored in src/data/tnr (relative to this page), so they are
# computed only once. `compute()` must return one value per χ. Delete a file to recompute it.
const DATA_DIR = joinpath("..", "data", "tnr")

function cached(compute, name, χs)
    file = joinpath(DATA_DIR, "$(name).csv")
    if isfile(file)
        rows = split.(readlines(file), ',')
        parse.(Int, first.(rows)) == collect(χs) && return parse.(Float64, last.(rows))
    end
    values = compute()
    mkpath(DATA_DIR)
    open(file, "w") do io
        foreach((χ, v) -> println(io, χ, ",", v), χs, values)
    end
    return values
end
```

## Setting Up a Benchmark

```@example trg
function relative_error(data, β = ising_βc; scalefactor = 2)
    f = free_energy(data, β; scalefactor)
    return Float64(abs((f - f_onsager) / f_onsager))
end
nothing # hide
```

```@example trg
# Area by which one step shrinks the lattice: the `scalefactor` of `free_energy`
area_factor(::Type{<:TNRScheme}) = 2
area_factor(::Type{<:Union{HOTRG, ATRG}}) = 4

# Relative error of the free energy for every bond dimension in `χs`,
# on a lattice of 2^log2_sites sites. Keyword arguments are passed to the scheme.
function error_vs_χ(scheme, χs; T = classical_ising(ising_βc), log2_sites = 40, kwargs...)
    sf = area_factor(scheme)
    steps = round(Int, log2_sites / log2(sf))
    return map(χs) do χ
        instance = scheme(T; kwargs...) # a fresh one for every χ: run! changes it
        data = run!(instance, truncrank(χ), maxiter(steps); verbosity = 0)
        relative_error(data; scalefactor = sf)
    end
end
nothing # hide
```

```@example trg
χs = 8:4:32
errors = Dict{String, Vector{Float64}}()
errors["TRG"] = cached("error_vs_chi_trg", χs) do
    error_vs_χ(TRG, χs)
end
themed(() -> plot_errors(χs, errors; highlight = "TRG"), "chart_trg")
```

*Section notes, replace with content:*

- Critical 2D Ising model at `ising_βc`, compared with the exact free energy `f_onsager`.
- Helper for the relative error |f − f_onsager| / |f_onsager|. Pass the right `scalefactor` to `free_energy`: 2 for TRG-like schemes, 4 for HOTRG.
- The helper must take scheme-specific options (Gilt ε per χ, `LoopParameters`), e.g. a function that builds and runs the scheme.
- First chart: TRG baseline, error vs χ (`themed`). Each scheme section adds its own line.
- Sweeps are stored with `cached` in `src/data/tnr` and computed only once; explain this in one sentence. Delete a file to recompute it. Set a random seed where randomness is involved (CDL).

## BTRG

*Section notes, replace with content:*

- Addresses: accuracy of TRG at fixed χ, at the same cost.
- Idea: a weight on every bond, hyperparameter `k` (default −1/2). Figure: bond weights.
- Build it by hand from the TRG tutorial's code (a few lines), then show `BTRG(T)`.
- Chart: add BTRG.
- Limitation: still splits tensors on a rotated lattice, which does not generalise to higher dimensions.
- Reference: [Adachi et al. (2022)](@cite adachi2022).

```@example trg
errors["BTRG"] = cached("error_vs_chi_btrg", χs) do
    error_vs_χ(BTRG, χs)
end
themed(() -> plot_errors(χs, errors; highlight = "BTRG"), "chart_btrg")
```

## HOTRG

*Section notes, replace with content:*

- Addresses: a scheme on the square lattice itself, which carries over to 3D.
- Idea: contract two tensors and truncate with projectors (higher-order SVD); no rotation. Cost O(χ⁷) in 2D. Figure: HOTRG step with projectors.
- One step shrinks the lattice by 2 in each direction (area 4), so `free_energy(...; scalefactor = 4)`. Plot against system size, not step number.
- `HOTRG(T)`. Chart: add HOTRG. It may not beat BTRG in 2D; its point is generality, not accuracy.
- Aside: `HOTRG_3D` and ATRG ([Adachi et al. (2020)](@cite adachi2020)) for higher dimensions.
- Limitation: the error still drifts at criticality, which leads to internal correlations.
- Reference: [Xie et al. (2012)](@cite xie2012).

```@example trg
errors["HOTRG"] = cached("error_vs_chi_hotrg", χs) do
    error_vs_χ(HOTRG, χs)
end
themed(() -> plot_errors(χs, errors; highlight = "HOTRG"), "chart_hotrg")
```

## [Internal Correlations](@id tnr-internal-correlations)

*Section notes, replace with content:*

- Recall the warning at the end of the TRG tutorial.
- Corner double line (CDL) tensor: `cdl_tensor(χ; χcdl)`, built from short-range corner correlations only. Figure: CDL tensor.
- Run TRG, BTRG and HOTRG on it and plot the singular-value spectrum of T per step (x-axis: system size). The corner loops survive.
- Conclusion: none of the schemes so far remove internal correlations. Keep this section short.

## GILTTNR

*Section notes, replace with content:*

- Addresses: internal correlations. In TNRKit, `GILTTNR` is Gilt combined with TRG: TRG with a filter in front.
- Idea: look at the environment of a leg, drop environment singular values below ε, insert R on the leg. Figure: Gilt environment with R.
- `GILTTNR(T; ε, maxiter)`; lower ε as χ increases.
- CDL test: passes. Chart: add Gilt-TNR.
- Reference: [Hauru et al. (2018)](@cite hauru2018).

## LoopTNR

*Section notes, replace with content:*

- Addresses: an accurate fixed point at criticality, by optimising instead of filtering.
- Idea: entanglement filtering, then optimise a loop of eight tensors to match the plaquette. Figure: LoopTNR octagon.
- `LoopTNR(T)` with `LoopParameters` and `entanglement_criterion`. Check how much one step shrinks the lattice before using `free_energy`.
- CDL test: passes. Chart: add LoopTNR. The most accurate at βc and the most expensive.
- Aside: `SLoopTNR`, which keeps the lattice symmetry.
- Teaser: the fixed-point tensor contains the CFT data, which leads into the Extracting Physics tutorial.
- References: [Yang et al. (2017)](@cite yang2017), [Homma et al. (2024)](@cite homma2024a).

## Comparison: Which Scheme to Use?

*Section notes, replace with content:*

- Chart: error vs runtime, one line per scheme, one point per χ. Say on which machine the runtimes were measured.
- Table: scheme, cost, removes internal correlations?, higher dimensions?, use when.
- Practical notes: `two_by_two_Finalizer`, `convcrit` instead of `maxiter` (link the Finalizers docs page), and CTM methods as a non-TNR alternative.

