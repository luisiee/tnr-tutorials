using TNRKit
using TensorKit
using CairoMakie

# Data and figures for the TNR zoo tutorial (src/tnr/index.ipynb).
#
# Run from the repository root with `julia --project src/tnr/tnr.jl`. Results are stored as CSV in
# src/data/tnr point by point, and only missing points are computed: an interrupted run continues
# where it stopped. Delete a file to recompute it. Every figure is saved in src/figures/tnr as
# `<name>.svg` (dark theme) and `<name>_light.svg` (light theme), which is the pair nb_to_md.jl
# expects.

const DATA_DIR = joinpath(@__DIR__, "..", "data", "tnr")
const FIGURE_DIR = joinpath(@__DIR__, "..", "figures", "tnr")

# ---------------------------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------------------------

# Exact free energy per site of the 2D Ising model (Onsager), J = 1:
# -βf = log(2cosh 2β) + (1/π) ∫_0^{π/2} log[(1 + √(1 - κ² sin²θ)) / 2] dθ,  κ = 2sinh 2β / cosh² 2β.
# The integrand is even and π-periodic, so an evenly spaced sum over [0, π) converges fast:
# with the default n it agrees with TNRKit's `f_onsager` at βc to about 1e-16.
function f_exact(β::Real; n = 10^7)
    β = Float64(β)
    κ = 2sinh(2β) / cosh(2β)^2
    integral = sum(0:(n - 1)) do j
        log((1 + sqrt(max(0.0, 1 - (κ * sin(π * j / n))^2))) / 2)
    end / n # mean over [0, π), equal to (2/π) ∫_0^{π/2}
    return -(log(2cosh(2β)) + integral / 2) / β
end

# Relative error of the free energy with respect to the exact (Onsager) solution
function relative_error(data, β = ising_βc; scalefactor = 2)
    f = free_energy(data, β; scalefactor)
    f_ref = f_exact(β)
    return Float64(abs((f - f_ref) / f_ref))
end

# Area by which one step shrinks the lattice: the `scalefactor` of `free_energy`
area_factor(::Type{<:TNRScheme}) = 2
area_factor(::Type{<:Union{HOTRG, ATRG}}) = 4

# Relative error of the free energy for every bond dimension in `χs`,
# on a lattice of 2^log2_sites sites. Keyword arguments are passed to the scheme, and `params`
# to `run!`, e.g. `params = (LoopParameters(; nuclear_norm = true),)` for LoopTNR.
function error_vs_χ(scheme, χs; T = classical_ising(ising_βc), log2_sites = 40, params = (), kwargs...)
    sf = area_factor(scheme)
    steps = round(Int, log2_sites / log2(sf))
    return map(χs) do χ
        instance = scheme(T; kwargs...) # a fresh one for every χ: run! changes it
        data = run!(instance, truncrank(χ), maxiter(steps), params...; verbosity = 0)
        relative_error(data; scalefactor = sf)
    end
end

# Relative error of the free energy for every inverse temperature in `βs`, at fixed bond
# dimension χ, on a lattice of 2^log2_sites sites. Keyword arguments and `params` as above.
function error_vs_β(scheme, βs; χ = 24, log2_sites = 40, params = (), kwargs...)
    sf = area_factor(scheme)
    steps = round(Int, log2_sites / log2(sf))
    return map(βs) do β
        instance = scheme(classical_ising(β); kwargs...)
        data = run!(instance, truncrank(χ), maxiter(steps), params...; verbosity = 0)
        relative_error(data, β; scalefactor = sf)
    end
end

# ---------------------------------------------------------------------------------------------
# Singular values of the coarse-grained tensor
# ---------------------------------------------------------------------------------------------

coarse_tensor(scheme) = scheme.T
coarse_tensor(scheme::LoopTNR) = scheme.TA # LoopTNR has two tensors, TA and TB

# Normalize the tensor as usual, then return its singular values divided by the largest one
function spectrum!(scheme)
    TNRKit.finalize!(scheme)
    s = sort(collect(svd_vals(coarse_tensor(scheme))); rev = true)
    return s ./ first(s)
end

# The singular values at every step, starting with the initial tensor (step 0)
function spectra(scheme, β; χ = 24, steps = 24)
    finalizer = Finalizer(spectrum!, Vector{Float64})
    return run!(scheme(classical_ising(β)), truncrank(χ), maxiter(steps), finalizer; verbosity = 0)
end

# ---------------------------------------------------------------------------------------------
# Data storage
# ---------------------------------------------------------------------------------------------

# One value per x (e.g. χ or β), stored in DATA_DIR/<name>.csv with a header line
# `<xname>,<column>`. `compute(x)` returns the value for one x. Every point is saved as soon as it
# is computed, and points that are already in the file are not computed again. The file does not
# know with which settings (e.g. lattice size) it was made: delete it after changing those.
function cached(compute, name, xs; xname = "chi", column = "error")
    file = joinpath(DATA_DIR, "$(name).csv")
    rows = Dict{Float64, String}() # x => its line in the file
    if isfile(file)
        for line in readlines(file)[2:end]
            rows[parse(Float64, first(split(line, ',')))] = line
        end
    end
    todo = [x for x in xs if !haskey(rows, x)]
    @info "$(name).csv: $(length(xs) - length(todo)) of $(length(xs)) points stored"
    for (i, x) in enumerate(todo)
        t = @elapsed value = compute(x)
        rows[x] = "$x,$value"
        mkpath(DATA_DIR)
        # Write to a temporary file first, so that a crash cannot leave a damaged file
        write(file * ".tmp", join(["$xname,$column"; [rows[k] for k in sort!(collect(keys(rows)))]], "\n") * "\n")
        mv(file * ".tmp", file; force = true)
        @info "$name: computed $i/$(length(todo)), $xname = $x, $column = $value, $(round(t; digits = 1)) s"
        flush(stderr) # stderr is buffered when redirected to a file
    end
    return [parse(Float64, last(split(rows[x], ','))) for x in xs]
end

# The `n` largest singular values at every step (`spectra`), stored in DATA_DIR/<name>.csv with one
# line per step. Missing values are stored as 0. Delete the file after changing the settings.
function cached_spectra(compute, name; n = 50)
    file = joinpath(DATA_DIR, "$(name).csv")
    if !isfile(file)
        # `invokelatest`: compile the scheme only when it has to run, not to read a stored file
        t = @elapsed data = Base.invokelatest(compute)::Vector{Vector{Float64}}
        lines = map(enumerate(data)) do (i, s)
            join([i - 1; [get(s, k, 0.0) for k in 1:n]], ",")
        end
        mkpath(DATA_DIR)
        write(file * ".tmp", join([join(["step"; ["s$k" for k in 1:n]], ","); lines], "\n") * "\n")
        mv(file * ".tmp", file; force = true)
        @info "$(name).csv: computed in $(round(t; digits = 1)) s"
        flush(stderr)
    end
    return [parse.(Float64, split(line, ',')[2:end]) for line in readlines(file)[2:end]]
end

# ---------------------------------------------------------------------------------------------
# Plot style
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

# Colour per scheme in the benchmark charts; TRG, the baseline, uses the text colour
const scheme_colors = Dict(
    "BTRG" => julia_colors[1], "HOTRG" => julia_colors[2], "LoopTNR" => julia_colors[4],
    "LoopTNR (NNR)" => julia_colors[3], "LoopTNR (regularized solve)" => julia_colors[4],
)
const scheme_order = [
    "TRG", "BTRG", "HOTRG", "LoopTNR",
    "LoopTNR (default)", "LoopTNR (regularized solve)", "LoopTNR (NNR)",
]

# Draw error vs x for every scheme in `errors` (name => errors) into `ax`, in a fixed colour per
# scheme: points joined by lines, or points only (`lines = false`) for a dense grid.
function plot_errors!(ax, xs, errors; lines = true)
    fg = Makie.theme(:textcolor)[]
    for name in filter(in(keys(errors)), scheme_order)
        color = get(scheme_colors, name, fg)
        if lines
            scatterlines!(ax, xs, errors[name]; label = name, color)
        else
            scatter!(ax, xs, errors[name]; label = name, color, markersize = 7)
        end
    end
    return ax
end

# Log y axis with a tick at every power of ten spanned by `values`, limited to whole decades
function decade_yaxis(values)
    lo, hi = extrema(values)
    ks = floor(Int, log10(lo)):ceil(Int, log10(hi))
    return (
        yscale = log10, yticks = (10.0 .^ ks, [L"10^{%$k}" for k in ks]),
        limits = (nothing, (10.0^first(ks), 10.0^last(ks))),
    )
end

# Benchmark figure, side by side: error vs χ at βc (left) and error vs β at bond dimension χ (right)
function plot_benchmark(χs, errors_χ, βs, errors_β; χ)
    fig = Figure(size = (1000, 480))
    ylabel = "relative error of the free energy"
    ax_χ = Axis(
        fig[1, 1]; xlabel = L"\chi", ylabel, xticks = χs, title = L"\beta = \beta_c",
        decade_yaxis(reduce(vcat, values(errors_χ)))...,
    )
    ax_β = Axis(
        fig[1, 2]; xlabel = L"\beta", xticks = 0.40:0.02:0.48, title = L"\chi = %$χ",
        decade_yaxis(reduce(vcat, values(errors_β)))...,
    )
    vlines!(ax_β, ising_βc; color = (Makie.theme(:textcolor)[], 0.4), linestyle = :dash)
    plot_errors!(ax_χ, χs, errors_χ)
    plot_errors!(ax_β, βs, errors_β; lines = false)
    # Above both panels, so it never covers data
    Legend(fig[0, 1:2], ax_χ; orientation = :horizontal, framevisible = false)
    return fig
end

# Singular values at every step, one panel per β. `spectra[(name, β)]` holds the values of one run;
# the `n` largest are drawn, in the same colour for all lines of a scheme. The y axis starts at
# `ymin`: smaller values run off the panel. χ is only used in the titles.
function plot_spectra(names, βs, spectra; χ, n = 20, ymin = 1.0e-3, colors = scheme_colors)
    fg = Makie.theme(:textcolor)[]
    fig = Figure(size = (1000, 480))
    for (j, β) in enumerate(βs)
        ax = Axis(
            fig[1, j]; xlabel = "RG step", title = L"\beta = %$β,\; \chi = %$χ",
            ylabel = j == 1 ? "singular value / largest" : "", yscale = log10,
            yticks = (10.0 .^ (-3:0), [L"10^{%$k}" for k in -3:0]), limits = (nothing, (ymin, 1.5)),
        )
        for name in names
            data = spectra[(name, β)]
            for k in 1:n
                values = [max(s[k], 1.0e-16) for s in data] # zeros don't exist on a log axis
                scatterlines!(
                    ax, 0:(length(data) - 1), values;
                    color = get(colors, name, fg), markersize = 6, linewidth = 1,
                    label = k == 1 ? name : nothing, # one legend entry per scheme
                )
            end
        end
    end
    Legend(fig[0, 1:length(βs)], content(fig[1, 1]); orientation = :horizontal, framevisible = false)
    return fig
end

# ---------------------------------------------------------------------------------------------
# Figures: one benchmark figure per section, each adding its scheme
# ---------------------------------------------------------------------------------------------
# Left panel: error vs bond dimension at the critical point (cf. Fig. 3 of Adachi et al.,
# PRB 105, L060402). Right panel: error vs inverse temperature at χ = 24 (cf. their Fig. 4).
# Every run uses a lattice of 2^40 sites: 40 steps for TRG, BTRG and LoopTNR, 20 for HOTRG.
#
# The LoopTNR data was computed with a modified TNRKit 0.8.0: `sweeping` tolerance 1e-12 instead of
# 1e-9 in `LoopParameters`, and a regularised linear solve in `opt_T` (src/schemes/looptnr.jl).
# The `looptnr_default` files hold the results of the unmodified version, which has outliers at
# χ = 32 and at β = 0.48.

schemes = [("TRG", TRG), ("BTRG", BTRG), ("HOTRG", HOTRG), ("LoopTNR", LoopTNR)]

χs = 8:4:32
βs = sort(unique([collect(0.40:0.002:0.48); Float64(ising_βc)])) # includes βc itself
χ_β = 24 # bond dimension for the error vs β
errors_χ = Dict{String, Vector{Float64}}()
errors_β = Dict{String, Vector{Float64}}()

sweep_χ(id, scheme; params = ()) = cached("error_vs_chi_$(id)", χs) do χ
    only(error_vs_χ(scheme, [χ]; params))
end
sweep_β(id, scheme; params = ()) = cached("error_vs_beta_$(id)", βs; xname = "beta") do β
    only(error_vs_β(scheme, [β]; χ = χ_β, params))
end

for (name, scheme) in schemes
    id = lowercase(name)
    errors_χ[name] = sweep_χ(id, scheme)
    errors_β[name] = sweep_β(id, scheme)
    save_themed(() -> plot_benchmark(χs, errors_χ, βs, errors_β; χ = χ_β), "benchmark_$(id)")
end

# LoopTNR with nuclear norm regularization (NNR), which avoids the outliers with the unmodified
# TNRKit 0.8.0. It needs a stricter tolerance and more sweeps than the default to be accurate.
nnr = LoopParameters(;
    nuclear_norm = true,
    sweeping = maxiter(50) & convcrit(1.0e-12, (steps, cost) -> abs(cost[end])),
)
nnr_χ = sweep_χ("looptnr_nnr", LoopTNR; params = (nnr,))
nnr_β = sweep_β("looptnr_nnr", LoopTNR; params = (nnr,))

# The same figure as above, with this version in place of LoopTNR
with_nnr(errors, nnr) = merge(filter(p -> p.first != "LoopTNR", errors), Dict("LoopTNR (NNR)" => nnr))
save_themed("benchmark_looptnr_nnr") do
    plot_benchmark(χs, with_nnr(errors_χ, nnr_χ), βs, with_nnr(errors_β, nnr_β); χ = χ_β)
end

# All schemes, with both versions of LoopTNR
add_nnr(errors, nnr) = merge(errors, Dict("LoopTNR (NNR)" => nnr))
save_themed("benchmark_looptnr_with_nnr") do
    plot_benchmark(χs, add_nnr(errors_χ, nnr_χ), βs, add_nnr(errors_β, nnr_β); χ = χ_β)
end

# The three versions of LoopTNR: unmodified, modified as described above, and with NNR
versions(default, modified, nnr) = Dict(
    "LoopTNR (default)" => default, "LoopTNR (regularized solve)" => modified, "LoopTNR (NNR)" => nnr,
)
versions_χ = versions(sweep_χ("looptnr_default", LoopTNR), errors_χ["LoopTNR"], nnr_χ)
versions_β = versions(sweep_β("looptnr_default", LoopTNR), errors_β["LoopTNR"], nnr_β)
save_themed(() -> plot_benchmark(χs, versions_χ, βs, versions_β; χ = χ_β), "compare_looptnr")

# Singular values of the tensor at every step, above (left) and below (right) the critical
# temperature. The LoopTNR data was computed with the modified TNRKit described above. With the
# unmodified version (`spectrum_looptnr_default` files) the values don't collapse at χ = 24: the
# linear solve fills the superfluous states with noise.
βs_spectra = [0.42, 0.46]
χ_spectra = 24
tensor_spectra = Dict{Tuple{String, Float64}, Vector{Vector{Float64}}}()
runs = [
    ("TRG", "trg", TRG), ("LoopTNR", "looptnr", LoopTNR),
    ("LoopTNR (default)", "looptnr_default", LoopTNR),
]
for (name, id, scheme) in runs, β in βs_spectra
    tensor_spectra[(name, β)] = cached_spectra(() -> spectra(scheme, β; χ = χ_spectra), "spectrum_$(id)_beta_$(β)")
end
save_themed("spectrum_trg") do
    plot_spectra(["TRG"], βs_spectra, tensor_spectra; χ = χ_spectra)
end
save_themed("spectrum_looptnr") do
    plot_spectra(["TRG", "LoopTNR"], βs_spectra, tensor_spectra; χ = χ_spectra)
end
# In red here, because the text colour is taken by TRG
default_colors = merge(scheme_colors, Dict("LoopTNR (default)" => julia_colors[4]))
save_themed("spectrum_looptnr_default") do
    plot_spectra(["TRG", "LoopTNR (default)"], βs_spectra, tensor_spectra; χ = χ_spectra, colors = default_colors)
end
