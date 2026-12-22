# [Exploring the TNR zoo: more sophisticated TNR algorithms](@id tnr)

```@example trg
using TNRKit
using CairoMakie
CairoMakie.activate!(type = "svg") # hide
nothing # hide
```

```@setup trg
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

# Build the figure in both themes and show the one matching the docs theme.
# `makefig` must create the figure (so it picks up the theme) and return it.
function themed(makefig, name)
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
```

## Benchmark

## Bond-Weighted TRG (BTRG)

## Higher-Order TRG (HOTRG)

## [Internal Correlations](@id tnr-internal-correlations)

## Graph-Independent Local Truncations (Gilt-TNR)

## Loop Optimization (LoopTNR)

## Comparison

