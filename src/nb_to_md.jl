using JSON


# Pixels per point for the Typst figures: the same for all of them, so that tensors and labels have the
# same size in every figure. At 1.6 the labels are about as large as the text of the docs.
const FIGURE_SCALE = 1.6

# Width in pixels at which an SVG file is shown. Typst writes its sizes in pt, Makie in pixels.
function figure_width(file)
    m = match(r"<svg[^>]*?\swidth=\"([\d.]+)(\w*)\"", read(file, String))
    m === nothing && error("no width found in $file")
    width = parse(Float64, m[1])
    return round(Int, m[2] == "pt" ? FIGURE_SCALE * width : width)
end

"""
    dual_images(src, dir)

Replace every figure by its dark and light version. `dir` is the folder of the notebook, which the
paths of the figures are relative to. Figures wider than 80% of the page are scaled down.
"""
function dual_images(src, dir)
    pat = r"^!\[([^\]]*)\]\(([^)]*figures/[^)]+)\.svg\)[ \t]*$"m
    return replace(src, pat => function (m)
        alt, base = match(pat, m).captures
        style = "width: $(figure_width(joinpath(dir, base * ".svg")))px; max-width: 80%;"
        return """```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="$(base)_light.svg" alt="$(alt)" style="$(style)">
<img class="docs-dark-only" src="$(base).svg" alt="$(alt)" style="$(style)">
</div>
```"""
    end)
end


@doc raw"""
    display_math(src)

Turn `$$ ... $$` formulas, with the `$$` on their own lines, into Documenter's math blocks. Documenter
only understands inline `$...$`: it would break these formulas.
"""
function display_math(src)
    pat = r"^\$\$[ \t]*\n(.*?)\n[ \t]*\$\$[ \t]*$"ms
    return replace(src, pat => m -> "```math\n$(match(pat, m).captures[1])\n```")
end


@doc raw"""
    leading_math(src)

Write inline math at the start of a paragraph as ``` ``...`` ``` instead of `$...$`: Julia's Markdown parser would
turn it into a separate formula on its own line.
"""
leading_math(src) = replace(src, r"(?<=\A|\n\n)\$([^$\n]+)\$" => s"``\1``")


"""
    code_block(src, label)

Turn a notebook code cell into a Documenter block. The first line of the cell can be a marker:
- `# setup`: run the cell but hide it (`@setup` block)
- `# norun`: show the cell but don't run it (plain `julia` block), e.g. for expensive computations
Without a marker, the cell is shown and run (`@example` block). The marker line itself is dropped.
"""
function code_block(src, label)
    first_line, rest = occursin('\n', src) ? split(src, '\n'; limit = 2) : (src, "")
    marker = strip(first_line)
    if marker == "# setup"
        return "```@setup $label\n$rest\n```"
    elseif marker == "# norun"
        return "```julia\n$rest\n```"
    else
        return "```@example $label\n$src\n```"
    end
end


function nb_to_md(nbfile, mdfile; label = "tutorial")
    nb = JSON.parsefile(nbfile)
    open(mdfile, "w") do io
        for cell in nb["cells"]
            src = rstrip(join(cell["source"]))
            isempty(src) && continue
            if cell["cell_type"] == "markdown"
                println(io, leading_math(display_math(dual_images(src, dirname(nbfile)))), "\n")
            elseif cell["cell_type"] == "code"
                println(io, code_block(src, label), "\n")
            end
        end
    end
    return mdfile
end
