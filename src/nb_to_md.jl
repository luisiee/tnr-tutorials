using JSON


function dual_images(src)
    pat = r"^!\[([^\]]*)\]\(([^)]*figures/[^)]+)\.svg\)[ \t]*$"m
    return replace(src, pat => function (m)
        alt, base = match(pat, m).captures
        return """```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="$(base)_light.svg" alt="$(alt)" width="80%">
<img class="docs-dark-only" src="$(base).svg" alt="$(alt)" width="80%">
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
                println(io, display_math(dual_images(src)), "\n")
            elseif cell["cell_type"] == "code"
                println(io, code_block(src, label), "\n")
            end
        end
    end
    return mdfile
end
