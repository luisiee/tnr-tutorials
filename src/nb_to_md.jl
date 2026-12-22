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


function nb_to_md(nbfile, mdfile; label = "tutorial")
    nb = JSON.parsefile(nbfile)
    open(mdfile, "w") do io
        for cell in nb["cells"]
            src = rstrip(join(cell["source"]))
            isempty(src) && continue
            if cell["cell_type"] == "markdown"
                println(io, dual_images(src), "\n")
            elseif cell["cell_type"] == "code"
                println(io, "```@example ", label)
                println(io, src)
                println(io, "```\n")
            end
        end
    end
    return mdfile
end
