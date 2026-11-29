using JSON

function nb_to_md(nbfile, mdfile; label = "tutorial")
    nb = JSON.parsefile(nbfile)
    open(mdfile, "w") do io
        for cell in nb["cells"]
            src = rstrip(join(cell["source"]))
            isempty(src) && continue
            if cell["cell_type"] == "markdown"
                println(io, src, "\n")
            elseif cell["cell_type"] == "code"
                println(io, "```@example ", label)
                println(io, src)
                println(io, "```\n")
            end
        end
    end
    return mdfile
end
