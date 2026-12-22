include(joinpath(@__DIR__, "nb_to_md.jl"))

for tutorial_name in ["trg", "tnr", "extracting-physics", "custom-models"]
    nb_to_md(
        joinpath(@__DIR__, tutorial_name, "index.ipynb"),
        joinpath(@__DIR__, tutorial_name, "index.md");
        label = "trg"
    )
    println("Generated tutorial ", joinpath(@__DIR__, tutorial_name, "index.md"))
end
