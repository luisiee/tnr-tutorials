include(joinpath(@__DIR__, "nb_to_md.jl"))

for tutorial_name in ["trg", "tnr"]
    nb_to_md(
        joinpath(@__DIR__, tutorial_name, tutorial_name * ".ipynb"),
        joinpath(@__DIR__, tutorial_name, tutorial_name * ".md");
        label = "trg"
    )
    println("Generated tutorial $tutorial_name.md in ", @__DIR__, "/" * tutorial_name * "/")
end
