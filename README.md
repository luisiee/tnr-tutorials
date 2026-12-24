# tnr-tutorials
Repository for [TNRKit.jl](https://github.com/QuantumKitHub/TNRKit.jl) tutorials.

## Usage

The repository root is a Julia environment with everything the scripts need. Run from the root:

```sh
julia --project -e 'using Pkg; Pkg.instantiate()'  # once
julia --project src/make.jl                         # notebooks → Documenter markdown
julia --project src/tnr/tnr.jl                      # data and figures for the TNR tutorial
```
