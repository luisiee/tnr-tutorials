# [Exploring the TNR zoo: more sophisticated TNR algorithms](@id tnr)

```julia
using TNRKit
using TensorKit
```

## Setting Up a Benchmark

```julia
# Exact free energy per site of the 2D Ising model (Onsager):
# -βf = log(2cosh 2β) + (1/2π) ∫_{0}^{π} log[(1 + √(1 - κ² sin²θ)) / 2] dθ,  κ = 2sinh 2β / cosh² 2β.
function f_exact(β::Real; n = 10^7)
    β = Float64(β)
    κ = 2sinh(2β) / cosh(2β)^2
    integral = sum(0:(n - 1)) do j
        log((1 + sqrt(max(0.0, 1 - (κ * sin(π * j / n))^2))) / 2)
    end / n
    return -(log(2cosh(2β)) + integral / 2) / β
end

# Relative error of the free energy with respect to the exact solution
function relative_error(data, β = ising_βc; scalefactor = 2)
    f = free_energy(data, β; scalefactor)
    f_ref = f_exact(β)
    return Float64(abs((f - f_ref) / f_ref))
end
```

```julia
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
```

```julia
χs = 8:4:32
error_vs_χ(TRG, χs)
```

```julia
βs = sort(unique([collect(0.40:0.002:0.48); Float64(ising_βc)]))
error_vs_β(TRG, βs; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_trg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_trg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG" width="80%">
</div>
```

## BTRG

```julia
error_vs_χ(BTRG, χs)
```

```julia
error_vs_β(BTRG, βs; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_btrg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG and BTRG" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_btrg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG and BTRG" width="80%">
</div>
```

## HOTRG

```julia
error_vs_χ(HOTRG, χs)
```

```julia
error_vs_β(HOTRG, βs; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_hotrg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG and HOTRG" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_hotrg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG and HOTRG" width="80%">
</div>
```

## [Internal Correlations](@id tnr-internal-correlations)

## LoopTNR

```julia
error_vs_χ(LoopTNR, χs)
```

```julia
error_vs_β(LoopTNR, βs; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_looptnr_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG and LoopTNR" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_looptnr.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG and LoopTNR" width="80%">
</div>
```

## Comparison: Which Scheme to Use?

