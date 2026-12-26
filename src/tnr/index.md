# [Exploring the TNR Zoo: More Sophisticated TNR Algorithms](@id tnr)

In the [last tutorial](@ref trg), we introduced the Levin-Nave TRG scheme for coarse graining partition functions. Although it is quite accurate for how simple it is, there are a lot of shortcomings. We list two of them: 

1. A first problem is that the SVD is performed for a single tensor $T$, which is the optimal approximation of $T$, but not of the whole network. Moreover, TRG works with one tensor $T$ and **does not take the environment into account**.

2. Secondly, due to a phenomenon called [**internal correlations**](@ref tnr-internal-correlations), TRG (and other schemes) does not reproduce the correct fixed points of gapped phases. Furthermore, these short range correlations consume valuable bond dimension, leaving fewer resources for the physics that actually matter.

To tackle the first problem, a number of **TRG methods** were created with greater accuracy than TRG. However, these schemes still suffer from the second point raised. We discuss [**bond-weighted TRG (BTRG)**](@ref tnr-btrg) - which retains some singular values on the network bonds, and [**higher order TRG (HOTRG)**](@ref tnr-hotrg) - which combines two neighboring tensors into one.

The second problem is addressed by so called **TNR methods**, which actively remove spurious local entanglement structures through **entanglement filtering (EF)** or full environment truncation. We explore the current state-of-the-art algorithm: [**LoopTNR**](@ref tnr-looptnr).

```julia
using TNRKit
using TensorKit
```

## Setting Up a Benchmark

To compare the different schemes, we consider the paradigmatic **2D classical Ising model**. This model is advantageous in the fact that it has an [exact solution](https://en.wikipedia.org/wiki/Square_lattice_Ising_model#Exact_solution) for the free energy $f$. As a benchmark, we compute the relative error $|f - f_\mathrm{exact}| / |f_\mathrm{exact}|$ for different bond dimensions $\chi$ and inverse temperatures $\beta$.

```julia
# exact free energy per site of the 2D Ising model (Onsager):
# -βf = log(2cosh 2β) + (1/2π) ∫_{0}^{π} log[(1 + √(1 - κ² sin²θ)) / 2] dθ,  κ = 2sinh 2β / cosh² 2β.
function f_exact(β::Real; n = 10^7)
    β = Float64(β)
    κ = 2sinh(2β) / cosh(2β)^2
    integral = sum(0:(n - 1)) do j
        log((1 + sqrt(max(0.0, 1 - (κ * sin(π * j / n))^2))) / 2)
    end / n
    return -(log(2cosh(2β)) + integral / 2) / β
end

# relative error of the free energy with respect to the exact solution
function relative_error(data, β = ising_βc; scalefactor = 2)
    f = free_energy(data, β; scalefactor)
    f_ref = f_exact(β)
    return Float64(abs((f - f_ref) / f_ref))
end
```

```julia
# area by which one step shrinks the lattice: the `scalefactor` of `free_energy`
area_factor(::Type{<:TNRScheme}) = 2
area_factor(::Type{<:Union{HOTRG, ATRG}}) = 4

# relative error of the free energy for every bond dimension in `χs`,
# params passed to run!, e.g. `params = (LoopParameters(; nuclear_norm = true),)` for LoopTNR
function error_vs_χ(scheme, χs = 8:4:32; T = classical_ising(ising_βc), log2_sites = 40, params = (), kwargs...)
    sf = area_factor(scheme)
    steps = round(Int, log2_sites / log2(sf))
    return map(χs) do χ
        instance = scheme(T; kwargs...) # a fresh one for every χ: run! changes it
        data = run!(instance, truncrank(χ), maxiter(steps), params...; verbosity = 0)
        relative_error(data; scalefactor = sf)
    end
end

# relative error of the free energy for every `β` in `βs`, at fixed bond dimension χ
function error_vs_β(scheme, βs = 0.40:0.002:0.48; χ = 24, log2_sites = 40, params = (), kwargs...)
    sf = area_factor(scheme)
    steps = round(Int, log2_sites / log2(sf))
    return map(βs) do β
        instance = scheme(classical_ising(β); kwargs...)
        data = run!(instance, truncrank(χ), maxiter(steps), params...; verbosity = 0)
        relative_error(data, β; scalefactor = sf)
    end
end
```

The results for TRG are shown below, and can be understood as follows. At criticality, the true fixed point tensor is infinite dimensional, which means that any truncation in the spectrum of singular values is an approximation. Increasing the bond dimension $\chi$ therefore improves the accuracy of the free energy estimate. Off criticality, the spectrum is rapidly decaying and we throw away smaller singular values. This results in a better approximation of the free energy. Therefore, the relative error of the free energy has a **characteristic peak** at $\beta_c$.

```julia
error_vs_χ(TRG)
error_vs_β(TRG; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_trg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_trg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG" width="80%">
</div>
```

## [BTRG](@id tnr-btrg)

In BTRG, we generalize TRG by introducing bond weights that live on the edges of the tensor network. The result is a more accurate TRG method with the same computational cost of $\mathcal{O}(\chi^6)$.

We start from the same tensor network representation of the partition function:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/partition_function123_light.svg" alt="partition_function123" width="80%">
<img class="docs-dark-only" src="../figures/trg/partition_function123.svg" alt="partition_function123" width="80%">
</div>
```

The general form of a BTRG network is:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_weights_light.svg" alt="btrg_weights" width="80%">
<img class="docs-dark-only" src="../figures/tnr/btrg_weights.svg" alt="btrg_weights" width="80%">
</div>
```

In the initial network, the bond tensors $S_1, S_2$ are thus identity matrices.

**Step 1**

Similar to TRG, we first perform a truncated SVD of the tensors $T$ on the vertices. However, instead of absorbing the entire singular value matrix $s$ into the tensors $A, B$, we keep a matrix $S' = s^k$ on the bond:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_svd_weights_light.svg" alt="btrg_svd_weights" width="80%">
<img class="docs-dark-only" src="../figures/tnr/btrg_svd_weights.svg" alt="btrg_svd_weights" width="80%">
</div>
```

Here, $k$ is a hyperparameter representing the difference between BTRG and TRG. For $k = 0$, $S'$ is the identity and BTRG is reduced to TRG. The SVD is again performed in two ways, depending on whether the position of $T$ in the lattice is even or odd:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_svd12_light.svg" alt="btrg_svd12" width="80%">
<img class="docs-dark-only" src="../figures/tnr/btrg_svd12.svg" alt="btrg_svd12" width="80%">
</div>
```

**Step 2**

The coarse grained tensors $T'$ are obtained by contracting plaquettes of eight tensors (grey squares):

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_step_light.svg" alt="btrg_step" width="80%">
<img class="docs-dark-only" src="../figures/tnr/btrg_step.svg" alt="btrg_step" width="80%">
</div>
```

where:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_abcd_to_t_light.svg" alt="btrg_abcd_to_t" width="80%">
<img class="docs-dark-only" src="../figures/tnr/btrg_abcd_to_t.svg" alt="btrg_abcd_to_t" width="80%">
</div>
```

The new bond tensors $S_1', S_2'$ are now no longer trivial. The resulting tensor network is rotated by 45 degrees and contains half as many tensors, just as in TRG. After $K$ iterations, we are left with a single tensor $T$ and two bond tensors $S_1, S_2$ which represent a lattice of size $2^{K/2} \times 2^{K/2}$. The partition function is obtained as follows:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_1x1_light.svg" alt="btrg_1x1" width="80%">
<img class="docs-dark-only" src="../figures/tnr/btrg_1x1.svg" alt="btrg_1x1" width="80%">
</div>
```

Interestingly, the **optimal hyperparameter** for which the free energy error is the lowest is $k = -1/2$. This can partly be understood by demanding that the partition function does not scale with the spectrum of singular values: $Z \sim s^0$.

**Comparison**

The benchmark is shown below. The relative error with BTRG is not only smaller than with TRG for all bond dimensions $\chi$, it also drops off faster with $\chi$ *and* $\beta$. The improved accuracy of BTRG can be attributed to the fact that the site tensors take some of the environment into account.

```julia
error_vs_χ(BTRG)
error_vs_β(BTRG; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_btrg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG and BTRG" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_btrg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG and BTRG" width="80%">
</div>
```

## [HOTRG](@id tnr-hotrg)

HOTRG generalizes the idea of TRG in a different way. Instead of splitting each tensor into two and combining four of them, HOTRG merges two neighboring tensors into one. First in one lattice direction, and then in the other. By taking two tensors into account, the method outperforms TRG. However, it comes at an increased computational cost of $\mathcal{O}(\chi^7)$.

**Vertical step**

Instead of performing a truncated SVD on a single tensor $T$, we combine two of them into a tensor $M$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_define_m_light.svg" alt="hotrg_define_m" width="80%">
<img class="docs-dark-only" src="../figures/tnr/hotrg_define_m.svg" alt="hotrg_define_m" width="80%">
</div>
```

The next step is to insert a projection $U_xU_x^\dagger$ on the bonds between two tensors $M$. This way, two legs are combined into one of dimension $\chi$ in a locally optimal way:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_truncation_light.svg" alt="hotrg_truncation" width="80%">
<img class="docs-dark-only" src="../figures/tnr/hotrg_truncation.svg" alt="hotrg_truncation" width="80%">
</div>
```

To obtain the truncated singular vectors that make up the isometry $U_x$, one could use an SVD $M = UsV^\dagger$. However, it is much more cost effective to perform truncated hermitian eigenvalue decompositions for $MM^\dagger$ and $M^\dagger M$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_isometries_light.svg" alt="hotrg_isometries" width="80%">
<img class="docs-dark-only" src="../figures/tnr/hotrg_isometries.svg" alt="hotrg_isometries" width="80%">
</div>
```

The isometry $U_x$ is built from either $U$ or $V$, whichever has the smallest sum of discarded eigenvalues. We can then combine two tensors $T$ into one coarse grained tensor $T'$ as follows:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_contract_vertical_light.svg" alt="hotrg_contract_vertical" width="80%">
<img class="docs-dark-only" src="../figures/tnr/hotrg_contract_vertical.svg" alt="hotrg_contract_vertical" width="80%">
</div>
```

The full vertical step is:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_step_vertical_light.svg" alt="hotrg_step_vertical" width="80%">
<img class="docs-dark-only" src="../figures/tnr/hotrg_step_vertical.svg" alt="hotrg_step_vertical" width="80%">
</div>
```

**Horizontal step**

We repeat this procedure by combining two tensors in the horizontal direction:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_contract_horizontal_light.svg" alt="hotrg_contract_horizontal" width="80%">
<img class="docs-dark-only" src="../figures/tnr/hotrg_contract_horizontal.svg" alt="hotrg_contract_horizontal" width="80%">
</div>
```

The final tensor network:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_step_horizontal_light.svg" alt="hotrg_step_horizontal" width="80%">
<img class="docs-dark-only" src="../figures/tnr/hotrg_step_horizontal.svg" alt="hotrg_step_horizontal" width="80%">
</div>
```

Since one iteration of the HOTRG algorithm combines a vertical and horizontal step, the resulting tensor network contains only **a quarter** as many tensors. This means that we need only half as many iterations as we would for TRG to reach the same lattice sizes.

**Comparison**

HOTRG performs slightly worse than BTRG, *and* has a higher computational cost. However, HOTRG has the advantage that it can be straightforwardly generalized to arbitrary dimension $d$, where it scales as $\mathcal{O}(\chi^{4d-1})$.

```julia
error_vs_χ(HOTRG)
error_vs_β(HOTRG; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_hotrg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG and HOTRG" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_hotrg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG and HOTRG" width="80%">
</div>
```

## [Internal Correlations](@id tnr-internal-correlations)

## [LoopTNR](@id tnr-looptnr)

```julia
error_vs_χ(LoopTNR)
error_vs_β(LoopTNR; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_looptnr_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG and LoopTNR" width="80%">
<img class="docs-dark-only" src="../figures/tnr/benchmark_looptnr.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG and LoopTNR" width="80%">
</div>
```

## Comparison: Which Scheme to Use?

