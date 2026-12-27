# [Exploring the TNR Zoo: More Sophisticated TNR Algorithms](@id tnr)

In the [last tutorial](@ref trg), we introduced the Levin-Nave TRG scheme for coarse graining partition functions. Although it is quite accurate for how simple it is, there are two major shortcomings: 

1. A first problem is that the SVD is performed for a single tensor $T$, which is the optimal approximation of $T$, but not of the whole network. Moreover, TRG works with one tensor $T$ and **does not take the environment into account**.

2. Secondly, due to a phenomenon called [**internal correlations**](@ref tnr-internal-correlations), TRG (and other schemes) does not reproduce the correct fixed points of gapped phases. Furthermore, these short range correlations consume valuable bond dimension, leaving fewer resources for the physics that actually matter.

To tackle the first problem, a number of **TRG methods** were created with greater accuracy than TRG. However, these schemes still suffer from the second point raised. We discuss [**bond-weighted TRG (BTRG)**](@ref tnr-btrg) - which retains some singular values on the network bonds, and [**higher order TRG (HOTRG)**](@ref tnr-hotrg) - which combines two neighboring tensors into one.

The second problem is addressed by so called **TNR methods**, which actively remove spurious local entanglement structures. It achieves this through entanglement filtering or full environment truncation. We explore the current state-of-the-art algorithm: [**LoopTNR**](@ref tnr-looptnr).

```julia
using TNRKit
using TensorKit
```

## Setting Up a Benchmark

To compare the different schemes, we consider the paradigmatic **2D classical Ising model**. This model is advantageous in the fact that it has an [exact solution](https://en.wikipedia.org/wiki/Ising_model#:~:text=Onsager%27s%20exact%20solution) for the free energy $f$. As a benchmark, we compute the relative error $|f - f_\mathrm{exact}| / |f_\mathrm{exact}|$ for different bond dimensions $\chi$ and inverse temperatures $\beta$.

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
<img class="docs-light-only" src="../figures/tnr/benchmark_trg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/benchmark_trg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG" style="width: 1000px; max-width: 80%;">
</div>
```

## [BTRG](@id tnr-btrg)

In BTRG [adachi2022](@cite), we generalize TRG by introducing bond weights that live on the edges of the tensor network. The result is a more accurate TRG method with the same computational cost of $\mathcal{O}(\chi^6)$.

We start from the same tensor network representation of the partition function:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/partition_function123_light.svg" alt="partition_function123" style="width: 1287px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/partition_function123.svg" alt="partition_function123" style="width: 1287px; max-width: 80%;">
</div>
```

The general form of a BTRG network is:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_weights_light.svg" alt="btrg_weights" style="width: 362px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/btrg_weights.svg" alt="btrg_weights" style="width: 362px; max-width: 80%;">
</div>
```

In the initial network, the bond tensors $S_1, S_2$ are thus identity matrices.

**Step 1**

Similar to TRG, we first perform a truncated SVD of the tensors $T$ on the vertices. However, instead of absorbing the entire singular value matrix $s$ into the tensors $A, B$, we keep a matrix $S' = s^k$ on the bond:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_svd_weights_light.svg" alt="btrg_svd_weights" style="width: 849px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/btrg_svd_weights.svg" alt="btrg_svd_weights" style="width: 849px; max-width: 80%;">
</div>
```

Here, $k$ is a hyperparameter representing the difference between BTRG and TRG. For $k = 0$, $S'$ is the identity and BTRG is reduced to TRG. The SVD is again performed in two ways, depending on whether the position of $T$ in the lattice is even or odd:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_svd12_light.svg" alt="btrg_svd12" style="width: 901px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/btrg_svd12.svg" alt="btrg_svd12" style="width: 901px; max-width: 80%;">
</div>
```

**Step 2**

The coarse grained tensors $T'$ are obtained by contracting plaquettes of eight tensors (grey squares):

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_step_light.svg" alt="btrg_step" style="width: 947px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/btrg_step.svg" alt="btrg_step" style="width: 947px; max-width: 80%;">
</div>
```

where:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_abcd_to_t_light.svg" alt="btrg_abcd_to_t" style="width: 407px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/btrg_abcd_to_t.svg" alt="btrg_abcd_to_t" style="width: 407px; max-width: 80%;">
</div>
```

The new bond tensors $S_1', S_2'$ are now no longer trivial. The resulting tensor network is rotated by 45 degrees and contains half as many tensors. After $K$ iterations, we are left with a single tensor $T$ and two bond tensors $S_1, S_2$ which represent a lattice of size $2^{K/2} \times 2^{K/2}$. The partition function is obtained as follows:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/btrg_1x1_light.svg" alt="btrg_1x1" style="width: 473px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/btrg_1x1.svg" alt="btrg_1x1" style="width: 473px; max-width: 80%;">
</div>
```

Interestingly, the **optimal hyperparameter** for which the free energy error is the lowest is $k = -1/2$ [adachi2022](@cite). This can partly be understood by demanding that the partition function does not scale with the spectrum of singular values: $Z \sim s^0$.

**Comparison**

The benchmark is shown below. The relative error with BTRG is not only smaller than with TRG for all bond dimensions $\chi$, it also drops off faster with $\chi$ *and* $\beta$. The improved accuracy of BTRG can be attributed to the fact that the site tensors take some of the environment into account.

```julia
error_vs_χ(BTRG)
error_vs_β(BTRG; χ = 24)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_btrg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG and BTRG" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/benchmark_btrg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG and BTRG" style="width: 1000px; max-width: 80%;">
</div>
```

## [HOTRG](@id tnr-hotrg)

HOTRG [xie2012](@cite) generalizes the idea of TRG in a different way. Instead of splitting each tensor into two and combining four of them, HOTRG merges two neighboring tensors into one. First in one lattice direction, and then in the other. By taking two tensors into account, the method outperforms TRG. However, it comes at an increased computational cost of $\mathcal{O}(\chi^7)$.

**Vertical step**

Instead of performing a truncated SVD on a single tensor $T$, we combine two of them into a tensor $M$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_define_m_light.svg" alt="hotrg_define_m" style="width: 362px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/hotrg_define_m.svg" alt="hotrg_define_m" style="width: 362px; max-width: 80%;">
</div>
```

The next step is to insert a projection $U_xU_x^\dagger$ on the bonds between two tensors $M$. This way, two legs are combined into one of dimension $\chi$ in a locally optimal way:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_truncation_light.svg" alt="hotrg_truncation" style="width: 722px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/hotrg_truncation.svg" alt="hotrg_truncation" style="width: 722px; max-width: 80%;">
</div>
```

To obtain the truncated singular vectors that make up the isometry $U_x$, one could use an SVD $M = UsV^\dagger$. However, it is much more cost effective to perform truncated hermitian eigenvalue decompositions for $MM^\dagger$ and $M^\dagger M$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_isometries_light.svg" alt="hotrg_isometries" style="width: 1190px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/hotrg_isometries.svg" alt="hotrg_isometries" style="width: 1190px; max-width: 80%;">
</div>
```

The isometry $U_x$ is built from either $U$ or $V$, whichever has the smallest sum of discarded eigenvalues. We can then combine two tensors $T$ into one coarse grained tensor $T'$ as follows:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_contract_vertical_light.svg" alt="hotrg_contract_vertical" style="width: 559px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/hotrg_contract_vertical.svg" alt="hotrg_contract_vertical" style="width: 559px; max-width: 80%;">
</div>
```

The full vertical step is:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_step_vertical_light.svg" alt="hotrg_step_vertical" style="width: 1038px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/hotrg_step_vertical.svg" alt="hotrg_step_vertical" style="width: 1038px; max-width: 80%;">
</div>
```

**Horizontal step**

We repeat this procedure by combining two tensors in the horizontal direction:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_contract_horizontal_light.svg" alt="hotrg_contract_horizontal" style="width: 477px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/hotrg_contract_horizontal.svg" alt="hotrg_contract_horizontal" style="width: 477px; max-width: 80%;">
</div>
```

The final tensor network:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/hotrg_step_horizontal_light.svg" alt="hotrg_step_horizontal" style="width: 892px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/hotrg_step_horizontal.svg" alt="hotrg_step_horizontal" style="width: 892px; max-width: 80%;">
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
<img class="docs-light-only" src="../figures/tnr/benchmark_hotrg_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG and HOTRG" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/benchmark_hotrg.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG and HOTRG" style="width: 1000px; max-width: 80%;">
</div>
```

## [Internal Correlations](@id tnr-internal-correlations)

A class of unphysical fixed point tensors of TRG are the so called **corner double line (CDL) tensors** [gu2009](@cite). Their structure is the following:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/cdl_tensor_light.svg" alt="cdl_tensor" style="width: 389px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/cdl_tensor.svg" alt="cdl_tensor" style="width: 389px; max-width: 80%;">
</div>
```

As the figure below makes clear, the short distance information in the red loops survives the renormalization step. This information takes up some of the bond dimension, which means there are fewer degrees of freedom left for what actually matters.

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/cdl_trg_light.svg" alt="cdl_trg" style="width: 984px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/cdl_trg.svg" alt="cdl_trg" style="width: 984px; max-width: 80%;">
</div>
```

We can make this more concrete by looking at the spectrum of singular values off criticality. In the disordered phase $\beta < \beta_c$, we expect that the fixed point tensor is a trivial tensor $T = T_\mathrm{trivial}$, which has only one nonzero singular value. On the other hand, the fixed point tensor in the symmetry broken phase $\beta > \beta_c$ should be $T = T_\mathrm{trivial} \oplus T_\mathrm{trivial}$. This has two nonzero singular values. Only at criticality do we expect an infinite dimensional tensor.

To obtain the spectrum, we write a custom TNRKit `Finalizer`. This holds a function, in our case `spectrum!`, which is performed at the end of each iteration and returns data. This is the same data that is returned by the `run!` function. Our function returns the singular values normalized by the largest one.

```julia
# normalize the tensor as usual, then return its singular values divided by the largest one
function spectrum!(scheme)
    TNRKit.finalize!(scheme)
    s = sort(collect(svd_vals(coarse_tensor(scheme))); rev = true)
    return s ./ first(s)
end

# the singular values at every step, starting with the initial tensor (step 0)
function spectra(scheme, β; χ = 24, steps = 24)
    finalizer = Finalizer(spectrum!, Vector{Float64})
    return run!(scheme(classical_ising(β)), truncrank(χ), maxiter(steps), finalizer; verbosity = 0)
end
```

Contrary to the true fixed points, if we plot the spectrum obtained by TRG, there are a number of large singular values:

```julia
spectra(TRG, 0.42) # disordered phase, expect 1 nonzero s
spectra(TRG, 0.46) # symmetry broken phase, expect 2 nonzero s
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/spectrum_trg_light.svg" alt="spectrum_trg" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/spectrum_trg.svg" alt="spectrum_trg" style="width: 1000px; max-width: 80%;">
</div>
```

## [LoopTNR](@id tnr-looptnr)

Arguably, the gold standard TNR method is LoopTNR [yang2017](@cite), which scales as $\mathcal{O}(\chi^6)$ just like TRG but with a much larger prefactor. As opposed to TRG, LoopTNR works with a $2 \times 2$ unit cell:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/looptnr_unitcell_light.svg" alt="looptnr_unitcell" style="width: 226px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/looptnr_unitcell.svg" alt="looptnr_unitcell" style="width: 226px; max-width: 80%;">
</div>
```

Generally, the scheme is initialized with identical tensors $T = T_A = T_B$, but TNRKit allows for an asymmetric implementation. The two tensors will differ after the first iteration.

```julia
scheme = LoopTNR(T)
scheme = LoopTNR(TA, TB)
```

**Step 1**

To combat spurious entanglement degrees of freedom, LoopTNR implements an **entanglement filtering (EF)** algorithm. By repeatedly applying QR decompositions along the loop of the unit cell, projectors are obtained. The filtered unit cell is then:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/looptnr_filtering_light.svg" alt="looptnr_filtering" style="width: 351px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/looptnr_filtering.svg" alt="looptnr_filtering" style="width: 351px; max-width: 80%;">
</div>
```

For example, the filtering algorithm gets rid of the red loops in the CDL network:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/looptnr_filter_cdl_light.svg" alt="looptnr_filter_cdl" style="width: 675px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/looptnr_filter_cdl.svg" alt="looptnr_filter_cdl" style="width: 675px; max-width: 80%;">
</div>
```

**Step 2**

In the second step, the unit cell is approximated by an octagon of three-leg tensors $S_1, \ldots, S_8$ through the cost function:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/looptnr_cost_light.svg" alt="looptnr_cost" style="width: 758px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/looptnr_cost.svg" alt="looptnr_cost" style="width: 758px; max-width: 80%;">
</div>
```

The legs of these new tensors have dimensions $\chi$. As an initial guess, a truncated SVD of the tensors $T_A, T_B$ is performed. The tensors $S_i$ are further optimized by fixing all but one $S_k$, and minimizing $\mathcal{L}(S_k)$. This is a linear problem and can be solved using a dense linear solver (default) or Krylov methods (`LoopParameters(; krylov = true)`). We then iterate over $S_k$, solving the linear problem for each one until (by default):

```math
||\mathrm{plaquette} - \mathrm{octagon}||^2 / ||\mathrm{plaquette}||^2 < 10^{-9}
```

or we have reached 20 iterations. The coarse grained lattice is obtained as follows:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/looptnr_step_light.svg" alt="looptnr_step" style="width: 857px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/looptnr_step.svg" alt="looptnr_step" style="width: 857px; max-width: 80%;">
</div>
```

where:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/looptnr_recombine_light.svg" alt="looptnr_recombine" style="width: 735px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/looptnr_recombine.svg" alt="looptnr_recombine" style="width: 735px; max-width: 80%;">
</div>
```

As in TRG, the number of tensors after each iteration is halved and the lattice is rotated by 45 degrees.

**Comparison**

The relative error of the free energy for LoopTNR is shown below. Note that at large bond dimensions, the default tolerance is already met by the initial guess, so no sweeps are done at all. We therefore lower it from $10^{-9}$ to $10^{-12}$ using the TNRKit `stopcrit` type.

!!! warning "TNRKit 0.8.0"
    The data below was generated with a regularized linear solve in LoopTNR, which is not part of TNRKit 0.8.0. With that version, some points have a much larger error.

```julia
# sweep until the cost drops below 1e-12 instead of 1e-9
loop_params = LoopParameters(;
    sweeping = maxiter(20) & convcrit(1.0e-12, (steps, cost) -> abs(cost[end])),
)
error_vs_χ(LoopTNR; params = (loop_params,))
error_vs_β(LoopTNR; χ = 24, params = (loop_params,))
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_looptnr_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG and LoopTNR" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/benchmark_looptnr.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG and LoopTNR" style="width: 1000px; max-width: 80%;">
</div>
```

We can also take a look at the singular values. We now see that all but one or two, depending on the phase, drop off. This is the expected behavior.

```julia
spectra(LoopTNR, 0.42) # disordered phase, expect 1 nonzero s
spectra(LoopTNR, 0.46) # symmetry broken phase, expect 2 nonzero s
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/spectrum_looptnr_light.svg" alt="spectrum_looptnr" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/spectrum_looptnr.svg" alt="spectrum_looptnr" style="width: 1000px; max-width: 80%;">
</div>
```

**Nuclear norm regularization**

An alternative to entanglement filtering is **nuclear norm regularization (NNR)** [homma2024a](@cite). Instead of removing internal correlations beforehand, we add a penalty to the cost function:

```math
\mathcal{L}(\{S_i\}) + \xi \sum_i ||S_i||_*
```

The nuclear norm $||S_i||_*$ is the sum of the singular values of $S_i$, viewed as a matrix between its new leg and the two others. Superfluous singular values make this sum larger without improving the approximation, so the optimization pushes them to zero. In TNRKit, $\xi$ starts at $10^{-5}$ and is lowered after each sweep to at least $10^{-7}$.

NNR is turned on in `LoopParameters`, which skips Step 1. It gives errors of the same order as entanglement filtering away from criticality, but it is less accurate at $\beta_c$ for most bond dimensions. In practice, it also yields a more stable spectrum at criticality.

```julia
nnr = LoopParameters(;
    nuclear_norm = true,
    sweeping = maxiter(50) & convcrit(1.0e-12, (steps, cost) -> abs(cost[end])),
)
error_vs_χ(LoopTNR; params = (nnr,))
error_vs_β(LoopTNR; χ = 24, params = (nnr,))
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/tnr/benchmark_looptnr_with_nnr_light.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG, LoopTNR and LoopTNR with NNR" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/tnr/benchmark_looptnr_with_nnr.svg" alt="Relative error of the free energy against the bond dimension χ at βc (left) and against the inverse temperature β at χ = 24 (right), for TRG, BTRG, HOTRG, LoopTNR and LoopTNR with NNR" style="width: 1000px; max-width: 80%;">
</div>
```

## Comparison: Which Scheme to Use?

| Scheme | Cost | Removes internal correlations | 3D version in TNRKit |
|:--|:--|:-:|:-:|
| TRG | $\mathcal{O}(\chi^6)$ | ✗ | ✗ |
| BTRG | $\mathcal{O}(\chi^6)$ | ✗ | ✗ |
| HOTRG | $\mathcal{O}(\chi^7)$ | ✗ | HOTRG_3D |
| LoopTNR | $\mathcal{O}(\chi^6)$, large prefactor | ✓ | ✗ |

At equal bond dimension, LoopTNR is by far the most accurate: at $\chi = 8$ it already beats TRG at $\chi = 32$. However, each LoopTNR iteration is much more expensive and runtimes are longer.

Which scheme to use depends on the specific problem at hand. For the 2D classical Ising model:
- **BTRG** is a good default for the free energy. It is as fast as TRG, but much more accurate.
- **HOTRG** is mainly useful in higher dimensions. In 2D, BTRG is both faster and more accurate.
- **LoopTNR** is the best choice for higher accuracy. It is the only scheme of the four that we discussed which reproduces the correct fixed points of gapped phases.

In this tutorial, we only scratched the surface of the algorithms that TNRKit has to offer. Other TNR algorithms are: 
- **Anisotropic TRG (ATRG)** [adachi2020](@cite), which is particularly cheap and can be used in any dimension.
- The **corner transfer matrix (CTM) family** [baxter1981, nishino1996](@cite), which extends to non-square lattices.
- **Symmetric LoopTNR (SLoopTNR)** [yang2017](@cite), which enforces the lattice symmetries in LoopTNR. Actually, this version could be used for our isotropic Ising model.
- ...

