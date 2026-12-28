# [Intro to TNR: Levin-Nave Tensor Renormalization Group](@id trg)

[TNRKit.jl](https://github.com/QuantumKitHub/TNRKit.jl) is a Julia package that aims to implement as many **tensor network renormalization (TNR)** schemes as possible. It provides a symmetry-aware framework for constructing tensor network representations of partition functions and coarse graining them using methods such as **TRG** [levin2007](@cite), **HOTRG** [xie2012](@cite), and **LoopTNR** [yang2017](@cite). TNRKit is built on top of the [TensorKit.jl](https://github.com/QuantumKitHub/TensorKit.jl) package, where symmetries (like $\mathbb{Z}_N$, $\mathsf{U}(1)$, fermion parity...) can be exploited for computational speed, stability, and memory reduction. Several models like the classical Ising model, clock model, XY model, six vertex model and many more are included. Moreover, you can [build your own models](@ref custom-models) as well!

In this tutorial, we provide an introduction to TNRKit by building the simplest TNR scheme, the Levin-Nave **Tensor Renormalization Group (TRG)**. Taking the 2D classical Ising model as an example, we implement the scheme from scratch using TensorKit, and compare to the TNRKit interface. In going through this first example, we assume the reader is familiar with tensor networks, but no prior knowledge about TNR is required as we aim to keep this discussion as beginner-friendly as possible. That said, it is a good idea to read the original paper [Vanthilt2026TNRKit](@cite):

> V. Vanthilt, A. Naravane, C. Meng and A. Ueda, A practical introduction to tensor network renormalization with TNRKit.jl, SciPost Phys. Codebases 77 (2026), [doi:10.21468/SciPostPhysCodeb.77](https://doi.org/10.21468/SciPostPhysCodeb.77).

To keep this tutorial intuitive and simple, we restrict ourselves to the basic functionality of TNRKit. A more in-depth elaboration can be found in the [Advanced](@ref trg-character-expansion) section at the end of this tutorial, the subsequent tutorials, or the [documentation](@ref Library-documentation).

```@example trg
using TensorKit
import MatrixAlgebraKit as MAK
import TNRKit
nothing # hide
```

## [Constructing the Tensor Network Representation](@id trg-constructing-the-tensor-network-representation)

### Partition Function as a Tensor Network

The partition function for the **2D classical Ising model** on a square lattice is:

```math
Z = \sum_{\{\sigma = \pm 1\}} \prod_{(x, \hat{\mu})} \mathrm{e}^{\beta \sigma_x \sigma_{x+\hat{\mu}}} \tag{1}
```

where $\sigma_x$ is the spin at site $x$ and $(x, \hat{\mu})$ represents a link from site $x$ to site $x + \hat{\mu}$. This model has a global $\mathbb{Z}_2$ symmetry as the energy $H[{\sigma}] = -\beta \sum_{(x, \hat{\mu})} \sigma_x \sigma_{x + \hat{\mu}}$ remains invariant under the spin-flip transformation $\sigma_x \rightarrow -\sigma_x, \forall x$. In this construction, the spins are placed on the vertices, while the Boltzmann weights $W_{\sigma_x \sigma_{x + \hat{\mu}}} = \mathrm{e}^{\beta \sigma_x \sigma_{x+\hat{\mu}}}$ live on the edges of the lattice. We can translate Equation 1 into the language of **tensor networks** by writing the Boltzmann weights as matrices:

```math
W_{\sigma \sigma'} = \bra{\sigma}W\ket{\sigma'} = \begin{pmatrix} \mathrm{e}^{\beta} & \mathrm{e}^{-\beta} \\ \mathrm{e}^{-\beta} & \mathrm{e}^{\beta} \end{pmatrix}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/boltzmann_light.svg" alt="boltzmann.svg" style="width: 171px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/boltzmann.svg" alt="boltzmann.svg" style="width: 171px; max-width: 80%;">
</div>
```

Here, the first matrix index corresponds to $\ket{\sigma = +1}$ and the second index is $\ket{\sigma = -1}$. The partition function can now be expressed as the contraction of the tensor network shown below:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/partition_function1_light.svg" alt="partition_function1.svg" style="width: 307px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/partition_function1.svg" alt="partition_function1.svg" style="width: 307px; max-width: 80%;">
</div>
```

### Character Expansion

To go over to a representation with tensors living on the lattice sites, we factorize the Boltzmann weights using an eigenvalue decomposition:

```math
W_{\sigma \sigma'} = \sum_{q} O_{\sigma q} \lambda_q O_{q \sigma'}^\mathrm{T} = \sum_{q} M_{\sigma q} M_{q \sigma'}^\mathrm{T} \hspace{2cm} M_{\sigma q} = O_{\sigma q} \sqrt{\lambda_q}
```

This is called a **character expansion**. The resulting tensor network is:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/partition_function12_light.svg" alt="partition_function12.svg" style="width: 797px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/partition_function12.svg" alt="partition_function12.svg" style="width: 797px; max-width: 80%;">
</div>
```

In the case of the Ising model, the factorization is given by:

```math
M_{\sigma q} = \begin{pmatrix} \sqrt{\cosh \beta} & \sqrt{\sinh \beta} \\ \sqrt{\cosh \beta} & -\sqrt{\sinh \beta} \end{pmatrix}
```

Once this is done, the original spin degrees of freedom can be traced out, leaving an initial tensor built from the four matrices surrounding each vertex:

```math
T_{ldur} = \sum_\sigma M_{l \sigma}^\mathrm{T} M_{d \sigma}^\mathrm{T} M_{\sigma u} M_{\sigma r}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/four_m_to_t_light.svg" alt="four_m_to_t.svg" style="width: 355px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/four_m_to_t.svg" alt="four_m_to_t.svg" style="width: 355px; max-width: 80%;">
</div>
```

The resulting tensor network is made out of tensors $T^{(x)}$ situated at the vertices. Due to translation symmetry, we only need to store one tensor because it is the same everywhere.

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/partition_function123_light.svg" alt="partition_function123.svg" style="width: 1287px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/partition_function123.svg" alt="partition_function123.svg" style="width: 1287px; max-width: 80%;">
</div>
```

!!! note "Legs convention"
    We employ the convention from TNRKit where legs are ordered as follows: left ($l$), down ($d$), up ($u$), right ($r$). In practice, $T$ is defined as a `TensorMap` from $\mathbb{C}_u \otimes \mathbb{C}_r \rightarrow \mathbb{C}_l \otimes \mathbb{C}_d$.

The character expansion is essentially a change of basis to a more obvious one; The partition function is now expressed in the basis of irreducible representations (irreps) labeled by the charge $q$. Moreover, the symmetry of the model is manifest as the tensor $T$ (viewed as a matrix) is **block-diagonal**. This is explained [here](@ref trg-character-expansion). For the Ising model, the $\mathbb{Z}_2$ symmetry ensures that $T_{ldur} \sim \delta_{(l + d + u + r)\mod 2, 0}$.

### TNRKit

We can calculate the initial tensor for the Ising model as follows:

```@example trg
function classical_ising(β::Real)
    c = sqrt(cosh(β))
    s = sqrt(sinh(β))
    M = TensorMap(Float64[c s; c -s], ℂ^2, ℂ^2) # lives on the edges

    δ = zeros(Float64, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2) # lives on the vertices
    for i in 1:2
        δ[i, i, i, i] = 1.0
    end

    # combine four M matrices surrounding a site into one T tensor
    @plansor T[-1 -2; -3 -4] := δ[1 2; 3 4] * adjoint(M)[-1; 1] * adjoint(M)[-2; 2] * M[3; -3] * M[4; -4]
    return T
end

β = 1.0
classical_ising(β)
```

Notice that half the elements are indeed zero. TensorKit allows for the implementation of symmetric tensors where only the nonzero elements are stored. Furthermore, this provides an increase in computational efficiency and excludes symmetry breaking perturbations stemming from numerical inaccuracies. In TNRKit, the initial tensor is obtained via `classical_ising`. This returns the symmetric tensor by default.

```@example trg
TNRKit.classical_ising(β)          # Z2 symmetry
TNRKit.classical_ising(Z2Irrep, β) # Z2 symmetry
TNRKit.classical_ising(Trivial, β) # no symmetry
```

## Tensor Network Renormalization

### Motivation

In general, there exists no closed-form solution of the partition function (the 2D Ising model is an [exception](https://en.wikipedia.org/wiki/Ising_model#:~:text=Onsager%27s%20exact%20solution)). For a $1 \times 1$ torus, $Z$ is equal to the trace of the initial tensor $\mathrm{Tr}[T] = \sum_{a, b} T_{abba}$. This corresponds to gluing the horizontal and vertical legs respectively:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/1x1_light.svg" alt="1x1.svg" style="width: 433px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/1x1.svg" alt="1x1.svg" style="width: 433px; max-width: 80%;">
</div>
```

In order to probe larger system sizes, for example an $L \times L$ torus, we would have to patch $L^2$ tensors together (see Figure above). However, calculating the partition function of this system is computationally infeasible. Not only would we have to contract $L^2$ tensors with four legs of dimension $d$ each, but the dimension of the resulting tensor would be $d^{4L}$. The question is then, how can we approximate this resulting tensor?

To tackle this problem, ideas from the **renormalization group** are borrowed. We want to lower the dimension of the tensors that represent larger systems, by reducing the number of degrees of freedom. Essentially, the initial tensor is grown to larger lattices while discarding irrelevant (short distance) information along the way. This is called **coarse graining**. The TRG algorithm accomplishes this in 2 steps: a **singular value decomposition (SVD)** followed by a contraction.

### Levin-Nave TRG

**Step 1** 

The tensors $T$ are split into pairs of three-leg tensors via an SVD. Note that the singular values $s_i$ are absorbed in the tensors $A, B$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/svd_split_light.svg" alt="svd_split.svg" style="width: 769px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/svd_split.svg" alt="svd_split.svg" style="width: 769px; max-width: 80%;">
</div>
```

Since the SVD is a matrix factorization, legs need to be grouped together. This is done in two ways, depending on whether the position of $T$ in the lattice is even or odd:

```math
T^{\mathrm{e}}_{ldur} = \sum_{i=1}^{d^2} (U_{ldi} \sqrt{s_i}) (\sqrt{s_i} V_{iur}^\dagger) \approx \sum_{i=1}^{\chi} A_{ldi} B_{iur} \\
T^{\mathrm{o}}_{ldur} = \sum_{i=1}^{d^2} (\tilde{U}_{dri} \sqrt{\tilde{s}_i}) (\sqrt{\tilde{s}_i} \tilde{V}_{ilu}^\dagger) \approx \sum_{i=1}^{\chi} C_{dri} D_{ilu}
```

This is shown in the Figure below:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/svd12_light.svg" alt="svd12.svg" style="width: 855px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/svd12.svg" alt="svd12.svg" style="width: 855px; max-width: 80%;">
</div>
```

The **truncation** to the largest $\chi \leq d^2$ singular values is exactly the coarse graining step: the unimportant information is discarded, while the important part is kept.

!!! note "Singular value decomposition"
    There is a good reason for choosing a truncated SVD for coarse graining; When using the Frobenius norm, this gives the best approximation of a given tensor by another lower rank tensor.

**Step 2**

After performing the truncated SVDs, one can recognize plaquettes of four tensors forming in the tensor network (grey squares):

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/trg_step_light.svg" alt="trg_step.svg" style="width: 841px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/trg_step.svg" alt="trg_step.svg" style="width: 841px; max-width: 80%;">
</div>
```

Contracting these plaquettes gives rise to a new square tensor network of four-leg tensors $T'$, rotated by 45 degrees. The new tensors have dimension $\chi^4$ and are given by:

```math
T'_{ldur} = \sum_{\alpha \beta \gamma \delta} D_{d \alpha \delta} B_{l \beta \alpha} C_{\beta \gamma u} A_{\gamma \delta r}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/trg/abcd_to_t_light.svg" alt="abcd_to_t.svg" style="width: 377px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/trg/abcd_to_t.svg" alt="abcd_to_t.svg" style="width: 377px; max-width: 80%;">
</div>
```

Notice that the resulting tensor network also **contains half as many tensors**, thus one coarse grained tensor $T'$ represents two original lattice sites. This is exactly what we were after, a tensor for a larger system but with limited dimension! After $K$ iterations, we are left with a single tensor which represents a lattice of size $2^{K/2} \times 2^{K/2}$. Taking the trace, we have calculated the partition function for that system. The computational cost of the Levin-Nave TRG algorithm scales as $\mathcal{O}(\chi^6)$.

!!! warning "Limitation of TRG"
    Despite its many successes, TRG is not without shortcomings. A major problem is that it fails to reproduce the correct fixed points of gapped phases. This is due to a phenomenon in cyclic networks called **internal correlations** [gu2009](@cite). The limitation of TRG points to the need for more sophisticated coarse graining schemes, under the broader heading of TNR. The [next tutorial](@ref tnr) covers a variety of these schemes.

### TNRKit

We store the tensor in a mutable container:

```@example trg
mutable struct TRG
    T::AbstractTensorMap

    function TRG(T::AbstractTensorMap)
        return new(T)
    end
end
nothing # hide
```

!!! note 
    For more sophisticated TNR schemes, like **LoopTNR**, the tensor network is built out of unit cells containing more than one tensor. Hence, these schemes store multiple tensors in a single container.

In TNRKit, this is provided by the `TRG` struct. The SVD and plaquette contraction step are implemented as follows:

```@example trg
function SVD12(T::AbstractTensorMap, trunc::MAK.TruncationStrategy)
    U, S, Vᴴ, _ = svd_trunc(T; trunc = trunc)
    return U * sqrt(S), sqrt(S) * Vᴴ # absorb singular values symmetrically
end


function step!(scheme::TRG, trunc::MAK.TruncationStrategy)
    A, B = SVD12(scheme.T, trunc)
    Tp = transpose(scheme.T, ((2, 4), (1, 3))) # group legs as (lu) -> (dr) instead of (ur) -> (ld)
    C, D = SVD12(Tp, trunc)
    @plansor scheme.T[-1 -2; -3 -4] := D[-2; 1 2] * B[-1; 4 1] * C[4 3; -3] * A[3 2; -4]
end
nothing #hide
```

In practice, the tensors are normalized at each step to prevent them growing exponentially. The default normalization factor in TNRKit is the trace on a $1 \times 1$ torus $n = \mathrm{Tr} [T]$. Moreover, after $K$ iterations, the final normalized tensor $T_K / n_K$ is all that is stored. When running a TNR scheme, the data that is returned are the $1 \times 1$ norms $n_0, ..., n_K$.

!!! note "Normalization"
    TNRKit supports other normalization methods and these are handled through `Finalizer`s. For example, normalization using a $2 \times 2$ torus is possible with `two_by_two_Finalizer` and should be more stable. You can also implement your own `Finalizer`.

Our implementation of the algorithm is shown in the code cell below. The `run!` function returns the array of $1 \times 1$ norms $n_0, ..., n_K$.

```@example trg
function finalize!(scheme::TRG) # called after each iteration step, normalizes T
    n = norm(@tensor scheme.T[1 2; 2 1])
    scheme.T /= n
    return n
end


function run!(scheme::TRG, trunc::MAK.TruncationStrategy, maxiter::Int)
    data = Vector{Float64}()
    push!(data, finalize!(scheme)) # by default, the initial norm n0 is stored

    steps = 0
    while steps < maxiter
        step!(scheme, trunc)
        push!(data, finalize!(scheme))
        steps += 1
    end
    return data
end
nothing # hide
```

Combining the normalization factors over $K$ iteration steps, the **free energy density** of a system of size $N = 2^K$ can be calculated via:

```math
Z = n_0^N \mathrm{tTr}[(T_0/n_0)^{\otimes N}] = n_0^N n_1^{N/2} \mathrm{tTr}[(T_1/n_1)^{\otimes N/2}] = \ldots = n_0^N n_1^{N/2} \ldots n_K
```
```math
\implies f = - \frac{1}{\beta} \frac{\ln Z}{N} = - \frac{1}{\beta} \sum_{k=0}^K \frac{\ln n_k}{2^k}
```

```@example trg
function free_energy(data::Vector{Float64}, β::Real)
    lnz = sum(log(z) / 2^(i-1) for (i, z) in enumerate(data))
    return -lnz / β
end
nothing # hide
```

Putting everything together, we can calculate the free energy density of the critical Ising model in a couple of seconds:

```@example trg
β = TNRKit.ising_βc # critical temperature

T = classical_ising(β)
scheme = TRG(T)
data = run!(scheme, truncrank(16), 15) # run for 15 iterations with χ = 16

free_energy(data, β)
```

In TNRKit, the algorithm is performed as follows:

```@example trg
T = TNRKit.classical_ising(β)
scheme = TNRKit.TRG(T)
data = TNRKit.run!(scheme, truncrank(16), TNRKit.maxiter(15)) # custom maxiter(n) object

TNRKit.free_energy(data, β)
```

!!! note
    The third argument of the `run!` function is of the type `stopcrit`, which is a functor that returns `false` on the last iteration. Built-in criterions are `maxiter(n)` which is `false` when `steps >= n`, or `convcrit(Δ, f)` which is `false` when `Δ >= f(steps, data)`. These can also be combined into multiple criteria with the `&` operator. Furthermore, the `run!` function has optional arguments to specify the `Finalizer`, whether or not to finalize the initial tensor with `finalize_beginning`, and a `verbosity` argument.

## [Advanced: Character Expansion](@id trg-character-expansion)

When the energy or action possesses a group symmetry $G$, the most systematic route to building a tensor network is using the character expansion. The Boltzmann weight is $\mathrm{e}^{-S_\mathrm{link}(g)}$, where $g \in G$ connects two lattice variables as $\ket{\sigma_{x + \hat{\mu}}} = g \ket{\sigma}$. Since this is a [class function](https://en.wikipedia.org/wiki/Class_function), it can be expanded in the **characters of irreps** $\chi_\Gamma(g)$:

```math
\mathrm{e}^{-S_\mathrm{link}(g)} = \sum_\Gamma c_\Gamma \chi_\Gamma(g) \hspace{2cm} c_\Gamma = \frac{d_\Gamma}{|G|} \sum_{g \in G} \mathrm{e}^{-S_\mathrm{link}(g)} \chi_\Gamma^*(g)
```

with $d_\Gamma$ the dimension of the irrep. Especially for continuous group symmetries, like $\mathsf{U}(1)$ or $\mathsf{SU}(N)$, the character expansion is useful since it gives the *discrete* basis necessary for tensor networks. In this case:

```math
c_\Gamma = d_\Gamma \int \mathrm{d}g \, \mathrm{e}^{-S_\mathrm{link}(g)} \chi_\Gamma^*(g)
```

where $\mathrm{d}g$ is the [Haar measure](https://en.wikipedia.org/wiki/Haar_measure). After inserting the expansion on every bond, the link variables $\Gamma_{(x, \hat{\mu})}$ are introduced. The group integration at each vertex then enforces a constraint such that the **tensor product of the incoming irreps contain the trivial representation**. Hence, the tensors living on the vertices are block-diagonal in this basis.

**Example**

Consider the **2D classical clock model**, which is the $\mathbb{Z}_N$ generalization of the Ising model:

```math
Z = \sum_{\{\sigma = 0, \ldots, N-1\}} \prod_{(x, \hat{\mu})} \mathrm{e}^{\beta \cos[2\pi(\sigma_x - \sigma_{x + \hat{\mu}})/N]}
```

Because the Boltzmann weights depend only on the difference $g = (\sigma_x - \sigma_{x + \hat{\mu}}) \mod N$, it can be expanded in the characters of irreps of $\mathbb{Z}_N$, which are $\chi_q(g) = \mathrm{e}^{2\pi i g q / N}$ for $q = 0, \ldots, N-1$:

```math
\mathrm{e}^{\beta \cos(2\pi g/N)} = \sum_{q = 0}^{N-1} c_q \mathrm{e}^{2\pi i g q / N} \hspace{2cm} c_q = \frac{1}{N} \sum_{g = 0}^{N-1} \mathrm{e}^{\beta \cos(2\pi g/N)} \mathrm{e}^{-2\pi i g q / N}
```

Notice that this is just a **discrete Fourier transform**. Inserting the expansion at every bond, we can carry out the sum over spins at site $x$ which enforces a $\mathbb{Z}_N$ conservation law:

```math
\sum_{\sigma_x = 0}^{N-1} \mathrm{e}^{2\pi i \sigma_x (q_{x, \hat{1}} + q_{x, \hat{2}} - q_{x - \hat{1}, \hat{1}} - q_{x - \hat{2}, \hat{2}}) / N} = N \delta_{(q_{x, \hat{1}} + q_{x, \hat{2}} - q_{x - \hat{1}, \hat{1}} - q_{x - \hat{2}, \hat{2}}) \mod N, 0}
```

