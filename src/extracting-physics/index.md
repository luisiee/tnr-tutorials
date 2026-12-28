# [Extracting Physics](@id phys)

In the previous tutorials, we coarse grained the partition function and used the normalization factors to compute the free energy. This is a convenient benchmark, but usually not the quantity we are most interested in. What is the magnetization? Which phase is the system in? And if it is critical, which universality class does it belong to? In this tutorial, we show how to answer these questions with TNRKit.

We need two additional ingredients:

1. **Impurity tensors**. An expectation value is the ratio of two tensor networks, where one contains extra operators. By coarse graining these impurities along with the rest of the network, we can [**measure observables**](@ref phys-measuring-observables) such as the magnetization.

2. **The fixed point tensor**. In a gapped phase, it tells us the ground state degeneracy, which we use to [**identify phases**](@ref phys-identifying-phases). We briefly mentioned this in the [last tutorial](@ref tnr-internal-correlations). At criticality, it contains the [**data of the conformal field theory (CFT)**](@ref phys-cft-data): the central charge, scaling dimensions and conformal spins.

As before, we use the **2D classical Ising model** as an example.

```julia
using TNRKit
using TensorKit
```

## [Measuring Observables](@id phys-measuring-observables)

### Impurity Tensors

Consider the partition function:

```math
Z = \sum_{\{ \sigma = \pm 1 \}} \prod_{(x, \hat{\mu})} \mathrm{e}^{\beta \sigma_x \sigma_{x + \hat{\mu}}} \prod_y \mathrm{e}^{\beta h \sigma_y} \tag{1}
```

where $\sigma_x$ is the spin at site $x$ and $h$ is the strength of the magnetic field. Note that the global $\mathbb{Z}_2$ symmetry is explicitly broken for nonzero $h$.

!!! note "Symmetric tensors"
    In this section, we always work with tensors without symmetry, even at zero field strength $h$. The reason for this is that impurity tensors, introduced shortly, transform non-trivially.

Completely analogous to [the first tutorial](@ref trg-constructing-the-tensor-network-representation), we can translate Equation 1 into the language of tensor networks by defining:

```math
W_{\sigma \sigma'} = \bra{\sigma}W\ket{\sigma'} = \begin{pmatrix} \mathrm{e}^{\beta} & \mathrm{e}^{-\beta} \\ \mathrm{e}^{-\beta} & \mathrm{e}^{\beta} \end{pmatrix} \hspace{2cm} V_{\sigma_1 \sigma_2; \sigma_1' \sigma_2'} = \bra{\sigma_1 \sigma_2}V\ket{\sigma_1' \sigma_2'} = \mathrm{e}^{\beta h \sigma_1} \delta_{\sigma_1, \sigma_2, \sigma_1', \sigma_2'}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/boltzmann_field_light.svg" alt="boltzmann_field" style="width: 391px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/boltzmann_field.svg" alt="boltzmann_field" style="width: 391px; max-width: 80%;">
</div>
```

We split the Boltzmann weights using an eigenvalue decomposition, and absorb four half-weights into a site:

```math
T_{ldur} = \sum_\sigma M_{l \sigma}^\mathrm{T} M_{d \sigma}^\mathrm{T} V_\sigma M_{\sigma u} M_{\sigma r}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/field_four_m_to_t_light.svg" alt="field_four_m_to_t" style="width: 355px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/field_four_m_to_t.svg" alt="field_four_m_to_t" style="width: 355px; max-width: 80%;">
</div>
```

The resulting tensor network is:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/field_partition_function123_light.svg" alt="field_partition_function123" style="width: 1287px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/field_partition_function123.svg" alt="field_partition_function123" style="width: 1287px; max-width: 80%;">
</div>
```

If we now want to calculate the **magnetization density**:

```math
m = \frac{1}{N} \sum_x \sigma_x
```

we need to insert spins $\sigma_x$ into the partition function. $\langle m \rangle$ is then a ratio of two networks, one with $\sigma_x$ inserted. This is achieved by defining an **impurity tensor**:

```math
[S_1]_{ldur} = \sum_\sigma M_{l \sigma}^\mathrm{T} M_{d \sigma}^\mathrm{T} V_\sigma \sigma M_{\sigma u} M_{\sigma r}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/impurity_tensor_light.svg" alt="impurity_tensor" style="width: 355px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/impurity_tensor.svg" alt="impurity_tensor" style="width: 355px; max-width: 80%;">
</div>
```

A generalization to **higher order moments** of the magnetization is possible with:

```math
[S_k]_{ldur} = \sum_\sigma M_{l \sigma}^\mathrm{T} M_{d \sigma}^\mathrm{T} V_\sigma \sigma^k M_{\sigma u} M_{\sigma r}
```

Since $\sigma^2 = 1$, the even-order impurity tensors are initially equal to $T$, and the odd ones to $S_1$. After the first RG step this is no longer the case.

### ImpurityHOTRG

The HOTRG algorithm [xie2012](@cite) can easily be adjusted to calculate expectation values of observables. For example, to obtain the average magnetization density, we should take the local average at each RG step:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/impurity_hotrg_order1_light.svg" alt="impurity_hotrg_order1" style="width: 739px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/impurity_hotrg_order1.svg" alt="impurity_hotrg_order1" style="width: 739px; max-width: 80%;">
</div>
```

Networks for higher order moments are renormalized with the help of the binomial theorem [morita2019](@cite):

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/impurity_hotrg_order2_light.svg" alt="impurity_hotrg_order2" style="width: 1038px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/impurity_hotrg_order2.svg" alt="impurity_hotrg_order2" style="width: 1038px; max-width: 80%;">
</div>
```

After $K$ iterations, the average magnetization density for a system of size $2^K \times 2^K$ is then:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/impurity_expectation_light.svg" alt="impurity_expectation" style="width: 499px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/impurity_expectation.svg" alt="impurity_expectation" style="width: 499px; max-width: 80%;">
</div>
```

### TNRKit

!!! warning "TNRKit version"
    This section requires a TNRKit version newer than 0.8.0. Until it is released, install the development version with `using Pkg; Pkg.add(url = "https://github.com/QuantumKitHub/TNRKit.jl")`.

In TNRKit, the Ising tensor $T$ and impurity tensor $S_1$ are obtained as:

```julia
β = 0.5
h = 1.0

T = classical_ising(Trivial, β; h = h)
S₁ = classical_ising_impurity(β; h = h, order = 1)
```

We calculate the order parameter $\langle m^2 \rangle$ for the zero field Ising model in the code cell below. Note that due to $\mathbb{Z}_2$ symmetry, the first order moment $\langle m \rangle = 0$. We also calculate the RG invariant Binder cumulant $U = 1 - \langle m^4 \rangle / 3 \langle m^2 \rangle^2$, whose curves cross at $\beta_c$. $L = 2^K$ is the linear system size.

```julia
βs = 0.40:0.01:0.48

data = map(βs) do β
    T = classical_ising(Trivial, β) # tensor without symmetry, h = 0
    S = [classical_ising_impurity(β; order = k) for k in 1:4] # S₁, S₂, S₃, S₄
    run!(ImpurityHOTRG(T, S), truncrank(16), maxiter(8); verbosity = 0)
end

m² = [impurity_moment(d, 2) for d in data] # ⟨m²⟩
U = [binder_cumulant(d) for d in data]     # 1 - ⟨m⁴⟩ / 3⟨m²⟩²

# one run contains all system sizes L = 1, 2, 4, ..., 2^K
m²_16 = [impurity_moment(d, 2; iteration = 5) for d in data] # iteration = K + 1
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/magnetization_binder_light.svg" alt="magnetization_binder" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/magnetization_binder.svg" alt="magnetization_binder" style="width: 1000px; max-width: 80%;">
</div>
```

For $\beta > \beta_c$, $\langle m^2 \rangle$ converges to the square of the spontaneous magnetization, while it vanishes for $\beta < \beta_c$. The Binder cumulant goes to $2/3$ and $0$ respectively. 

With a magnetic field, $\langle m \rangle$ is nonzero. We can use it to map out the phase diagram. For $\beta > \beta_c$, the magnetization jumps when $h$ changes sign: this is a first-order transition, which ends in the critical point.

```julia
βs = 0.30:0.01:0.60
hs = -0.095:0.01:0.095 # does not contain h = 0, where ⟨m⟩ jumps

function magnetization(β, h)
    T = classical_ising(Trivial, β; h)
    S₁ = classical_ising_impurity(β; h)
    data = run!(ImpurityHOTRG(T, S₁), truncrank(8), maxiter(25); verbosity = 0)
    return impurity_moment(data, 1) # ⟨m⟩
end

m = [magnetization(β, h) for β in βs, h in hs]
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/phase_diagram_light.svg" alt="phase_diagram" style="width: 760px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/phase_diagram.svg" alt="phase_diagram" style="width: 760px; max-width: 80%;">
</div>
```

## [Identifying Phases](@id phys-identifying-phases)

To map out the phase diagram above, we had to know that the magnetization is the order parameter. For less familiar models, this is not always obvious. Luckily, the fixed point tensor also tells us which phase we are in, without choosing an observable.

Recall from the [last tutorial](@ref tnr-internal-correlations) that the fixed point tensor is $T_\mathrm{trivial}$ in the disordered phase, and $T_\mathrm{trivial} \oplus T_\mathrm{trivial}$ in the symmetry broken phase. We want to count these trivial tensors. The number of large singular values is not reliable, because it is contaminated by internal correlations. Instead, we contract the horizontal legs of the tensor to obtain the **transfer matrix** $\mathcal{T}$, and look at its eigenvalues:

```math
\mathcal{T}_{du} = \sum_a T_{adua}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/transfer_matrix_light.svg" alt="transfer_matrix" style="width: 437px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/transfer_matrix.svg" alt="transfer_matrix" style="width: 437px; max-width: 80%;">
</div>
```

For a tensor that represents an $L \times L$ system, the eigenvalues are $\lambda_n \propto \mathrm{e}^{-L E_n}$, with $E_n$ the energy levels. In a gapped phase, only the ground states survive for large $L$, and these all have the same eigenvalue. Their number is the **ground state degeneracy (GSD)**. Instead of counting, we use the exponential of the entropy of the normalized eigenvalues $p_n$:

```math
\mathrm{GSD} = \exp\left( -\sum_n p_n \ln p_n \right) \hspace{2cm} p_n = \frac{\lambda_n}{\sum_m \lambda_m}
```

For $g$ equal eigenvalues, this is exactly $g$. We therefore expect $\mathrm{GSD} = 1$ in the disordered phase and $\mathrm{GSD} = 2$ in the symmetry broken phase, where all spins point up or down.

In TNRKit, this is calculated by `ground_state_degeneracy`. We use it in a custom `Finalizer` to follow the GSD during the RG flow. There are no impurities here, so we can use symmetric tensors again.

```julia
# normalize the tensors as usual, then return the ground state degeneracy
function gsd!(scheme)
    TNRKit.finalize!(scheme)
    return ground_state_degeneracy(scheme)
end

gsd = map([0.42, ising_βc, 0.46]) do β
    # could also use TRG methods instead of LoopTNR off criticality
    scheme = LoopTNR(classical_ising(β)) # ℤ₂ symmetric tensor
    run!(scheme, truncrank(12), maxiter(30), Finalizer(gsd!, Float64); verbosity = 0)
end
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/gsd_light.svg" alt="gsd" style="width: 760px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/gsd.svg" alt="gsd" style="width: 760px; max-width: 80%;">
</div>
```

Away from criticality, the GSD flows to 1 or 2 within a few steps. The closer $\beta$ is to $\beta_c$, the more steps this takes. At $\beta_c$ itself, it never reaches an integer: there is no gap, so infinitely many eigenvalues contribute at every scale. Nevertheless, it converges to a universal value of about 1.896. The critical fixed point tensor clearly contains more information than a number of ground states, which we extract in the next section.

!!! note "Gu-Wen ratio"
    A cheaper alternative is the **Gu-Wen ratio** [gu2009, morita2025b](@cite), which takes the same values in gapped phases, but does not require an eigenvalue decomposition. It is available as `gu_wen_ratio`.

## [CFT Data](@id phys-cft-data)

### Geometric Puzzling: Transfer Matrices

After many iterations, the system has a large linear size $L$ and the tensor no longer changes. We have reached a fixed point tensor $T^*$. To see what it represents, recall that every coarse grained tensor is the result of contracting a square patch of the original lattice. $T^*$ is therefore the partition function $Z_\square$ of a very large patch with open boundary conditions:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/fixed_point_patch_light.svg" alt="fixed_point_patch" style="width: 583px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/fixed_point_patch.svg" alt="fixed_point_patch" style="width: 583px; max-width: 80%;">
</div>
```

Each boundary of the patch is the Hilbert space of a **1D quantum system** with $L$ sites:

```math
V_d \approx W_d^1 \otimes W_d^2 \otimes \dots \otimes W_d^L
```

Its dimension grows exponentially, so the truncation keeps only the $\chi$ most important states. With this picture in mind, we can use the tensors as puzzle pieces. Contracting a leg sums over all states on the shared edge, which glues two patches together:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/fixed_point_glue_light.svg" alt="fixed_point_glue" style="width: 796px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/fixed_point_glue.svg" alt="fixed_point_glue" style="width: 796px; max-width: 80%;">
</div>
```

We can also glue a patch to itself. Contracting the horizontal legs gives a cylinder with circumference $L$ and height $h = L$. We denote this shape as $[h, L, 0]$. This is the transfer matrix $\mathcal{T}$ from the [previous section](@ref phys-identifying-phases):

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/fixed_point_cylinder_light.svg" alt="fixed_point_cylinder" style="width: 519px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/fixed_point_cylinder.svg" alt="fixed_point_cylinder" style="width: 519px; max-width: 80%;">
</div>
```

The remaining legs are the states of a 1D quantum chain of length $L$. The transfer matrix evolves these states from the bottom to the top of the cylinder, over an imaginary time $h = L$. This explains why we could read off the GSD of gapped phases from the eigenvalues of $\mathcal{T}$. 

Now we are interested in the **critical point**, which is gapless. There, $H$ is the Hamiltonian of the corresponding CFT. In order to extract the full CFT data, we will generalize this picture to include a twist. For example, the shape $[L, 4L, L] \sim [1, 4, 1]$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/shape_141_patch_light.svg" alt="shape_141_patch" style="width: 858px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/shape_141_patch.svg" alt="shape_141_patch" style="width: 858px; max-width: 80%;">
</div>
```

Here, we also differentiate between the $A$ and $B$ sublattices. In TNR schemes with $2 \times 2$ unit cells, like LoopTNR, these tensors don't need to be equal. In this geometry, the lower half of the rightmost patch is moved to the left. The top edge is then shifted by $x = L$ with respect to the bottom edge. The transfer matrix therefore does not only evolve the chain in imaginary time with $H$, but also translates it with the momentum $P$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/shape_141_tube_light.svg" alt="shape_141_tube" style="width: 518px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/shape_141_tube.svg" alt="shape_141_tube" style="width: 518px; max-width: 80%;">
</div>
```

### Central Charge, Scaling Dimensions and Conformal Spins

In general, a cylinder with circumference $L$, height $h$, and shift $x$ is denoted as $[h, L, x]$. The **modular parameter** is $\tau = (x + ih) / L$. The eigenvalues of the corresponding transfer matrix are [gu2009](@cite):

```math
\lambda_n \approx \exp\left( \eta L h \right) \exp\left( -\frac{2\pi h}{L} \left( \Delta_n - \frac{c}{12} \right) \right) \exp\left(i \frac{2 \pi x}{L} s_n \right)
```

where $c$ is the central charge, $\Delta_n$ are the scaling dimensions, and $s_n$ are the conformal spins. $\eta$ is an energy density which is not universal. From this formula, one can already see that when $x/L = p/q$, with $p, q \in \mathbb{Z}$ coprime, the spins are only resolved modulo $q$ [Hauru_2016](@cite). A challenge in obtaining higher spin states is therefore building wide transfer matrices, since this comes at a high computational cost.

The scaling dimensions are obtained by considering the ratio:

```math
\Delta_n - \Delta_\mathrm{min} \approx -\frac{L}{2\pi h} \log \left|\frac{\lambda_n}{\lambda_\mathrm{max}}\right|
```

In unitary theories, the lowest scaling dimension is $\Delta_\mathrm{min} = 0$. In non-unitary theories, such as the
Yang-Lee CFT, we obtain effective scaling dimensions $\{\Delta_n - \Delta_\mathrm{min}\}$.

The central charge is calculated by building a different shape $[m, n, 0]$, whose largest eigenvalue is:

```math
\lambda_\mathrm{max}' \approx \exp\left( \eta mn \right) \exp\left( -\frac{2\pi m}{n} \left( \Delta_\mathrm{min} - \frac{c}{12} \right) \right)
```

Then, the following ratio is considered:

```math
\left| \frac{\lambda_\mathrm{max}^{mn}}{\lambda_\mathrm{max}'^{Lh}} \right| \approx \exp\left( 2\pi hm \left(\frac{L}{n} - \frac{n}{L}\right) \left( \Delta_\mathrm{min} - \frac{c}{12} \right) \right)
```

Again, for unitary theories we get $c$, while for non-unitary theories we get an effective $c - 12 \Delta_\mathrm{min}$. The final data that can be extracted from a fixed point tensor is:

```math
c - 12 \Delta_\mathrm{min}, \quad \Delta_n - \Delta_\mathrm{min}, \quad s_n \text{ mod } q
```

!!! tip "Effect of $\chi$"
    The finite bond dimension is unable to host all states in the Hilbert space. Therefore, different shapes of transfer matrices will have different performance in practice. Gluing $L$ tensors horizontally effectively changes $\chi$ to $\chi^L$. Increasing $h$ however, results in a faster decay. *Wide and short, never tall* is hence the spirit.

TNRKit offers a variety of shapes [Vanthilt2026TNRKit](@cite):

| Shape $[h, L, x]$ | Patches | $h/L$ | $x/L$ | Spins | Extra truncation |
|:--|:-:|:-:|:-:|:-:|:-:|
| $[1, 1, 0]$ | 1 | $1$ | $0$ | ✗ | ✗ |
| $[\sqrt{2}, 2\sqrt{2}, 0]$ (default) [Bao2019LoopTNR](@cite) | 4 | $1/2$ | $0$ | ✗ | ✗ |
| $[1, 4, 1]$ | 4 | $1/4$ | $1/4$ | mod 4 | ✗ |
| $[1, 8, 1]$ | 8 | $1/8$ | $1/8$ | mod 8 | ✓ |
| $[4/\sqrt{10}, 2\sqrt{10}, 2/\sqrt{10}]$ | 8 | $1/5$ | $1/10$ | mod 10 | ✓ |

For computational reasons, the two largest shapes require an additional truncation. This is controlled by the keywords `trunc` and `truncentanglement`. The shape $[1, 1, 0]$ is not available for schemes with a $2 \times 2$ unit cell, such as LoopTNR.

As an example, we compute the low lying states of the 2D Ising CFT, with central charge $c = 1/2$. TNRKit stores the scaling dimensions and spins together as complex numbers $\Delta_n + i s_n$. Since the tensor is $\mathbb{Z}_2$ symmetric, they are also sorted by internal charge.

```julia
scheme = LoopTNR(classical_ising(ising_βc)) # ℤ₂ symmetric tensor
run!(scheme, truncrank(12), maxiter(10))

data = CFTData(scheme; shape = [1, 8, 1], trunc = truncrank(16))

data.central_charge                        # 0.5

even = data.scaling_dimensions[Z2Irrep(0)] # 1, ε and descendants
odd = data.scaling_dimensions[Z2Irrep(1)]  # σ and descendants

Δ = real.(odd) # scaling dimensions: 0.125, 1.125, 1.125, ...
s = imag.(odd) # conformal spins:    0, 1, -1, ...
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/conformal_tower_light.svg" alt="conformal_tower" style="width: 760px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/conformal_tower.svg" alt="conformal_tower" style="width: 760px; max-width: 80%;">
</div>
```

At $s = 0$ we recognize the three primary fields of the Ising CFT: the identity $1$ ($\Delta = 0$), the spin $\sigma$ ($\Delta = 1/8$) and the energy $\varepsilon$ ($\Delta = 1$). All other states are their descendants, whose scaling dimensions differ by integers.

### Stability of the Fixed Point

We plot the scaling dimensions at $\beta_c$ for each RG step:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/extracting-physics/stability_light.svg" alt="stability" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/extracting-physics/stability.svg" alt="stability" style="width: 1000px; max-width: 80%;">
</div>
```

During the first steps, the system is too small and the scaling dimensions have not converged yet. This is followed by a **plateau**, where they agree with the exact values. Eventually, they drift away again, even though we started exactly at $\beta_c$.

The reason is that the critical fixed point is unstable. The energy operator $\varepsilon$ is relevant: a small deviation in temperature grows as $L^{2 - \Delta_\varepsilon} = L$. Errors stemming from numerical inaccuracies and finite bond dimension can behave as a relevant perturbation. Eventually, the tensor flows to a gapped phase.

For TRG, this already happens after about 10 steps. $\Delta_\sigma$ then goes to zero, which means that there are two ground states: the tensor has flowed to the symmetry broken phase. LoopTNR has much smaller truncation errors [yang2017](@cite), so the plateau lasts for about 30 steps. In practice, you should therefore not take as many steps as possible, but look for the plateau. This can be done with a custom `Finalizer`:

```julia
function cft!(scheme)
    TNRKit.finalize!(scheme)
    return CFTData(scheme)
end

scheme = LoopTNR(classical_ising(ising_βc))
flow = run!(scheme, truncrank(8), maxiter(10), Finalizer(cft!, CFTData))

c = [real(data.central_charge) for data in flow] # plateau at 1/2
```

In the [next tutorial](@ref custom-models), we will apply what we have learned to models that we construct ourselves.

