# [Custom Models](@id custom-models)

In the [previous tutorial](@ref phys), we showed how to extract physics from the fixed point tensor. Until now, we have always used the Ising model as an example. TNRKit has [many other models](@ref Included-Models-on-the-square-lattice) built in, but the one you are interested in might not be among them. Luckily, you can construct your own model as well! We consider two types of models:

- **2D classical models**. As an example, we use the [**Ashkin-Teller model**](@ref custom-models-ashkin-teller), which consists of two coupled Ising models.

- **1D quantum models**. Here, we construct the [**3-state quantum Potts chain**](@ref custom-models-3-state-potts) from its Trotter gates.

For both models, we learn how to construct **symmetric tensors**. These only store the elements that are allowed by the symmetries of the model, and they allow us to label the CFT data by symmetry sector. For a detailed introduction, see [this tutorial](https://quantumghent.github.io/TensorTutorials/5-Tutorials/SymmetricTensors.html).

We then apply everything we have learned from the [previous tutorial](@ref phys): we map out phase diagrams, measure order parameters, and extract CFT data.

```@example trg
using TNRKit
using TensorKit
```

## [2D Classical Model: Ashkin-Teller](@id custom-models-ashkin-teller)

### Partition Function as a Tensor Network

The partition function for the **Ashkin-Teller model** (Ashkin and Teller, 1943) is:

```math
Z = \sum_{\{\sigma, \tau = \pm 1\}} \prod_{\langle x, y \rangle} \mathrm{e}^{J (\sigma_x \sigma_y + \tau_x \tau_y) + U \sigma_x \sigma_y \tau_x \tau_y} \tag{1}
```

where $\sigma_x$ and $\tau_x$ are two spins living at site $x$, and $\langle x, y \rangle$ means that $x$ and $y$ are nearest neighbors. These are two Ising models coupled by $U$. The model is invariant under flipping all spins $\sigma$, and under flipping all spins $\tau$. Together, these form a global $\mathbb{Z}_2 \times \mathbb{Z}_2$ symmetry. Since $J$ is the same for both, we can also exchange $\sigma$ and $\tau$, which enlarges the symmetry group to $D_4$. At $J = U$, the energy of a bond only depends on whether the two combined spins $(\sigma, \tau)$ are equal or not. This is the [**4-state Potts model**](https://en.wikipedia.org/wiki/Potts_model), where permutations of the four states are a symmetry, $S_4$.

The construction of the tensor network is the same as for the [Ising model](@ref trg-constructing-the-tensor-network-representation), but every site now has a combined spin $\alpha = (\sigma, \tau)$ with four states. We define the Boltzmann weights and vertex tensors:

```math
W_{\alpha \alpha'} = \mathrm{e}^{J (\sigma \sigma' + \tau \tau') + U \sigma \sigma' \tau \tau'} \hspace{2cm} V_{\alpha_1 \alpha_2; \alpha_1' \alpha_2'} = \delta_{\sigma_1, \sigma_2, \sigma_1', \sigma_2'} \delta_{\tau_1, \tau_2, \tau_1', \tau_2'}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_boltzmann_light.svg" alt="ashkin_teller_boltzmann" style="width: 375px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_boltzmann.svg" alt="ashkin_teller_boltzmann" style="width: 375px; max-width: 80%;">
</div>
```

Every leg is a double line: one for $\sigma$ and one for $\tau$. To go over to a representation with tensors living on the lattice sites, we perform a [character expansion](@ref trg-character-expansion). The Boltzmann weights $W_{\alpha \alpha'} \equiv w(s, t)$ depend only on the group elements $(s, t) \in \mathbb{Z}_2 \times \mathbb{Z}_2$, with $s = \sigma_x \sigma_y$ and $t = \tau_x \tau_y$. They can thus be expanded in the characters of irreps, which are $\chi_{(a, b)}(s, t) = s^a t^b$, labeled by two charges $(a, b) \in \{0, 1\}^2$:

```math
w(s, t) = \mathrm{e}^{J (s + t) + U s t} = \sum_{a, b} \hat{w}(a, b) \, \chi_{(a, b)}(s, t) \hspace{2cm} \hat{w}(a, b) = \frac{1}{4} \sum_{s, t = \pm 1} w(s, t)\, s^a t^b
```

Every character splits into a part for each site, $\chi_{(a, b)}(s, t) = (\sigma_x^a \tau_x^b)(\sigma_y^a \tau_y^b)$. The Boltzmann weights therefore factorize as:

```math
W_{\alpha \alpha'} = \sum_{a, b} M_{\alpha, (a, b)} M^\mathrm{T}_{(a, b), \alpha'} \hspace{2cm} M_{\alpha, (a, b)} = \sqrt{\hat{w}(a, b)}\, \sigma^a \tau^b
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_split_weight_light.svg" alt="ashkin_teller_split_weight" style="width: 494px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_split_weight.svg" alt="ashkin_teller_split_weight" style="width: 494px; max-width: 80%;">
</div>
```

We then contract the four $M$ tensors around every site:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_four_m_to_t_light.svg" alt="ashkin_teller_four_m_to_t" style="width: 355px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_four_m_to_t.svg" alt="ashkin_teller_four_m_to_t" style="width: 355px; max-width: 80%;">
</div>
```

Summing over the spins $\sigma$ and $\tau$ gives the site tensor $T$:

```math
T_{(a_1, b_1) (a_2, b_2) (a_3, b_3) (a_4, b_4)} = 4 \left( \prod_{i = 1}^4 \sqrt{\hat{w}(a_i, b_i)} \right) \delta_{(\sum_i a_i) \bmod 2,\, 0}\; \delta_{(\sum_i b_i) \bmod 2,\, 0}
```

The two deltas are the $\mathbb{Z}_2 \times \mathbb{Z}_2$ symmetry: both charges are conserved, so $T$ is block-diagonal. We can summarize the construction of the tensor network for Equation 1 as follows:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_partition_function123_light.svg" alt="ashkin_teller_partition_function123" style="width: 1287px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_partition_function123.svg" alt="ashkin_teller_partition_function123" style="width: 1287px; max-width: 80%;">
</div>
```

### Constructing Symmetric Tensors

The character expansion has already brought every leg of $T$ to the **irrep basis**: each state $(a, b)$ corresponds to an irrep of $\mathbb{Z}_2 \times \mathbb{Z}_2$. In this basis, the symmetry forces most elements of $T$ to be zero. We only store the others, which are labeled by pairs of [**fusion trees**](https://quantumkithub.github.io/TensorKit.jl/stable/man/fusiontrees/):

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_fusion_trees_light.svg" alt="ashkin_teller_fusion_trees" style="width: 628px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_fusion_trees.svg" alt="ashkin_teller_fusion_trees" style="width: 628px; max-width: 80%;">
</div>
```

- The **fusion tree** $f_2$ belongs to the domain of $T$, the upper and right legs. It describes how the *uncoupled* irreps $(a_3, b_3)$ and $(a_4, b_4)$ fuse to the *coupled* irrep $(a, b)$.
- The **splitting tree** $f_1$ belongs to the codomain, the left and lower legs. It describes how the coupled irrep $(a, b)$ splits into the uncoupled irreps $(a_1, b_1)$ and $(a_2, b_2)$.

The **fusion rules** of $\mathbb{Z}_2 \times \mathbb{Z}_2$ are addition modulo 2, for example $(1, 0) \otimes (1, 1) \cong (0, 1)$. Since $T$ is symmetric, both trees have the same coupled irrep. This leaves 64 pairs of trees, instead of the $4^4 = 256$ elements of the full tensor!

Every pair of trees labels a **block** $T[f_1, f_2]$. This is an array, whose size is given by the **degeneracy** of the irreps: how many times they occur on each leg. Here, every irrep occurs once, so each block is a single number:

```math
T[f_1, f_2] = 4 \prod_{i = 1}^4 \sqrt{\hat{w}(a_i, b_i)}
```

We construct the symmetric tensor in three steps. We define the **graded vector space** $V$ of a leg, initialize an empty tensor, and fill in its blocks by iterating over all pairs of trees:

```@example trg
function ashkin_teller(J, U)
    I = Z2Irrep ⊠ Z2Irrep
    V = Vect[I]((a, b) => 1 for a in 0:1, b in 0:1)
    # V is a graded vector space: ⨁ irrep, all 4 with degeneracy 1

    w(s, t) = exp(J * (s + t) + U * s * t)
    ŵ(a, b) = sum(w(s, t) * s^a * t^b for s in (1, -1), t in (1, -1)) / 4
    half_weight = Dict(I(a, b) => sqrt(max(ŵ(a, b), 0)) for a in 0:1, b in 0:1) # max: rounding errors

    T = zeros(Float64, V ⊗ V ← V ⊗ V)
    for (f₁, f₂) in fusiontrees(T)
        # product over the uncoupled irreps on all four legs
        T[f₁, f₂] .= 4 * prod(c -> half_weight[c], (f₁.uncoupled..., f₂.uncoupled...))
    end
    return T
end
nothing # hide
```

TensorKit groups all blocks with the same coupled irrep into one **matrix block**. As an example, we look at the coupled irrep $(0, 1)$:

```@example trg
T = ashkin_teller(0.4, 0.3)

I = Z2Irrep ⊠ Z2Irrep
block(T, I(0, 1))
```

There is one matrix block for each of the four coupled irreps. The rows are the four splitting trees $f_1$ with coupled irrep $(0, 1)$, and the columns are the four fusion trees $f_2$. For example, the element in row 4, column 1 belongs to $f_1: (0, 1) \to (1, 0) \otimes (1, 1)$ and $f_2: (0, 1) \otimes (0, 0) \to (0, 1)$. We can also get it directly from the uncoupled irreps on the four legs:

```@example trg
T[(I(1, 0), I(1, 1), I(0, 1), I(0, 0))]
```

### Phase Diagram

To map out the phase diagram, we calculate the [ground state degeneracy](@ref phys-identifying-phases). We run BTRG for 18 steps with a cutoff $\chi = 16$.

!!! note "Why BTRG and not a TNR method?"
    A phase diagram needs many points, and almost all of them are away from criticality. There, the correlation length is finite, so the tensor quickly flows to the fixed point of its phase. TRG methods do not remove all short-range entanglement, so this fixed point still contains [corner double lines](@ref tnr-internal-correlations). However, these do not change the ground state degeneracy, so there is no need to filter them out. BTRG then gives the same answer as a TNR method, at a fraction of the cost.

    Do not take too many steps with BTRG: deep in the ordered phase, it becomes unstable after about 20 steps!

```julia
function gsd(J, U)
    scheme = BTRG(ashkin_teller(J, U))
    run!(scheme, truncrank(16), maxiter(18); verbosity = 0)
    return ground_state_degeneracy(scheme)
end

# takes about 2 min on my laptop
phase_diagram = [gsd(J, U) for J in 0:0.02:0.5, U in 0:0.02:0.7]
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_gsd_light.svg" alt="ashkin_teller_gsd" style="width: 760px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_gsd.svg" alt="ashkin_teller_gsd" style="width: 760px; max-width: 80%;">
</div>
```

There are three phases, with 1, 2 and 4 ground states. They are separated by three critical lines, which meet in the 4-state Potts model at $J = U = \ln(3) / 4$. Below this point, there is a transition at $\sinh 2J = \mathrm{e}^{-2U}$, which is known exactly and has central charge $c = 1$. This is dubbed the [**critical line**](@ref custom-models-critical-line). Above it, it splits into two transitions with $c = 1/2$, which are the boundaries of the intermediate phase. There is no exact expression for these lines.

The ground state degeneracy tells us how many ground states there are, but not which spins are ordered. For this, we need [**order parameters**](@ref phys-measuring-observables). We place an operator $O(\sigma, \tau)$ on a site, by inserting it in the sum over the spins. For the order parameters, we choose $O = \sigma$ and $O = \sigma\tau$:

```math
[S_O]_{(a_1, b_1) (a_2, b_2) (a_3, b_3) (a_4, b_4)} = \sum_{\sigma, \tau = \pm 1} O(\sigma, \tau) \prod_{i = 1}^4 M_{(\sigma, \tau), (a_i, b_i)} \hspace{2cm} O \in \{\sigma, \sigma\tau\}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_impurities_light.svg" alt="ashkin_teller_impurities" style="width: 790px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_impurities.svg" alt="ashkin_teller_impurities" style="width: 790px; max-width: 80%;">
</div>
```

For $O = 1$, this is the site tensor $T$. The operator changes which charges are allowed. For example, for $O = \sigma$, the $a_i$ must add up to an odd number instead of an even one:

```math
[S_\sigma]_{(a_1, b_1) (a_2, b_2) (a_3, b_3) (a_4, b_4)} = 4 \left( \prod_{i = 1}^4 \sqrt{\hat{w}(a_i, b_i)} \right) \delta_{(\sum_i a_i) \bmod 2,\, 1}\; \delta_{(\sum_i b_i) \bmod 2,\, 0}
```

The impurity tensors are therefore not symmetric: $S_\sigma$ transforms under the irrep $(1, 0)$ instead of the trivial irrep. This is why we use tensors without symmetry here.

We compute $\langle m^2 \rangle$ for both operators along the line $J = 0.4\,U$, which crosses all three phases:

```julia
function ashkin_teller_impurity(J, U, O)
    spins = [(σ, τ) for σ in (1, -1) for τ in (1, -1)]
    charges = [(a, b) for a in 0:1 for b in 0:1]

    w(s, t) = exp(J * (s + t) + U * s * t)
    ŵ(a, b) = sum(w(s, t) * s^a * t^b for (s, t) in spins) / 4
    M = [sqrt(max(ŵ(a, b), 0)) * σ^a * τ^b for (σ, τ) in spins, (a, b) in charges]

    T = [sum(O(spins[k]...) * M[k, l] * M[k, d] * M[k, u] * M[k, r] for k in 1:4)
         for l in 1:4, d in 1:4, u in 1:4, r in 1:4]
    return TensorMap(T, ℂ^4 ⊗ ℂ^4 ← ℂ^4 ⊗ ℂ^4)
end

function order_parameter(J, U, O)
    T = ashkin_teller_impurity(J, U, (σ, τ) -> 1)
    S = ashkin_teller_impurity(J, U, O)
    # O² = 1, so the second order impurity is T itself
    data = run!(ImpurityHOTRG(T, [S, T]), truncrank(16), maxiter(10); verbosity = 0)
    return impurity_moment(data, 2)
end

# takes about 2 min on my laptop
Us = 0.3:0.02:0.7
m²_σ = [order_parameter(0.4U, U, (σ, τ) -> σ) for U in Us]
m²_στ = [order_parameter(0.4U, U, (σ, τ) -> σ * τ) for U in Us]
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_order_parameters_light.svg" alt="ashkin_teller_order_parameters" style="width: 760px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_order_parameters.svg" alt="ashkin_teller_order_parameters" style="width: 760px; max-width: 80%;">
</div>
```

Both transitions coincide with the jumps in the ground state degeneracy. Together, they identify the phases:

- **GSD = 1**: disordered phase. The full $\mathbb{Z}_2 \times \mathbb{Z}_2$ symmetry is preserved.
- **GSD = 2**: only $\sigma\tau$ is ordered. The spins $\sigma$ and $\tau$ are locked together, but each of them is still equally likely to point up or down. Flipping both leaves $\sigma\tau$ unchanged, so the symmetry is broken to $\mathbb{Z}_2$.
- **GSD = 4**: $\sigma$, $\tau$ and $\sigma\tau$ are all ordered, and the symmetry is completely broken.

The two transition lines above the 4-state Potts model thus describe the breaking of one factor of $\mathbb{Z}_2$, which is the Ising transition we have already encountered. The critical line is a different transition that describes $\mathbb{Z}_2 \times \mathbb{Z}_2 \rightarrow 1$.

### [Critical Line: CFT Data](@id custom-models-critical-line)

The critical line $\sinh 2J = \mathrm{e}^{-2U}$ is special, in that each point corresponds to a different CFT with $c = 1$. This is possible because these CFTs contain an operator with scaling dimension exactly 2, called an *exactly marginal operator*. At $U = 0$, it is easy to see which one: the two Ising models each have an energy operator with scaling dimension 1, so their product $\varepsilon_\sigma \varepsilon_\tau$ has dimension $1 + 1 = 2$. In the language of field theory, the line is a [**free boson on an orbifold**](https://en.wikipedia.org/wiki/Massless_free_scalar_bosons_in_two_dimensions) $S^1/\mathbb{Z}_2$, and moving along it changes the radius of the circle. The two Ising lines are different: there, every point flows to the same Ising CFT with $c = 1/2$.

We extract the [CFT data](@ref phys-cft-data) along the critical line, from the two decoupled Ising models ($U = 0$) to the 4-state Potts model ($J = U$). Because the tensors are $\mathbb{Z}_2 \times \mathbb{Z}_2$ symmetric, the scaling dimensions are labeled by the charges $(a, b)$:

```julia
function critical_data(J)
    U = -log(sinh(2J)) / 2 # exact critical line
    scheme = LoopTNR(ashkin_teller(J, U))
    run!(scheme, truncrank(16), maxiter(6); verbosity = 0)
    return CFTData(scheme)
end

# takes about 5 min, almost all of it is compilation
Js = [0.44, 0.40, 0.35, 0.30] # from two decoupled Ising models towards the 4-state Potts model
data = [critical_data(J) for J in Js]

c = [real(d.central_charge) for d in data]

# scaling dimensions in the sector with charges (a, b)
Δ(d, a, b) = real.(d.scaling_dimensions[I(a, b)])

Δ_σ = [Δ(d, 1, 0)[1] for d in data]
Δ_στ = [Δ(d, 1, 1)[1] for d in data]
Δ_ε = [Δ(d, 0, 0)[2] for d in data] # the first one is the identity, Δ = 0
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_spectrum_light.svg" alt="ashkin_teller_spectrum" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_spectrum.svg" alt="ashkin_teller_spectrum" style="width: 1000px; max-width: 80%;">
</div>
```

The markers are the results of LoopTNR, and the colored lines are the exact values. The central charge is $c = 1$ on the whole critical line, but the spectrum changes:

- **Charges $(0, 0)$**: above the identity, we find $\varepsilon = \varepsilon_\sigma + \varepsilon_\tau$ and $\varepsilon_\sigma - \varepsilon_\tau$. Both have dimension $1$ at $U = 0$. The first decreases to $1/2$, and the second increases to $2$. The marginal operator $\varepsilon_\sigma \varepsilon_\tau$ stays at $2$.
- **Charges $(1, 0)$**: the lowest operator is $\sigma$. Its scaling dimension $\Delta_\sigma = 1/8$ does not change along the line. The charges $(0, 1)$ give the same spectrum for $\tau$.
- **Charges $(1, 1)$**: the lowest operator is $\sigma\tau$, with a scaling dimension that decreases continuously from $1/4$ to $1/8$.

At the 4-state Potts model, $\sigma$, $\tau$ and $\sigma\tau$ have the same scaling dimension, as they form the 3D irrep $[3, 1]$ of $S_4$. Away from this point, the symmetry is only $D_4$, and the irrep splits into $(\sigma, \tau)$ and $\sigma\tau$. 

!!! note "Logarithmic corrections"
    Close to the 4-state Potts model, the results deviate from the exact values. This is because $\varepsilon_\sigma - \varepsilon_\tau$ becomes marginal as well, and causes corrections that only vanish logarithmically with the system size.

## [1D Quantum Model: 3-State Potts](@id custom-models-3-state-potts)

### Partition Function as a Tensor Network

The partition function $\mathcal{Z}$ of a 1D quantum chain can also be written as a 2D tensor network, where the second dimension is imaginary time. As an example, we take the **3-state Potts chain**, whose Hamiltonian is:

```math
H = - \sum_i \left( Z_i^\dagger Z_{i+1} + Z_i Z_{i+1}^\dagger \right) - g \sum_i \left( X_i + X_i^\dagger \right) - h \sum_i \left( Z_i + Z_i^\dagger \right) \tag{2}
```

Every site has three states $\ket{k}$ with $k \in \{0, 1, 2\}$. The operators $Z$ and $X$ measure and permute the states, respectively. With $\omega = \mathrm{e}^{2 \pi i / 3}$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_states_light.svg" alt="potts_states" style="width: 388px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_states.svg" alt="potts_states" style="width: 388px; max-width: 80%;">
</div>
```

This generalizes the quantum Ising chain, where $Z$ and $X$ are Pauli matrices. The first term of Equation 2 favors neighbors in the same state, while the *transverse field* $g$ induces fluctuations. At $h = 0$, the model is invariant under cyclic permutations of the states on all sites, which form a global $\mathbb{Z}_3$ symmetry. It is also invariant under charge conjugation $Z \leftrightarrow Z^\dagger$, which exchanges the states $\ket{1}$ and $\ket{2}$. Together, they form $S_3$. The *longitudinal field* $h$ discriminates $\ket{0}$, so only charge conjugation $\mathbb{Z}_2$ remains.

We write the Hamiltonian as a sum of local terms, $H = \sum_i h_{i, i+1}$, where the fields on every site are divided equally over its two bonds:

```math
h_{i, i+1} = - \left( Z_i^\dagger Z_{i+1} + Z_i Z_{i+1}^\dagger \right) - \frac{g}{2} \left( X_i + X_i^\dagger + X_{i+1} + X_{i+1}^\dagger \right) - \frac{h}{2} \left( Z_i + Z_i^\dagger + Z_{i+1} + Z_{i+1}^\dagger \right)
```

The local terms $h_{i, i+1}$ do not commute with their neighbors. Therefore, we distinguish between even and odd sites $i$. With a [**Trotter decomposition**](https://en.wikipedia.org/wiki/Lie_product_formula), we split $\mathrm{e}^{-\beta H}$ into small steps $\Delta\tau$, and apply the even and odd bonds one after the other:

```math
\mathcal{Z} = \mathrm{Tr}\, \mathrm{e}^{-\beta H} = \mathrm{Tr} \left( \prod_{i \text{ even}} \mathrm{e}^{-\Delta\tau\, h_{i, i+1}} \prod_{i \text{ odd}} \mathrm{e}^{-\Delta\tau\, h_{i, i+1}} \right)^{\beta / \Delta\tau} + \mathcal{O}(\Delta\tau^2)
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_trotter_light.svg" alt="potts_trotter" style="width: 698px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_trotter.svg" alt="potts_trotter" style="width: 698px; max-width: 80%;">
</div>
```

!!! note
    Imaginary time runs from top to bottom: the upper legs of a gate are its domain, and the lower legs its codomain. This is also the convention for the vertical legs of $T$ in TNRKit.

This tensor network has a brick wall pattern. To obtain a square lattice, we split the gates with an SVD. As in [TRG](@ref trg), the legs have to be grouped into a matrix first, and the singular values are shared equally between the two halves. We do this in two different ways, depending on whether $i$ is even or odd:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_gate_svd_light.svg" alt="potts_gate_svd" style="width: 557px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_gate_svd.svg" alt="potts_gate_svd" style="width: 557px; max-width: 80%;">
</div>
```

The resulting tensor network is:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_partition_function123_light.svg" alt="potts_partition_function123" style="width: 1446px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_partition_function123.svg" alt="potts_partition_function123" style="width: 1446px; max-width: 80%;">
</div>
```

where we have defined the site tensor $T$ as:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_gate_to_t_light.svg" alt="potts_gate_to_t" style="width: 394px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_gate_to_t.svg" alt="potts_gate_to_t" style="width: 394px; max-width: 80%;">
</div>
```

### Constructing Symmetric Tensors

Which symmetry we can use depends on what we want to calculate. We therefore construct the gate in three ways:

- **$\mathbb{Z}_3$ symmetry** ($h = 0$). We use it for the [CFT data](@ref custom-models-potts-cft-data), as it labels the scaling dimensions by their charge.
- **$\mathbb{Z}_2$ symmetry** (charge conjugation). We use it for the [phase diagram](@ref custom-models-potts-phase-diagram).
- **No symmetry**. Needed for the [order parameter](@ref custom-models-potts-order-parameter), because the impurities are not symmetric.

``\mathbb{Z}_3`` **symmetry**

We start with the gate $\mathrm{e}^{-\Delta\tau\, h_{i, i+1}}$ at zero field, $h = 0$. The $\mathbb{Z}_3$ symmetry acts as $\prod_i X_i$, so the irrep basis consists of the eigenstates of $X$. We label them by the irreps $q \in \{0, 1, 2\}$, with fusion rules $q \otimes q' \cong (q + q') \bmod 3$. In this basis, $X + X^\dagger$ is diagonal and $Z$ raises $q$ by one:

```math
(X + X^\dagger) \ket{q} = x_q \ket{q}, \quad x_0 = 2, \; x_1 = x_2 = -1 \hspace{2cm} Z \ket{q} = \ket{(q + 1) \bmod 3}
```

As for the [Ashkin-Teller model](@ref custom-models-ashkin-teller), the blocks of $h_{i, i+1}$ are labeled by a splitting tree $f_1$ and a fusion tree $f_2$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_fusion_trees_light.svg" alt="potts_fusion_trees" style="width: 505px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_fusion_trees.svg" alt="potts_fusion_trees" style="width: 505px; max-width: 80%;">
</div>
```

The diagram is read from top to bottom. The uncoupled irreps $q_1, q_2$ of the domain fuse to the coupled irrep $q$, which splits into the uncoupled irreps $p_1, p_2$ of the codomain. This leaves 27 pairs of trees instead of $3^4 = 81$ elements. There are only two possibilities:

- **$p_1 = q_1$**: then also $p_2 = q_2$, so the uncoupled irreps do not change. This is the transverse field $g$.
- **$p_1 \neq q_1$**: the uncoupled irreps change, but the coupled irrep does not. This is done by $Z_i^\dagger Z_{i+1}$ or $Z_i Z_{i+1}^\dagger$: $Z$ fuses the irrep of one site with $1$, and $Z^\dagger$ that of the other site with $2$. Since $1 \otimes 2 \cong 0$, their product is symmetric.

Every irrep has degeneracy 1, so the blocks are again numbers:

```math
h_{i, i+1}[f_1, f_2] = \begin{cases} -\frac{g}{2} \left( x_{q_1} + x_{q_2} \right) & \text{if } p_1 = q_1 \\ -1 & \text{if } p_1 \neq q_1 \end{cases}
```

The exponential of a symmetric tensor is symmetric as well, so this directly gives us the gate:

```@example trg
function potts_gate(::Type{Z3Irrep}, g; Δτ = 0.025)
    V = Vect[Z3Irrep](0 => 1, 1 => 1, 2 => 1)
    x(q) = q == Z3Irrep(0) ? 2 : -1 # eigenvalues of X + X†

    h_bond = zeros(Float64, V ⊗ V ← V ⊗ V)
    for (f₁, f₂) in fusiontrees(h_bond)
        (p₁, p₂), (q₁, q₂) = f₁.uncoupled, f₂.uncoupled
        h_bond[f₁, f₂] .= p₁ == q₁ ? -g / 2 * (x(q₁) + x(q₂)) : -1
    end
    return exp(-Δτ * h_bond)
end

gate = potts_gate(Z3Irrep, 1.0)
nothing # hide
```

Next, we split the gate in two different ways. The SVD of a symmetric tensor is performed separately for every matrix block. The new leg is therefore a graded vector space as well, which contains the coupled irreps:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_svd_trees_light.svg" alt="potts_svd_trees" style="width: 713px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_svd_trees.svg" alt="potts_svd_trees" style="width: 713px; max-width: 80%;">
</div>
```

The arrows show the flow of charge, from the domain to the codomain. When we split the gate in time, the new leg carries the coupled irrep $q$ of the two sites. To split it in space, we first regroup the legs with `permute`. This gives different trees, whose coupled irrep $k$ is the charge that moves from one site to the other. In the language of scattering, these are the **s-channel** and **t-channel**, respectively.

```@example trg
function split_gate(gate)
    U, s, Vᴴ = svd_trunc(gate; trunc = truncerror(; rtol = 1.0e-8))
    return U * sqrt(s), sqrt(s) * Vᴴ # absorb the singular values
end

S₂, S₄ = split_gate(gate)                            # in time:  (1, 2) and (3, 4)
S₁, S₃ = split_gate(permute(gate, ((1, 3), (2, 4)))) # in space: (1, 3) and (2, 4)
nothing # hide
```

The three-leg tensors $S_j$ conserve charge. Therefore, so does the site tensor $T$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_t_symmetric_light.svg" alt="potts_t_symmetric" style="width: 643px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_t_symmetric.svg" alt="potts_t_symmetric" style="width: 643px; max-width: 80%;">
</div>
```

``T`` is thus a $\mathbb{Z}_3$ symmetric tensor, just like the gate. We can construct it as follows:

```@example trg
@tensor T[-1 -2; -3 -4] := S₃[-1; a b] * S₄[-2; a d] * S₂[b c; -3] * S₁[d c; -4]
nothing # hide
```

TNRKit provides `gate_to_tensor`, which performs exactly these steps for any two-site gate:

```@example trg
T ≈ gate_to_tensor(gate)
```

``\mathbb{Z}_2`` **symmetry**

A nonzero field $h$ breaks the $\mathbb{Z}_3$ symmetry. However, charge conjugation $Z \leftrightarrow Z^\dagger$ is still a symmetry, $\mathbb{Z}_2$, which we can use instead. It exchanges $\ket{1}$ and $\ket{2}$, so the irrep basis is:

```math
\ket{0}, \quad \ket{+} = \frac{\ket{1} + \ket{2}}{\sqrt{2}} \quad \text{(even)} \hspace{2cm} \ket{-} = \frac{\ket{1} - \ket{2}}{\sqrt{2}} \quad \text{(odd)}
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_conjugation_light.svg" alt="potts_conjugation" style="width: 581px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_conjugation.svg" alt="potts_conjugation" style="width: 581px; max-width: 80%;">
</div>
```

The graded vector space $V$ of a site thus contains the even irrep twice, and the odd irrep with degeneracy 1. The blocks are now arrays instead of numbers. For example, the block where all four legs carry even charge has size $2 \times 2 \times 2 \times 2$.

``Z + Z^\dagger`` and $X + X^\dagger$ are invariant under charge conjugation, so they are symmetric tensors. For the first term of Equation 2, we separate the even and odd parts of $Z$:

```math
Z_i^\dagger Z_{i+1} + Z_i Z_{i+1}^\dagger = \frac{1}{2} \left( Z_i + Z_i^\dagger \right) \left( Z_{i+1} + Z_{i+1}^\dagger \right) + \frac{3}{2} Z^-_i Z^-_{i+1}
```

where $Z^- = (Z - Z^\dagger) / (\sqrt{3}\, i)$ is $1$ for $\ket{1}$, $-1$ for $\ket{2}$ and $0$ for $\ket{0}$. It changes sign under charge conjugation, so it transforms under the odd irrep. A single $Z^-$ is therefore not a symmetric tensor $V \leftarrow V$. However, it is possible to construct it using an **auxiliary space** $A$, which contains the odd irrep:

```math
Z^-_i: V \otimes A \leftarrow V \hspace{2cm} Z^-_{i+1}: V \leftarrow A \otimes V
```

Contracting the auxiliary legs gives the symmetric tensor $Z^-_i Z^-_{i+1}$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_sigma_sigma_light.svg" alt="potts_sigma_sigma" style="width: 373px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_sigma_sigma.svg" alt="potts_sigma_sigma" style="width: 373px; max-width: 80%;">
</div>
```

```@example trg
function potts_gate(::Type{Z2Irrep}, g, h; Δτ = 0.025)
    V = Vect[Z2Irrep](0 => 2, 1 => 1)
    A = Vect[Z2Irrep](1 => 1)

    Z₊ = TensorMap([2  0 0; 0 -1 0; 0 0 -1], V ← V) # Z + Z†
    X₊ = TensorMap([0 √2 0; √2 1 0; 0 0 -1], V ← V) # X + X†
    𝟙 = id(V)

    Z₋ = reshape([0 0 0; 0 0 1; 0 1 0], 3, 1, 3) # with an extra odd leg
    L, R = TensorMap(Z₋, V ⊗ A ← V), TensorMap(Z₋, V ← A ⊗ V)
    @tensor Z₋Z₋[-1 -2; -3 -4] := L[-1 a; -3] * R[-2; a -4]

    h_site = -g * X₊ - h * Z₊
    h_bond = -(Z₊ ⊗ Z₊ + 3 * Z₋Z₋) / 2 + (h_site ⊗ 𝟙 + 𝟙 ⊗ h_site) / 2
    return exp(-Δτ * h_bond)
end
nothing # hide
```

One tensor $T$ covers two sites, but only a small imaginary time $\Delta\tau$. The network is therefore very *anisotropic*, while TNR methods work best when space and time are treated equally. To fix this, we first stack $2^n$ tensors in the time direction using HOTRG:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_stack_light.svg" alt="potts_stack" style="width: 371px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_stack.svg" alt="potts_stack" style="width: 371px; max-width: 80%;">
</div>
```

This is provided by `vertical_stack_exp`. Together with `gate_to_tensor`, we obtain the initial tensor for our TNR schemes.

```@example trg
function potts(parameters...; χ = 16, n = 5)
    T = gate_to_tensor(potts_gate(parameters...))
    return vertical_stack_exp(T, n, truncrank(χ))
end
nothing # hide
```

!!! note "Isotropic tensors"
    We use $\Delta\tau = 0.025$ and $n = 5$. A stack then covers an imaginary time of $2^5 \cdot 0.025 = 0.8$, which makes the tensor approximately isotropic at the critical point (even though $T$ covers two sites). In general, you cannot know this beforehand, but you can measure it with `CFTData`.

### [Phase Diagram](@id custom-models-potts-phase-diagram)

The model has two parameters: the transverse field $g$, which induces fluctuations between the three states, and the longitudinal field $h$, which favors $\ket{0}$ for $h > 0$, and $\ket{1}$ and $\ket{2}$ for $h < 0$. As for the Ashkin-Teller model, we use BTRG to calculate the [ground state degeneracy](@ref phys-identifying-phases):

```julia
function potts_gsd(g, h)
    scheme = BTRG(potts(Z2Irrep, g, h))
    run!(scheme, truncrank(16), maxiter(18); verbosity = 0)
    return ground_state_degeneracy(scheme)
end

# takes about 3 min on my laptop
phase_diagram = [potts_gsd(g, h) for g in 0:0.1:2, h in -2:0.25:1]
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_gsd_light.svg" alt="potts_gsd" style="width: 760px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_gsd.svg" alt="potts_gsd" style="width: 760px; max-width: 80%;">
</div>
```

For large $g$, the fluctuations win and the ground state is unique: the chain is **disordered**. For small $g$, neighboring sites align, and the field $h$ determines which states they can choose from:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_ground_states_light.svg" alt="potts_ground_states" style="width: 857px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_ground_states.svg" alt="potts_ground_states" style="width: 857px; max-width: 80%;">
</div>
```

Remember that only for $h = 0$ there is $S_3$ symmetry. Elsewhere, only charge conjugation $\mathbb{Z}_2$ remains.

- **$h > 0$**: $\ket{0}$ is favored, so $\mathrm{GSD} = 1$. The ground state does not break charge conjugation $\mathbb{Z}_2$, and there is no phase transition between this region and the disordered phase.
- **$h = 0$**: all three states are equivalent, so $\mathrm{GSD} = 3$. The $S_3$ symmetry is spontaneously broken to no symmetry at all.
- **$h < 0$**: $\ket{1}$ and $\ket{2}$ are equally favored, so $\mathrm{GSD} = 2$. Charge conjugation $\mathbb{Z}_2$ is spontaneously broken.

The three ground states only coexist on the line $h = 0$, $g < 1$. Crossing this line, the ground state suddenly jumps from $\ket{0}$ to $\ket{1}$ or $\ket{2}$, which is a **first-order transition**. It ends at $g = 1$ in a critical point, the 3-state Potts model with central charge $c = 4/5$.

From this point, a line of second-order transitions extends to $h < 0$. Here, a $\mathbb{Z}_2$ symmetry is broken, so this is the **Ising transition** with $c = 1/2$. For $h \to -\infty$, the state $\ket{0}$ is no longer accessible, and $\ket{1}$ and $\ket{2}$ act as spin up and down. Equation 2 then reduces to a quantum Ising chain with coupling $3/2$, so the line approaches $g = 3/2$.

### [Order Parameter](@id custom-models-potts-order-parameter)

At $h = 0$, we can follow how the $\mathbb{Z}_3$ symmetry is broken with an [order parameter](@ref phys-measuring-observables):

```math
m = \frac{1}{L} \sum_i Z_i
```

Contrary to the magnetization of the Ising model, $m$ is a complex number. In the three ordered states, it points in the directions $1$, $\omega$ and $\omega^2$. These are equally likely, so they average out to $\langle m \rangle = 0$. We therefore calculate $\langle |m|^2 \rangle = \langle m^* m \rangle$, which needs two impurity tensors, one for $Z$ and one for $Z^\dagger$. We insert the operator on the leg of the left site, between $S_3$ and $S_4$:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_impurities_light.svg" alt="potts_impurities" style="width: 748px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_impurities.svg" alt="potts_impurities" style="width: 748px; max-width: 80%;">
</div>
```

As the impurities carry charge, we use tensors without symmetry. The impurity tensors also have to be stacked. We combine each of them with $2^n - 1$ copies of $T$, such that every stack contains the operator once.

!!! warning "Internal functions"
    TNRKit has no public function to stack impurity tensors yet. We therefore use `_get_hotrg_xproj` and `_step_hotrg_y`, which perform one HOTRG step in the time direction. These are internal functions, as indicated by the underscore, so they can change without notice in a new version of TNRKit.

```julia
using TNRKit: _get_hotrg_xproj, _step_hotrg_y

# tensors without symmetry, in the X eigenbasis
function potts_gate(::Type{Trivial}, g; Δτ = 0.025)
    gate = potts_gate(Z3Irrep, g; Δτ)
    return TensorMap(convert(Array, gate), ℂ^3 ⊗ ℂ^3 ← ℂ^3 ⊗ ℂ^3)
end

function potts_impurity(g, O; χ = 16, n = 5)
    gate = potts_gate(Trivial, g)
    S₂, S₄ = split_gate(gate)
    S₁, S₃ = split_gate(permute(gate, ((1, 3), (2, 4))))
    @tensor S[-1 -2; -3 -4] := S₃[-1; a b] * O[a'; a] * S₄[-2; a' d] * S₂[b c; -3] * S₁[d c; -4]

    # stack S together with 2ⁿ - 1 copies of T
    T = gate_to_tensor(gate)
    for _ in 1:n
        U, = _get_hotrg_xproj(T, T, truncrank(χ))
        S = _step_hotrg_y(S, T, U)
        T = _step_hotrg_y(T, T, U)
    end
    return S
end

function order_parameter(g)
    Z = TensorMap([0 0 1; 1 0 0; 0 1 0], ℂ^3 ← ℂ^3)
    T, S, S̄ = potts(Trivial, g), potts_impurity(g, Z), potts_impurity(g, Z')
    # Z Z† = 1, so the impurity with both operators is T itself
    data = run!(ImpurityHOTRG(T, S, S̄, T), truncrank(16), maxiter(10); verbosity = 0)
    return real(impurity_moment(data, (1, 1)))
end

# takes about 3 min on my laptop, half of it is compilation
gs = 0.5:0.05:1.3
m² = [order_parameter(g) for g in gs]
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_order_parameter_light.svg" alt="potts_order_parameter" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_order_parameter.svg" alt="potts_order_parameter" style="width: 1000px; max-width: 80%;">
</div>
```

The order parameter vanishes at $g = 1$, where the GSD changes from 3 to 1. Close to the transition, it follows the power law $\langle |m|^2 \rangle \propto (1 - g)^{2\beta}$, with the exact **critical exponent** $\beta = 1/9$ of the 3-state Potts model.

### [The 3-State Potts CFT](@id custom-models-potts-cft-data)

The first-order line ends in the critical point $g = 1$, $h = 0$, which is described by the [**3-state Potts CFT**](https://en.wikipedia.org/wiki/Critical_three-state_Potts_model). We extract its [CFT data](@ref phys-cft-data) with LoopTNR. The tensors are $\mathbb{Z}_3$ symmetric, so the scaling dimensions are labeled by the irreps $q$. As in the previous tutorial, we use the shape $[1, 8, 1]$ to also resolve the conformal spins:

```julia
scheme = LoopTNR(potts(Z3Irrep, 1.0))
run!(scheme, truncrank(16), maxiter(6); verbosity = 0)

# takes about 7 min on my laptop, almost all of it is compilation
data = CFTData(scheme; shape = [1, 8, 1], trunc = truncrank(16))

data.central_charge # 0.80

neutral = data.scaling_dimensions[Z3Irrep(0)] # 1, ε, ε' and descendants
charged = data.scaling_dimensions[Z3Irrep(1)] # σ, σ' and descendants

Δ = real.(charged) # scaling dimensions: 0.137, 1.138, 1.138, 1.342, ...
s = imag.(charged) # conformal spins:    0, 1, -1, 0, ...
```

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_conformal_tower_light.svg" alt="potts_conformal_tower" style="width: 1000px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_conformal_tower.svg" alt="potts_conformal_tower" style="width: 1000px; max-width: 80%;">
</div>
```

The colored markers are the results of LoopTNR, and the open markers are the exact values, with their degeneracies. We find the central charge $c = 4/5$ and the following operators:

- **Charge $0$**: above the identity, there is the energy operator $\varepsilon$ with $\Delta_\varepsilon = 4/5$, and $\varepsilon'$ with $\Delta_{\varepsilon'} = 14/5$.
- **Charges $1$ and $2$**: the lowest operator is the spin $\sigma$ with $\Delta_\sigma = 2/15$, which is the order parameter $Z$ of the chain. It is followed by $\sigma'$ with $\Delta_{\sigma'} = 4/3$. Charge conjugation exchanges both charges, so they have the same spectrum.

The scaling dimensions also explain the critical exponent of the order parameter that we found above:

```math
\beta = \frac{\Delta_\sigma}{2 - \Delta_\varepsilon} = \frac{2/15}{2 - 4/5} = \frac{1}{9}
```

!!! note "A larger symmetry"
    At $\Delta = 3$, $s = 3$ there are two states. One is the derivative $\partial T$ of the stress tensor, which exists in every CFT. The other is a new conserved current $W$ with spin $3$. Together, $T$ and $W$ generate the $W_3$ [*algebra*](https://en.wikipedia.org/wiki/W-algebra), an extension of the conformal symmetry.

The transition line for $h < 0$ should be described by the Ising CFT instead. To check this, we follow the central charge during the RG flow, for several points on the line:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/potts_central_charge_flow_light.svg" alt="potts_central_charge_flow" style="width: 760px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/potts_central_charge_flow.svg" alt="potts_central_charge_flow" style="width: 760px; max-width: 80%;">
</div>
```

At $h = 0$, the central charge stays at $4/5$. For every $h < 0$, it flows to $1/2$, no matter how small the field is. This is because $h$ couples to $\sigma + \sigma^\dagger$, which is a *relevant* operator: its scaling dimension $2/15 < 2$, so the field grows with the system size. For small $|h|$, the first steps still see the Potts CFT, until the field takes over and only the Ising transition remains.

This differs from the critical line of the [Ashkin-Teller model](@ref custom-models-critical-line). There, moving along the line is an exactly marginal perturbation, so every point is a different CFT. Here, all points with $h < 0$ flow to the same one.

## Building Your Own Model

We constructed two models that are not built into TNRKit. The same steps apply to your own model:

1. **Write the partition function as a tensor network.** For a classical model, expand the Boltzmann weights in characters. For a quantum chain, split the Trotter gates with an SVD.
2. **Find the symmetries and their irrep basis.** Choose the symmetry you need: the more you impose, the more the CFT data is resolved, but fields and impurities can break it.
3. **Construct the symmetric tensor.** Fill in the blocks directly, or build it from local operators with auxiliary spaces.
4. **Extract the physics.** Start with the GSD to find the phases, use order parameters to identify them, and calculate the CFT data at the critical points.

If your model is of interest to others, consider contributing it to [TNRKit](https://github.com/QuantumKitHub/TNRKit.jl)!

