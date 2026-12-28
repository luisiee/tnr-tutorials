# [Custom Models](@id custom-models)

In the [previous tutorial](@ref phys), we showed how to extract physics from the fixed point tensor. Until now, we have always used the Ising model as an example. TNRKit has [many other models](@ref Included-Models-on-the-square-lattice) built in, but the one you are interested in might not be among them. Luckily, you can construct your own model as well! We consider two types of models:

- **2D classical models**. As an example, we use the [**Ashkin-Teller model**](@ref custom-models-ashkin-teller), which consists of two coupled Ising models.

- **1D quantum models**. Here, we construct the [**3-state quantum Potts chain**](@ref custom-models-3-state-potts) from its Trotter gates.

We apply everything we have learned from the [previous tutorial](@ref phys). We map out phase diagrams, measure the order parameter, and extract CFT data.

```@example trg
using TNRKit
using TensorKit
```

## [2D Classical Model: Ashkin-Teller](@id custom-models-ashkin-teller)

### Constructing the Tensor Network

The partition function for the Ashkin-Teller model is:

```math
Z = \sum_{\{\sigma, \tau = \pm 1\}} \prod_{\langle x, y \rangle} \mathrm{e}^{J (\sigma_x \sigma_y + \tau_x \tau_y) + U \sigma_x \sigma_y \tau_x \tau_y}
```

where $\sigma_x$ and $\tau_x$ are two spins living at site $x$, and $\langle x, y \rangle$ means that $x$ and $y$ are nearest neighbors. These are two Ising models coupled by $U$. The model is invariant under flipping all spins $\sigma$, and under flipping all spins $\tau$. Together, these form a global $\mathbb{Z}_2 \times \mathbb{Z}_2$ symmetry. Since $J$ is the same for both, we can also exchange $\sigma$ and $\tau$, which enlarges the symmetry group to $D_4$. At $J = U$, the energy of a bond only depends on whether the two combined spins $(\sigma, \tau)$ are equal or not. This is the **4-state Potts model**, where all permutations of the four states are a symmetry, $S_4$.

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

The two deltas are the $\mathbb{Z}_2 \times \mathbb{Z}_2$ symmetry: both charges are conserved, so $T$ is block-diagonal. We can summarize the construction of the tensor network as follows:

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_partition_function123_light.svg" alt="ashkin_teller_partition_function123" style="width: 1287px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_partition_function123.svg" alt="ashkin_teller_partition_function123" style="width: 1287px; max-width: 80%;">
</div>
```

To make use of the symmetry, we only store the elements of $T$ that are nonzero. In TensorKit, these are labeled by pairs of [**fusion trees**](https://quantumkithub.github.io/TensorKit.jl/stable/man/fusiontrees/):

```@raw html
<div style="text-align: center;">
<img class="docs-light-only" src="../figures/custom-models/ashkin_teller_fusion_trees_light.svg" alt="ashkin_teller_fusion_trees" style="width: 628px; max-width: 80%;">
<img class="docs-dark-only" src="../figures/custom-models/ashkin_teller_fusion_trees.svg" alt="ashkin_teller_fusion_trees" style="width: 628px; max-width: 80%;">
</div>
```

A fusion tree $f$ describes how the uncoupled irreps $(a_1, b_1) \otimes (a_2, b_2)$ combine into a coupled irrep $(a, b)$. Here, $f_1$ combines the charges of the left and lower leg, and $f_2$ those of the upper and right leg. For $\mathbb{Z}_2 \times \mathbb{Z}_2$, combining charges means adding them modulo 2, for example $(1, 0) \otimes (1, 1) \to (0, 1)$. Since the charges are conserved, both trees must result in the same charge $(a, b)$. This leaves 64 pairs of trees, instead of the $4^4 = 256$ elements of the full tensor! The coefficient for a pair of trees $f_1, f_2$ is:

```math
T[f_1, f_2] = 4 \prod_{i = 1}^4 \sqrt{\hat{w}(a_i, b_i)}
```

The symmetric tensor is built as follows.

```@example trg
function ashkin_teller(J, U)
    I = Z2Irrep ⊠ Z2Irrep
    V = Vect[I]((a, b) => 1 for a in 0:1, b in 0:1)
    # V is a graded vector space: ⨁ irrep, all 4 with multiplicity 1

    w(s, t) = exp(J * (s + t) + U * s * t)
    ŵ(a, b) = sum(w(s, t) * s^a * t^b for s in (1, -1), t in (1, -1)) / 4
    half_weight = Dict(I(a, b) => sqrt(max(ŵ(a, b), 0)) for a in 0:1, b in 0:1) # max: rounding errors

    T = zeros(Float64, V ⊗ V ← V ⊗ V)
    for (f₁, f₂) in fusiontrees(T)
        # product over the charges on all four legs
        T[f₁, f₂] .= 4 * prod(c -> half_weight[c], (f₁.uncoupled..., f₂.uncoupled...))
    end
    return T
end
nothing # hide
```

As an example, we look at the block with coupled charge $(0, 1)$:

```@example trg
T = ashkin_teller(0.4, 0.3)

I = Z2Irrep ⊠ Z2Irrep
block(T, (I)(0, 1))
```

There is one such block for each of the four coupled charges. The rows are the four trees $f_1$ that combine to $(0, 1)$, and the columns are the four trees $f_2$. For example, the element in row 4, column 1 belongs to the trees $f_1: (1, 0) \otimes (1, 1) \to (0, 1)$ and $f_2: (0, 1) \otimes (0, 0) \to (0, 1)$. We can also get it directly from the charges on the four legs:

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

There are three phases, with 1, 2 and 4 ground states. They are separated by three critical lines, which meet in the 4-state Potts model at $J = U = \ln(3) / 4$. Below this point, there is a transition at $\sinh 2J = \mathrm{e}^{-2U}$, which is known exactly and has central charge $c = 1$. This is known as the [**critical line**](@ref custom-models-critical-line). Above it, it splits into two transitions with $c = 1/2$, which are the boundaries of the intermediate phase. There is no exact expression for these lines.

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

The impurity tensors therefore carry a charge themselves, so we cannot store them as symmetric tensors like $T$. This is why we use tensors without symmetry here.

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

### [Critical Line](@id custom-models-critical-line)

The critical line $\sinh 2J = \mathrm{e}^{-2U}$ is special, in that each point corresponds to a different CFT with $c = 1$. This is possible because these CFTs contain an operator with scaling dimension exactly 2, called an *exactly marginal operator*. At $U = 0$, it is easy to see which one: the two Ising models each have an energy operator with scaling dimension 1, so their product $\varepsilon_\sigma \varepsilon_\tau$ has dimension $1 + 1 = 2$. This is what the coupling $U$ adds to the model. In the language of field theory, the line is a **free boson on an orbifold** $S^1/\mathbb{Z}_2$, and moving along it changes the radius of the circle. The two Ising lines are different: there, every point flows to the same Ising CFT with $c = 1/2$.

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

The markers are the results of LoopTNR, and the lines are the exact values below $\Delta \approx 2$. The central charge is $c = 1$ on the whole line, but the spectrum changes:

- **Charges $(0, 0)$**: above the identity, we find $\varepsilon = \varepsilon_\sigma + \varepsilon_\tau$ and $\varepsilon_\sigma - \varepsilon_\tau$. Both have dimension $1$ at $U = 0$. The first decreases to $1/2$, and the second increases to $2$. The marginal operator $\varepsilon_\sigma \varepsilon_\tau$ stays at $2$.
- **Charges $(1, 0)$**: the lowest operator is $\sigma$. Its scaling dimension $\Delta_\sigma = 1/8$ does not change along the line. The charges $(0, 1)$ give the same spectrum for $\tau$.
- **Charges $(1, 1)$**: the lowest operator is $\sigma\tau$, with a scaling dimension that decreases continuously from $1/4$ to $1/8$.

At the 4-state Potts model, $\sigma$, $\tau$ and $\sigma\tau$ have the same scaling dimension, as they form the 3D irrep $[3, 1]$ of $S_4$. Away from this point, the symmetry is only $D_4$, and the irrep splits into $(\sigma, \tau)$ and $\sigma\tau$. 

!!! note "Logarithmic corrections"
    Close to the 4-state Potts model, the results deviate from the exact values. This is because $\varepsilon_\sigma - \varepsilon_\tau$ becomes marginal as well, and causes corrections that only vanish logarithmically with the system size.

## [1D Quantum Model: 3-State Potts](@id custom-models-3-state-potts)

