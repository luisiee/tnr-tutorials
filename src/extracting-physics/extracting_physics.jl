using TNRKit, TensorKit

scheme = BTRG(classical_ising(ising_βc))
run!(scheme, truncrank(16), maxiter(8); verbosity = 1)

data = CFTData(scheme; shape = [1, 4, 1])

println("c = ", data.central_charge)

for k in keys(data.scaling_dimensions)
    values = data.scaling_dimensions[k]
    println(k, "  Δ = ", real.(values), "  s = ", imag.(values))
end
