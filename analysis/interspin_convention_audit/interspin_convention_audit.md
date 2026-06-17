# Interspin Convention Audit

## Existing same-spin two-body CSV

File audited:

`data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3_two_body.csv`

Rows have fields:

```text
a,b,c,d,re,im
```

The exporter generates each row from two occupied momenta `d`, `c` and a
transfer `q`:

```text
a = d + q
b = c - q
amplitude = 0.5 * V(q) * Lambda(d,q) * Lambda(c,-q) / Norb
```

The documented operator in the CSV is:

```text
amplitude * d_a^dagger d_b^dagger d_c d_d
```

This is a projected density-transfer pair-scattering convention for same-spin
fermions. It is not an explicitly antisymmetrized matrix element in the CSV
itself; same-spin exchange signs enter through the fermion operators. The CSV
does include the same-spin density-density pair-counting factor `1/2`.

The CSV is Hermitian under the same-spin normal-order conjugation:

```text
(a,b,c,d) -> (c,d,a,b)
```

For the 2x3 benchmark this relation holds to roundoff.

## Opposite-spin safety

It is unsafe to use the same-spin CSV directly as the physical
`H_up_down` data source because:

- the rows include the same-spin `1/2` pair-counting factor;
- their Hermitian pairing is the same-spin normal-order convention, not the
  fixed-label opposite-spin adjoint convention;
- opposite spins are distinguishable and must not reuse same-spin exchange
  antisymmetrization logic.

The previous mapped/Hermitian-projected C++ construction is therefore only a
structural check. It produces a Hermitian opposite-spin operator, but its
normalization is half of the direct opposite-spin density-density operator.

## Direct interspin CSV

The direct file added in this step is:

`data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3_interspin_ud.csv`

Rows have fields:

```text
up_create,up_annihilate,down_create,down_annihilate,re,im
```

Each raw row represents:

```text
A * d_up_create,up^dagger d_up_annihilate,up
    d_down_create,down^dagger d_down_annihilate,down
```

with

```text
A = V(q) * Lambda_up(k_up,q) * Lambda_down(k_down,-q) / Norb
```

For the current benchmark `Lambda_up = Lambda_down = Lambda_QWZ`.

No same-spin exchange antisymmetrization and no same-spin `1/2` pair-counting
factor are included in the direct row amplitude.

The direct CSV stores the raw transfer amplitudes. The C++ direct-data path
constructs the Hermitian operator by adding each raw row and its Hermitian
conjugate with half weight. This is documented in
`hermitian_interspin_density_terms`.

## 2x3 audit result

For `N1 x N2 = 2 x 3`, `Nup = Ndown = 2`:

- direct interspin rows: `180`
- max Hermiticity error of direct `H_up_down`: `0`
- max difference `|H_mapped - H_direct|`: `0.0602553`
- max difference `|H_mapped - 0.5 H_direct|`: `0`

The mismatch is therefore a pure factor of two from the same-spin `1/2`
pair-counting convention in the original two-body CSV.

## Physical spinful convention

The spinful Hamiltonian convention for later use is:

```text
H(lambda) = H_upup + H_downdown + lambda * H_updown
```

`H_updown` is defined without the same-spin `1/2` pair-counting factor. If one
starts from a density-density form

```text
(1/2) sum_{sigma,sigma'} rho_sigma rho_sigma'
```

then the two cross terms `rho_up rho_down` and `rho_down rho_up` combine into
one distinguishable-spin interaction `H_updown` with no additional `1/2`.
Therefore the old mapped same-spin path is useful only as a structural
diagnostic and must not be used as the physical opposite-spin interaction
normalization.

The independent Python/C++ full-space benchmark in
`scripts/benchmark_interspin_direct_matrix.py` verifies this convention with a
toy `U n_up n_down` term: occupied states receive `U`, not `U/2`.
