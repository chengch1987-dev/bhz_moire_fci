# 3x4 QWZ ED Data Convention Audit

## Audited Files

- `data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4_one_body.csv`
- `data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4_two_body.csv`
- `data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4_interspin_ud.csv`
- `data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4_summary.txt`

## Reference Convention

The validated 3x6 benchmark uses:

- `m=-1.3`
- `aM=8`
- `V0=0.85`
- `band=83`
- flat band: `include_dispersion=False`, `flatten_band=True`
- Gaussian interaction: `alpha=10`
- projected-density normalization from `scripts/export_qwz_projected_interaction_for_ed.py`

Reference files:

- `figures/ed/scan_qwz_projected/inputs/qwz_projected_3x6_Ne6_flat_gaussian_alpha10_g1_*`
- `figures/ed/scan_qwz_projected/spectra/3x6_Ne6_flat_gaussian_alpha10_g1_spectrum.csv`

## Audit Result

Before regeneration, the 3x4 files under `data/ed_inputs` used:

- `include_dispersion=True`
- `flatten_band=False`
- `alpha=1.0`
- `one_body_terms=12`
- `two_body_terms=1584`
- `interspin_ud_terms=1584`

Therefore the existing 3x4 data did not match the validated 3x6 flat Gaussian alpha10 convention.

Required explicit status:

```text
3x4 data convention: flat/dispersive = flat after regeneration; previously dispersive
Gaussian alpha = 10 after regeneration; previously 1
matches validated 3x6 flat alpha10 convention: yes after regeneration; no before regeneration
action taken: old files backed up and regenerated
```

## Archive

The previous 3x4 input files were archived before overwriting:

- `analysis/data_convention_audit_3x4/old_3x4_inputs/`

## Regeneration Command

```bash
source .venv/bin/activate
PYTHONPATH=src python scripts/export_qwz_projected_interaction_for_ed.py \
  --N1 3 --N2 4 --Ne 4 \
  --m -1.3 --aM 8 --V0 0.85 --band 83 \
  --interaction gaussian --strength 1.0 --alpha 10.0 \
  --flatten-band \
  --output-prefix data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4
```

## Regenerated Metadata

After regeneration, `data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4_summary.txt` reports:

- `interaction=gaussian`
- `alpha=10.0`
- `include_dispersion=False`
- `flatten_band=True`
- `one_body_terms=0`
- `two_body_terms=1584`
- `interspin_ud_terms=1584`

The regenerated same-spin two-body numerical rows match the existing flat-alpha10 scan input:

- `figures/ed/scan_qwz_projected/inputs/qwz_projected_3x4_Ne4_flat_gaussian_alpha10_g1_two_body.csv`

after ignoring comment metadata.
