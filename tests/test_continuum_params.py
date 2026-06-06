"""Tests for continuum BHZ physical parameter presets."""

from __future__ import annotations

import numpy as np

from bhzmoire.continuum_params import QUEUED_PRESET_NOTES, get_continuum_bhz_preset, list_continuum_bhz_presets
from bhzmoire.continuum_scan_utils import params_with_delta, resolve_band_index


def test_miao_fixed_preset_has_expected_parameters():
    preset = get_continuum_bhz_preset("cd3as2_miao_square_delta_m5")
    assert not preset.is_placeholder
    assert preset.params.A == 88.9
    assert preset.params.B == 135.0
    assert preset.params.D == -115.0
    assert preset.params.M == -2.5
    assert preset.params.C == 0.0
    assert preset.recommended["LM_nm"] == 50.0
    assert preset.recommended["V0_meV"] == 4.0


def test_miao_scan_preset_and_delta_to_m_conversion():
    preset = get_continuum_bhz_preset("cd3as2_miao_square_delta_scan")
    params = params_with_delta(preset.params, -6.0)
    assert params.A == preset.params.A
    assert params.B == preset.params.B
    assert params.D == preset.params.D
    assert params.C == preset.params.C
    np.testing.assert_allclose(params.M, -3.0)


def test_queued_presets_are_documented_but_not_active_scan_presets():
    names = list_continuum_bhz_presets()
    assert "cd3as2_tan_valence_8nm_triangular" in names
    for queued in ("sb2te3_tan_2p5nm", "hgTe_7nm_reference", "massive_dirac_tan_control"):
        assert queued in QUEUED_PRESET_NOTES
        assert queued not in names


def test_band_selectors_are_zero_based_for_one_spin_block():
    assert resolve_band_index(1, "top_valence") == 8
    assert resolve_band_index(1, "bottom_conduction") == 9
    assert resolve_band_index(2, "top_valence") == 24
    assert resolve_band_index(2, "bottom_conduction") == 25
    assert resolve_band_index(3, "top_valence") == 48
    assert resolve_band_index(3, "bottom_conduction") == 49
    assert resolve_band_index(3, "index", 17) == 17
