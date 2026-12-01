import numpy as np
import pytest
import pyfar as pf
import pyrato as ra
import numpy.testing as npt
import re

from pyrato.parameters import clarity
from pyrato.parameters import sound_strength
from pyrato.parameters import definition
from pyrato.parameters import early_lateral_energy_fraction
from pyrato.parameters import _energy_ratio
from pyrato.parameters import late_lateral_sound_level

from pyrato.parameters import speech_transmission_index_indirect
from pyrato.parameters import modulation_transfer_function
from pyrato.parameters import _sti_calc
from pyrato.parameters import _ambient_noise_correction
from pyrato.parameters import center_time
from pyrato.parameters import interaural_cross_correlation_coefficient
# parameter clarity tests
@pytest.mark.parametrize(
    ("energy", "expected_shape"),
    [
        # 1D single channel
        (np.linspace(1, 0, 1000), (1,)),
        # 2D two channels
        (np.linspace((1, 0.5), (0, 0), 1000).T, (2,)),
        # 3D multichannel (2x3 channels)
        (np.arange(2 * 3 * 1000).reshape(2, 3, 1000), (2, 3)),
    ],
)
def test_clarity_accepts_timedata_and_returns_correct_shape(
    energy, expected_shape, make_edc,
):
    """Test return shape and type of pyfar.TimeData input."""
    edc = make_edc(energy=energy, sampling_rate=1000)
    result = clarity(edc)
    assert isinstance(result, (float, np.ndarray))
    assert result.shape == expected_shape
    assert result.shape == edc.cshape

def test_clarity_rejects_non_numeric_early_time_limit(make_edc):
    """Rejects non-number type early_time_limit."""
    edc = make_edc()
    invalid_time_limit = "not_a_number"
    expected_error_message = "early_time_limit must be a number."

    with pytest.raises(TypeError, match=re.escape(expected_error_message)):
        clarity(edc, invalid_time_limit)

def test_clarity_returns_nan_for_zero_signal():
    """Correct return of NaN for zero signal."""
    edc = pf.TimeData(np.zeros((1, 128)), np.arange(128) / 1000)
    result = clarity(edc)
    assert np.isnan(result)

def test_clarity_calculates_known_reference_value(make_edc):
    """
    Linear decay → early_time_limit at 1/2 energy -> ratio = 1 -> 0 dB.
    Monotonic decay, 1 sample = 1ms.
    """
    edc_vals = np.array([1.0, 0.75, 0.5, 0.0])
    edc = make_edc(energy=edc_vals, sampling_rate=1000)

    result = clarity(edc, early_time_limit=2)
    np.testing.assert_allclose(result, 0.0, atol=1e-5)

def test_clarity_values_for_given_ratio(make_edc):
    """Clarity validation for a given ratio from analytical baseline."""
    energy_early = 1
    energy_late = .5
    energy = np.zeros((3, 1000))
    edc = make_edc(energy=energy,
                   sampling_rate=1000,
                   dynamic_range = 120.0)
    edc.time[..., 10] = energy_early
    edc.time[..., 100] = energy_late
    edc = ra.edc.schroeder_integration(edc, is_energy=True)
    edc = pf.dsp.normalize(edc, reference_method='max')
    result = clarity(edc, early_time_limit=80)
    clarity_value_db = 10 * np.log10(energy_early/energy_late)
    npt.assert_allclose(result, clarity_value_db, atol=1e-5)

def test_clarity_for_exponential_decay(make_edc):
    """Clarity validation for analytical solution from exponential decay."""
    rt60 = 2.0  # seconds
    sampling_rate = 1000
    total_samples = 2000
    early_cutoff = 80  # ms

    # Generate EDC
    edc = make_edc(rt=rt60,
                               sampling_rate=sampling_rate,
                               total_samples=total_samples)
    result = clarity(edc, early_time_limit=early_cutoff)

    # Analytical expected value
    te = early_cutoff / 1000  # convert ms to seconds
    a = 13.8155 / rt60
    expected_ratio = np.exp(a * te) - 1
    expected_dB = 10 * np.log10(expected_ratio)
    np.testing.assert_allclose(result, expected_dB, atol=1e-6)

def test_strength_returns_zero_db_for_identical_edcs(make_edc):
    """Return 0 dB when room and reference EDCs are identical."""
    energy = np.array([1.0, 0.8, 0.4, 0.2])
    edc_room= make_edc(energy=energy, sampling_rate=1000, normalize=False)
    result = sound_strength(edc_room, edc_room)
    npt.assert_allclose(result, 0.0, atol=1e-12)

def test_strength_matches_known_reference_ratio(make_edc):
    """Calculate correct strength for a known energy ratio (2:1 → +3.01 dB)."""
    edc_room= make_edc(
        energy=np.array([2.0, 1.0, 0.0, 0.0]),
        sampling_rate=1000,
        normalize=False,
        dynamic_range=200,
    )
    edc_free_field = make_edc(
        energy=np.array([1.0, 0.5, 0.0, 0.0]),
        sampling_rate=1000,
        normalize=False,
        dynamic_range=200,
    )

    expected = 10 * np.log10(2.0)
    result = sound_strength(edc_room, edc_free_field)
    npt.assert_allclose(result, expected, atol=1e-8)

def test_strength_preserves_multichannel_shape(make_edc):
    """Preserve multichannel shape and compute strength per channel
    independently.
    """
    energy_omni = np.stack([
        np.array([1.0, 0.8, 0.4, 0.2]),
        np.array([2.0, 1.6, 0.8, 0.4]),
    ])
    energy_free_field = np.stack([
        np.array([1.0, 0.8, 0.4, 0.2]),
        np.array([1.0, 0.8, 0.4, 0.2]),
    ])
    edc_room= make_edc(
        energy=energy_omni, sampling_rate=1000, normalize=False)
    edc_free_field = make_edc(
        energy=energy_free_field, sampling_rate=1000, normalize=False)

    result = sound_strength(edc_room, edc_free_field)

    assert result.shape == edc_room.cshape
    npt.assert_allclose(result[0], 0.0, atol=1e-12)
    npt.assert_allclose(result[1], 10*np.log10(2.0), atol=1e-8)

def test_strength_handles_very_short_edcs(make_edc):
    """Handle very short EDCs when integrating over [0, inf]."""
    edc_room= make_edc(
        energy=np.array([2.0, 1.0]), sampling_rate=1000, normalize=False)
    edc_free_field = make_edc(
        energy=np.array([1.0, 0.5]), sampling_rate=1000, normalize=False)

    result = sound_strength(edc_room, edc_free_field)
    npt.assert_allclose(result, 10*np.log10(2.0), atol=1e-12)

def test_sound_strength_scales_correctly_with_single_edc_scaling(make_edc):
    """Scaling only one EDC changes G by the expected dB offset.

    - Scaling edc_roomby factor k  →  G increases by 10*log10(k).
    - Scaling edc_free_field by k   →  G decreases by 10*log10(k).
    """
    room = np.array([2.0, 1.0, 0.4, 0.0])
    ref  = np.array([1.0, 0.5, 0.2, 0.0])
    factor = 4.0
    expected_offset = 10 * np.log10(factor)   # ≈ 6.02 dB

    edc_room= make_edc(energy=room, sampling_rate=1000, normalize=False)
    edc_ref  = make_edc(energy=ref,  sampling_rate=1000, normalize=False)

    baseline = sound_strength(edc_room, edc_ref)

    # Only omni scaled → G should rise by expected_offset
    edc_room_scaled = make_edc(
        energy=factor * room, sampling_rate=1000, normalize=False)
    result_omni_scaled = sound_strength(edc_room_scaled, edc_ref)
    npt.assert_allclose(result_omni_scaled, baseline + expected_offset,
                        atol=1e-8)

    # Only free_field scaled → G should drop by expected_offset
    edc_ref_scaled = make_edc(
        energy=factor * ref, sampling_rate=1000, normalize=False)
    result_ref_scaled = sound_strength(edc_room, edc_ref_scaled)
    npt.assert_allclose(result_ref_scaled, baseline - expected_offset,
                        atol=1e-8)

def test_sound_strength_returns_nan_for_zero_denominator_signal():
    """Correct return of NaN for division by zero signal."""
    edc_room= pf.TimeData(np.ones((1, 128)), np.arange(128) / 1000)
    edc_free_field = pf.TimeData(np.zeros((1, 128)), np.arange(128) / 1000)
    with pytest.warns(RuntimeWarning):
        result = sound_strength(edc_room, edc_free_field)
    assert np.isnan(result)

# parameters definition tests
@pytest.mark.parametrize(
    ("energy", "expected_shape"),
    [
        # 1D single channel
        (np.linspace(1, 0, 1000), (1,)),
        # 2D two channels
        (np.linspace((1, 0.5), (0, 0), 1000).T, (2,)),
        # 3D multichannel (2x3 channels)
        (np.arange(2 * 3 * 1000).reshape(2, 3, 1000), (2, 3)),
    ],
)
def test_definition_accepts_timedata_and_returns_correct_shape(
    energy, expected_shape, make_edc,
):
    """Test return shape and type of pyfar.TimeData input."""
    edc = make_edc(energy=energy, sampling_rate=1000)
    result = definition(edc)
    assert isinstance(result, (float, np.ndarray))
    assert result.shape == expected_shape
    assert result.shape == edc.cshape

def test_definition_rejects_non_numeric_early_time_limit(make_edc):
    """Rejects non-number type early_time_limit."""
    edc = make_edc()
    invalid_time_limit = "not_a_number"
    expected_error_message = "early_time_limit must be a number."

    with pytest.raises(TypeError, match=re.escape(expected_error_message)):
        definition(edc, invalid_time_limit)

def test_definition_returns_zero_for_zero_signal(make_edc):
    """
    Definition must return 0.0 for a zero-energy signal.

    The fixture clips all values to a small noise floor (min_energy),
    so the EDC is flat. The denominator becomes min_energy - 0 (since
    np.inf maps to zero in _energy_ratio), and the numerator becomes
    min_energy - min_energy = 0. The result is therefore 0.0, not NaN.
    """
    edc = make_edc(energy=np.zeros(128), sampling_rate=1000)
    result = definition(edc)
    assert np.isclose(result, 0.0)

def test_definition_calculates_known_reference_value(make_edc):
    """
    Linear decay → early_time_limit at index 2 -> ratio = 0.5
    Monotonic decay, 1 sample = 1ms.
    """
    edc_vals = np.array([1.0, 0.75, 0.5, 0.25, 0.0])  # monotonic decay
    edc = make_edc(energy=edc_vals[np.newaxis, :], sampling_rate=1000)

    result = definition(edc, early_time_limit=2)
    expected = 0.5
    np.testing.assert_allclose(result, expected, atol=1e-5)

def test_definition_for_exponential_decay(make_edc):
    """Definition validation for analytical solution from exponential decay."""
    rt60 = 2.0  # seconds
    sampling_rate = 1000
    total_samples = 2000
    early_cutoff = 80  # ms

    # Generate EDC
    edc = make_edc(rt=rt60,
                   sampling_rate=sampling_rate,
                   total_samples=total_samples)
    result = definition(edc, early_time_limit=early_cutoff)

    # Analytical expected value
    te = early_cutoff / 1000  # convert ms to seconds
    a = 13.8155 / rt60
    expected_ratio = 1- np.exp(-a * te)
    np.testing.assert_allclose(result, expected_ratio, atol=1e-5)


def test_definition_values_for_given_ratio(make_edc):
    """Definition validation for a given ratio from analytical baseline."""
    energy_early = 1
    energy_late = .5
    energy = np.zeros((3, 1000))
    edc = make_edc(energy=energy,
                   sampling_rate=1000,
                   dynamic_range = 120.0)
    edc.time[..., 10] = energy_early
    edc.time[..., 100] = energy_late
    edc = ra.edc.schroeder_integration(edc, is_energy=True)
    edc = pf.dsp.normalize(edc, reference_method='max')
    result = definition(edc, early_time_limit=80)
    definition_value = energy_early/(energy_late+energy_early)
    np.testing.assert_allclose(result, definition_value, atol=1e-5)

# _energy_ratio tests
@pytest.mark.parametrize(
    "limits",
    [[0.0, 0.001, 0.0, 0.005],
    (0.0, 0.001, 0.0, 0.005),
    np.array([0.0, 0.001, 0.0, 0.005])],
)
def test_energy_ratio_accepts_timedata_and_limits_returns_correct_shape(limits,
                                                                        make_edc):
    """Test return shape of pyfar.TimeData and accepted limits input types."""
    energy = np.linspace((1,0.5),(0,0),1000).T
    edc = make_edc(energy=energy, sampling_rate=1000)
    result = _energy_ratio(limits, edc, edc)
    assert isinstance(result, np.ndarray)
    assert result.shape == edc.cshape

def test_energy_ratio_rejects_non_timedata_input():
    """Reject wrong input type of EDC."""
    invalid_input = np.arange(10)
    limits = np.array([0.0, 0.001, 0.0, 0.005])
    expected_message = "energy_decay_curve1 must be a pyfar.TimeData " \
    "or derived object."
    with pytest.raises(TypeError, match=expected_message):
        _energy_ratio(limits, invalid_input, invalid_input)

def test_energy_ratio_rejects_if_second_edc_is_not_timedata(make_edc):
    """Reject if second EDC is of wrong type."""
    edc = make_edc(energy=np.linspace(1, 0, 10), sampling_rate=1000)
    limits = np.array([0.0, 0.001, 0.0, 0.005])
    with pytest.raises(
        TypeError,
        match="energy_decay_curve2 must be a pyfar.TimeData",
    ):
        _energy_ratio(limits, edc, "invalid_type")

def test_energy_ratio_rejects_wrong_shape_limits(make_edc):
    """Limits array wrong shape."""
    edc = make_edc(energy=np.linspace(1, 0, 10), sampling_rate=1000)
    wrong_shape_limits = np.array([0.0, 0.001, 0.005])  # Only 3 elements
    with pytest.raises(ValueError, match="limits must have shape"):
        _energy_ratio(wrong_shape_limits, edc, edc)

def test_energy_ratio_rejects_wrong_type_limits(make_edc):
    """Rejects wrong limits type correctly."""
    edc = make_edc(energy=np.linspace(1, 0, 10), sampling_rate=1000)
    wrong_type_limits = "3, 2, 0.5, 1"  # string
    with pytest.raises(TypeError,
                       match="limits must be a numpy ndarray"):
        _energy_ratio(wrong_type_limits, edc, edc)

def test_energy_ratio_computes_known_ratio_correctly(make_edc):
    """
    If EDC is linear, energy ratio should be 1.

    numerator = e(lim3)-e(lim4) = (1.0 - 0.75) = 0.25
    denominator = e(lim1)-e(lim2) = (0.75 - 0.5) = 0.25
    ratio = 1
    """
    edc_vals = np.array([1.0, 0.75, 0.5, 0.25])
    edc = make_edc(energy=edc_vals, sampling_rate=1000)

    # For linear EDC:
    limits = np.array([0.0, 0.001, 0.001, 0.002])
    result = _energy_ratio(limits, edc, edc)
    npt.assert_allclose(result, 1.0, atol=1e-12)

def test_energy_ratio_np_inf_limits(make_edc):
    """
    Check if np.inf limits are handled correctly.
    """
    energy = [1,0,0,0] # four samples (Dirac)
    edc = make_edc(energy=energy, sampling_rate = 1.0) #sampling rate = 1 sec

    # For linear EDC:
    # should yield 0 - 0 / 1 - 0 = 0
    limits = np.array([0, np.inf, np.inf, np.inf])
    result = _energy_ratio(limits, edc, edc)
    npt.assert_allclose(result, 0.0, atol=1e-12)

@pytest.mark.parametrize(
    "multichannel_energy",
    [
        # 1D, single channel
        np.linspace(1, 0, 10),
        # 2D, two channels
        np.stack([
            np.linspace(1, 0, 10),
            np.linspace(0.5, 0, 10),
        ]),
        # 3D – deterministic 2×3×4 "multichannel" structure
        np.arange(2 * 3 * 4).reshape(2, 3, 4),
    ],
    ids=["1D_single_channel", "2D_two_channels", "3D_deterministic"],
)
def test_energy_ratio_preserves_multichannel_shape_correctly(
    multichannel_energy,
    make_edc,
):
    """Preserves any multichannel shape (1,), (2,), (2,3,)."""
    edc = make_edc(energy=multichannel_energy, sampling_rate=1000)
    limits = np.array([0.0, np.inf, 0.0, 0.003])

    result = _energy_ratio(limits, edc, edc)

    assert result.shape == edc.cshape

@pytest.mark.parametrize(
    "multichannel_energy",
    [
        np.linspace(1, 0, 10),
        np.stack([
            np.linspace(1, 0, 10),
            np.linspace(0.5, 0, 10),
        ]),
        np.arange(2 * 3 * 4).reshape(2, 3, 4),
    ],
    ids=["1D", "2D", "3D"],
)
@pytest.mark.parametrize(
    "limits_config",
    [
        (np.array([0.0, 0.003, 0.0, np.inf]), "infinite_numerator"),
        (np.array([0.0, np.inf, 0.0, 0.003]), "infinite_denominator"),
        (np.array([0.0, np.inf, 0.0, np.inf]), "infinite_both"),
    ],
    ids=["numerator_inf", "denominator_inf", "both_inf"],
)
def test_energy_ratio_infinite_limits_multichannel(
    multichannel_energy,
    make_edc,
    limits_config,
):
    """
    Handle infinite limits in various combinations with multichannel EDCs.

    Tests three scenarios:
    - Infinite numerator limit only (lim4 = ∞)
    - Infinite denominator limit only (lim2 = ∞)
    - Both infinite limits (lim2 = ∞ and lim4 = ∞)

    """
    limits, _description = limits_config
    edc = make_edc(energy=multichannel_energy, sampling_rate=1000)

    result = _energy_ratio(limits, edc, edc)

    assert result.shape == edc.cshape

def test_energy_ratio_returns_nan_for_zero_denominator(make_edc):
    """If denominator e(lim1)-e(lim2)=0, expect NaN (invalid ratio)."""
    energy = np.ones(10)
    edc = make_edc(energy=energy, sampling_rate=1000)
    limits = np.array([0.0, 0.001, 0.002, 0.003])
    with pytest.warns(
        RuntimeWarning, match="invalid value encountered in divide",
    ):
        result = _energy_ratio(limits, edc, edc)
    assert np.isnan(result)

def test_energy_ratio_matches_reference_case(make_edc):
    r"""
    Analytical reference:
    EDC = exp(-a*t). For exponential decay, ratio known analytically from
    .. math::
        ER = \frac{
            \displaystyle e(lim3) - e(lim4)
        }{
            \displaystyle e(lim1) - e(lim2)
        }.
    where :math:`[lim1, ..., lim4]` are the time limits and here
    the energy ratio is efficiently computed from the EDC :math:`e(t)'.
    """
    sampling_rate = 1000
    a = 13.8155  # decay constant
    times = np.arange(1000) / sampling_rate
    edc_vals = np.exp(-a * times)
    edc = make_edc(energy=edc_vals, sampling_rate=sampling_rate)

    limits = np.array([0.0, 0.02, 0.0, 0.05])
    lim1, lim2, lim3, lim4 = limits

    analytical_ratio = (
        (np.exp(-a*lim3) - np.exp(-a*lim4)) /
        (np.exp(-a*lim1) - np.exp(-a*lim2))
    )

    result = _energy_ratio(limits, edc, edc)
    npt.assert_allclose(result, analytical_ratio, atol=1e-8)

def test_energy_ratio_works_with_two_different_edcs(make_edc):
    """
    Energy ratio between two different EDCs should compute distinct ratio.
    """
    edc1 = make_edc(energy=np.linspace(1, 0, 10), sampling_rate=1000)
    edc2 = make_edc(energy=np.linspace(1, 0, 10) ** 2, sampling_rate=1000)

    limits = np.array([0.0, 0.002, 0.0, 0.004])
    # Expect a ratio != 1 because edc2 decays faster
    ratio = _energy_ratio(limits, edc1, edc2)
    assert not np.allclose(ratio, 1.0)

def test_energy_ratio_rejects_limits_outside_time_range(make_edc):
    """Limits outside valid time range are rejected."""
    edc1 = make_edc(energy=np.linspace(1, 0, 100), sampling_rate=1000)
    edc2 = make_edc(energy=np.linspace(1, 0, 100), sampling_rate=1000)
    max_time = edc1.times[-1]

    # Test negative limit
    limits_negative = np.array([-0.01, 0.02, 0.02, 0.05])
    with pytest.raises(
        ValueError,
        match=r"limits\[0:2\] must be between 0 and",
    ):
        _energy_ratio(limits_negative, edc1, edc2)

    # Test limit beyond signal length
    limits_too_large = np.array([0.0, 0.02, 0.02, max_time + 0.01])
    with pytest.raises(
        ValueError,
        match=r"limits\[2:4\] must be between 0 and",
    ):
        _energy_ratio(limits_too_large, edc1, edc2)

def test_energy_ratio_handles_different_edc_lengths(make_edc):
    """Validation uses the shorter EDC's time range."""
    edc1 = make_edc(energy=np.linspace(1, 0, 100), sampling_rate=1000)
    edc2 = make_edc(energy=np.linspace(1, 0, 50), sampling_rate=1000)

    # Limit valid for edc1 but not edc2
    limits = np.array([0.0, 0.02, 0.02, 0.06])  # 0.06s > edc2.times[-1]

    with pytest.raises(
        ValueError,
        match=r"limits\[2:4\] must be between 0 and",
    ):
        _energy_ratio(limits, edc1, edc2)

def test_energy_ratio_with_clarity(make_edc):
    """
    Test for _energy_ratio in-use of a RAP-function to check if an edc
    ending with NaN is handled correctly.
    """
    energy = np.ones(1000)
    energy[900:] = np.nan #last ~100ms elements np.nan
    edc = make_edc(energy=energy, sampling_rate=1000)
    early_time_limit_sec = 0.08

    limits = np.array([early_time_limit_sec,
                        np.inf,
                        0.0,
                        early_time_limit_sec])

    result = _energy_ratio(
        limits=limits,
        energy_decay_curve1=edc,
        energy_decay_curve2=edc,
    )
    assert not np.isnan(result)

def test_energy_ratio_with_clarity_nan_limit(make_edc):
    """
    Test for _energy_ratio in-use of a RAP-function to check if np.inf
    are hanled correctly. Should return 1.
    """
    energy = np.ones(1000)
    energy[900:] = np.nan #last ~100ms elements np.nan
    edc = make_edc(energy=energy, sampling_rate=1000)

    limits = np.array([0.0,
                        np.inf,
                        0.0,
                        np.inf])

    result = _energy_ratio(
        limits=limits,
        energy_decay_curve1=edc,
        energy_decay_curve2=edc,
    )
    assert np.allclose(result, 1.0)

def test_energy_ratio_handles_different_channel_shapes(make_edc):
    """
    Test that _energy_ratio raises an error for EDCs with different channel
    shapes.
    """
    # Create EDC with cshape (2,)
    energy1 = np.stack([
        np.linspace(1, 0, 100),
        np.linspace(0.8, 0, 100),
    ])
    edc1 = make_edc(energy=energy1, sampling_rate=1000)
    assert edc1.cshape == (2,)

    # Create EDC with cshape (3,)
    energy2 = np.stack([
        np.linspace(1, 0, 100),
        np.linspace(0.8, 0, 100),
        np.linspace(0.6, 0, 100),
    ])
    edc2 = make_edc(energy=energy2, sampling_rate=1000)
    assert edc2.cshape == (3,)

    # Limits for both numerator and denominator
    limits = np.array([0.0, 0.02, 0.0, 0.05])

    # Should raise ValueError due to shape mismatch with clear message
    with pytest.raises(
        ValueError,
        match="energy_decay_curve1 and energy_decay_curve2 must have the same "
              "channel shape",
    ):
        _energy_ratio(limits, edc1, edc2)


# parameter early lateral energy fraction (JLF) tests
@pytest.mark.parametrize(
    ("energy", "expected_shape"),
    [
        # 1D single channel
        (np.linspace(1, 0, 1000), (1,)),
        # 2D two channels
        (np.linspace((1, 0.5), (0, 0), 1000).T, (2,)),
        # 3D multichannel (2x3 channels)
        (np.arange(2 * 3 * 1000).reshape(2, 3, 1000), (2, 3)),
    ],
)
def test_JLF_accepts_timedata_and_returns_correct_shape(
    energy, expected_shape, make_edc,
):
    """Return type and shape of pyfar.TimeData input for identical edcs."""
    edc = make_edc(energy=energy, sampling_rate=1000)
    result = early_lateral_energy_fraction(edc, edc)
    assert isinstance(result, (float, np.ndarray))
    assert result.shape == expected_shape
    assert result.shape == edc.cshape

def test_JLF_returns_nan_for_zero_denominator_signal():
    """Correct return of NaN for division by zero signal."""
    edc1 = pf.TimeData(np.ones((1, 128)), np.arange(128) / 1000)
    edc2 = pf.TimeData(np.zeros((1, 128)), np.arange(128) / 1000)
    result = early_lateral_energy_fraction(edc1, edc2)
    assert np.isnan(result)

def test_JLF_calculates_known_reference_value(make_edc):
    """
    Construct simple deterministic EDCs:
    e(0) = 1
    e(0.08) = 0
    e_L(0.005) = 0.5
    e_L(0.08) = 0
    Expected:
    JLF = (0.5 / 1) = 0.5.
    """
    pad = np.zeros(100)
    edc_omni = np.concatenate((
        np.array([1.0]),
        pad,
    ))
    edc_lateral = np.concatenate((
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5]),
        pad,
    ))

    edc_omni = make_edc(energy=edc_omni, sampling_rate=1000)
    edc_lateral = make_edc(energy=edc_lateral,
                           sampling_rate=1000, normalize=False)

    result = early_lateral_energy_fraction(edc_omni, edc_lateral)
    np.testing.assert_allclose(result, 0.5, atol=1e-5)

def test_JLF_is_within_ISO3382_range(make_edc):
    """
    Smoke test: J_LF must fall within the empirically observed range
    reported in ISO 3382 for concert halls: 0.05 to 0.35 (linear).

    Signal design:
    - Onset delay of 3 ms applied manually to both EDCs (co-located mics).
    - Omni RT = 2.0 s, full amplitude.
    - Lateral RT = 2.1 s (slightly longer), amplitude scaled to 0.25
      reflecting the figure-eight mic's reduced sensitivity to the
      direct sound.
    """
    sampling_rate = 44100
    total_samples = 200000
    onset_samples = int(0.003 * sampling_rate)  # 3 ms

    # Build exponential decay manually and prepend onset zeros
    t = np.arange(total_samples - onset_samples) / sampling_rate
    decay_omni    = np.exp(-13.8155 / 2.0 * t)
    decay_lateral = 0.25 * np.exp(-13.8155 / 2.1 * t)

    zeros = np.zeros(onset_samples)
    energy_lateral = make_edc(energy=np.concatenate([zeros, decay_lateral]),
                           sampling_rate=sampling_rate, normalize=False)
    energy_omni = make_edc(energy=np.concatenate([zeros, decay_omni]),
                           sampling_rate=sampling_rate, normalize=False)

    edc_lateral = ra.edc.schroeder_integration(energy_lateral, is_energy=True)
    edc_omni = ra.edc.schroeder_integration(energy_omni, is_energy=True)

    result = early_lateral_energy_fraction(edc_omni, edc_lateral).item()

    # ISO 3382 typical range: 0.05–0.35
    assert 0.05 <= result <= 0.35, (
        f"J_LF = {result:.2f} is outside the ISO 3382 typical range "
        f"[0.05, 0.35]"
    )

def test_JLF_for_exponential_decay_analytical(make_edc):
    """
    JLF validation for analytical solution from exponential decay.

    For an exponential EDC: e(t) = exp(-a*t), where a = 13.8155 / RT

    JLF = (
        (e_L(0.005) - e_L(0.08)) /   # lateral, 5ms to 80ms
        (e_omni(0)  - e_omni(0.08))   # omni,    0ms to 80ms
    )
    """
    sampling_rate = 1000
    total_samples = 2000

    edc_omni = make_edc(rt=2.0, sampling_rate=sampling_rate,
                        total_samples=total_samples)
    edc_lateral = make_edc(rt=2.2, sampling_rate=sampling_rate,
                           total_samples=total_samples)

    result = early_lateral_energy_fraction(edc_omni, edc_lateral)

    # Decay constants
    a_omni = 13.8155 / 2.0
    a_lat  = 13.8155 / 2.2

    # Denominator: e_omni(0) - e_omni(0.08).
    expected_omni = np.exp(-a_omni * 0.0) - np.exp(-a_omni * 0.08)
    # Numerator: e_L(0.005) - e_L(0.08).
    expected_lateral = np.exp(-a_lat * 0.005) - np.exp(-a_lat * 0.08)

    expected = expected_lateral / expected_omni
    np.testing.assert_allclose(result, expected, atol=1e-5)


# late_lateral_level tests
@pytest.mark.parametrize(
    ("energy", "expected_shape"),
    [
        (np.linspace(1, 0, 1000), (1,)),
        (np.linspace((1, 0.5), (0, 0), 1000).T, (2,)),
        (np.arange(2 * 3 * 1000).reshape(2, 3, 1000), (2, 3)),
    ],
)
def test_LJ_accepts_timedata_and_returns_correct_shape(
    energy, expected_shape, make_edc,
):
    """Return type and shape of pyfar.TimeData input for identical edcs."""
    edc = make_edc(energy=energy, sampling_rate=1000)
    result = late_lateral_sound_level(edc, edc)

    assert isinstance(result, (float, np.ndarray))
    assert result.shape == expected_shape
    assert result.shape == edc.cshape

def test_LJ_returns_nan_for_zero_denominator_signal():
    """Correct return of NaN for division by zero signal."""
    edc_ref = pf.TimeData(np.zeros((1, 128)), np.arange(128) / 1000)
    edc_lat = pf.TimeData(np.ones((1, 128)), np.arange(128) / 1000)

    result = late_lateral_sound_level(edc_ref, edc_lat)
    assert np.isnan(result)

def test_LJ_calculates_known_reference_value(make_edc):
    """
    Construct simple deterministic EDCs:
    e_10(0)   = 1
    e_L(0.08) = 0.5
    Expected:
    LJ = 10*log10(0.5) = -3.0103 dB.
    """

    pad = np.zeros(200)

    edc_ref = np.concatenate(([1.0], pad))

    # 80 ms at 1 kHz sampling rate -> index 80
    edc_lateral = np.concatenate((
        np.zeros(80),
        np.array([0.5]),
        pad,
    ))

    edc_ref = make_edc(energy=edc_ref, sampling_rate=1000)
    edc_lateral = make_edc(energy=edc_lateral,
                           sampling_rate=1000, normalize=False)

    result = late_lateral_sound_level(edc_ref, edc_lateral)

    expected = 10 * np.log10(0.5)
    np.testing.assert_allclose(result, expected, atol=1e-5)

def test_LJ_for_exponential_decay_analytical(make_edc):
    """
    LJ validation for analytical exponential decay:
    e(t) = exp(-a*t)
    LJ = 10*log10(e_L(0.08) / e_10(0)).
    """

    sampling_rate = 1000
    total_samples = 2000

    # emulating free field impulse response
    edc_ref = make_edc(rt=0.01,
                       sampling_rate=sampling_rate,
                       total_samples=total_samples)

    edc_lat = make_edc(rt=2.2,
                       sampling_rate=sampling_rate,
                       total_samples=total_samples)

    result = late_lateral_sound_level(edc_ref, edc_lat)

    a_lat = 13.8155 / 2.2

    expected = 10 * np.log10(np.exp(-a_lat * 0.08))

    np.testing.assert_allclose(result, expected, atol=1e-5)

def test_sti_data_input():
    """
    TypeError is raised when input data is not a pyfar.Signal.
    """
    sig = np.zeros(100)
    match="Input data must be a pyfar.Signal."
    with pytest.raises(TypeError, match=match):
        speech_transmission_index_indirect(sig)

def test_sti_snr_value_error():
    """
    ValueError is raised when SNR consists
    of the wrong number of components.
    """
    sig = pf.Signal(np.zeros(70560), 44100)
    snr = np.zeros(6)  # Incorrect: only 6 bands instead of 7
    match = r"Input 'snr' must have shape.*7 octave bands"
    with pytest.raises(ValueError, match=match):
        speech_transmission_index_indirect(sig, snr=snr)

def test_sti_level_value_error():
    """
    ValueError is raised when level consists
    of the wrong number of components.
    """
    sig = pf.Signal(np.zeros(70560), 44100)
    level = np.zeros(6)  # Incorrect: only 6 bands instead of 7
    match = r"Input 'level' must have shape.*7 octave bands"
    with pytest.raises(ValueError, match=match):
        speech_transmission_index_indirect(sig, level=level)

def test_sti_snr_warning():
    """
    UserWarning is raised when SNR is less than 20 dB for every octave band.
    """
    sig = pf.Signal(np.zeros(70560), 44100)
    snr = np.ones(7) * 10  # SNR less than 20 dB
    match = "Input 'snr' should be at least 20 dB for every octave band."
    with pytest.warns(UserWarning, match=match):
        speech_transmission_index_indirect(sig, snr=snr)

def test_sti_level_warning():
    """
    UserWarning is raised when level is less than 1 dB for every octave band.
    """
    sig = pf.Signal(np.zeros(70560), 44100)
    level = np.ones(7) * 0.5  # level less than 1 dB
    match = "Input 'level' should be at least 1 dB for every octave band."
    with pytest.warns(UserWarning, match=match):
        speech_transmission_index_indirect(sig, level=level)

def test_sti_warn_length():
    """
    ValueError is raised when the input signal is less than 1.6 seconds long.
    """
    sig = pf.Signal(np.ones((31072)), 44100)
    match = "Input signal must be at least 1.6 seconds long."
    with pytest.raises(ValueError, match=match):
        speech_transmission_index_indirect(sig)

def test_sti_warn_data_type_unknown():
    """
    ValueError is raised when an unknown data type is given.
    """
    sig = pf.Signal(np.zeros(70560), 44100)
    with pytest.raises(ValueError, match="rir_type is 'generic' but must "
                       "be 'electrical' or 'acoustical'."):
        speech_transmission_index_indirect(sig, rir_type="generic")

def test_sti_ambient_noise_correction_type_error():
    """
    TypeError is raised when ambient_noise_correction is not a boolean.
    """
    sig = pf.Signal(np.zeros(70560), 44100)
    match = "ambient_noise_correction must be a boolean."
    with pytest.raises(TypeError, match=match):
        speech_transmission_index_indirect(sig, ambient_noise_correction="yes")

def test_sti_1D_shape():
    """
    Output shape is correct for a 1D input signal.
    """
    shape_expected = (2,)
    sig = pf.Signal(np.ones((2,70560)), 44100)
    array = speech_transmission_index_indirect(sig, rir_type="acoustical")
    assert array.shape == shape_expected

def test_sti_2D_shape():
    """
    Output shape is correct for a 2D input signal.
    """
    shape_expected = (2,2)
    sig = pf.Signal(np.ones((2,2,70560)), 44100)
    sti_test = speech_transmission_index_indirect(sig, rir_type="acoustical")
    assert sti_test.shape == shape_expected

def test_sti_snr_shape_broadcast():
    """
    SNR with shape (7,) is correctly broadcast to all channels.
    """
    sig = pf.Signal(np.ones((2, 70560)), 44100)
    snr = np.ones(7) * 30  # Shape (7,) should work for any channel count
    sti_test = speech_transmission_index_indirect(sig, snr=snr)
    assert sti_test.shape == (2,)

def test_sti_level_shape_broadcast():
    """
    Level with shape (7,) is correctly broadcast to all channels.
    """
    sig = pf.Signal(np.ones((2, 70560)), 44100)
    level = np.ones(7) * 60  # Shape (7,) should work for any channel count
    snr = np.ones(7) * 30
    sti_test = speech_transmission_index_indirect(sig, level=level, snr=snr)
    assert sti_test.shape == (2,)

def test_sti_multichannel_different_snr_level():
    """
    Different channels can have different SNR and level values.
    """
    sig = pf.Signal(np.ones((2, 70560)), 44100)
    # Channel 0: high SNR/level, Channel 1: lower SNR/level
    snr = np.array([
        [40, 40, 40, 40, 40, 40, 40],  # Channel 0: high SNR
        [10, 10, 10, 10, 10, 10, 10],  # Channel 1: low SNR
    ])
    level = np.array([
        [70, 70, 70, 70, 70, 70, 70],  # Channel 0: high level
        [50, 50, 50, 50, 50, 50, 50],  # Channel 1: lower level
    ])

    with pytest.warns(UserWarning, match="snr' should be at least 20 dB"):
        sti_test = speech_transmission_index_indirect(
            sig, level=level, snr=snr)

    # Different SNR/level should produce different STI values
    assert sti_test.shape == (2,)
    assert sti_test[0] != sti_test[1]
    # Higher SNR/level should generally produce higher STI
    assert sti_test[0] > sti_test[1]

def test_sti_unit_impulse():
    """
    STI value for a unit impulse signal.
    Ideal case: STI = 1.
    """
    sti_expected = 1
    sig = pf.signals.impulse(70560)
    sti_test = speech_transmission_index_indirect(sig, rir_type="acoustical")
    np.testing.assert_allclose(sti_test, sti_expected, atol=0.01)

def test_mtf_winmf_reference_no_correction():
    """
    Verifies MTF against WinMF reference
    (no level, SNR, or masking applied).

    Small deviations are expected due to differences between
    the pyrato and WinMF octave-band filter implementations. The resulting
    STI is not meaningfully affected.
    """
    time = np.loadtxt('./tests/test_data/room_impulse_response_with_noise.csv')
    ir = pf.Signal(time, 48000)
    mtf = modulation_transfer_function(
        ir, rir_type="acoustical", level=None, snr=np.inf,
        ambient_noise_correction=False)
    mtf_ref = np.loadtxt('./tests/test_data/mtf_ir_WINMF.csv', delimiter=';').T
    # atol=0.07 accounts for octave-band filter differences between
    # pyfar and WinMF
    np.testing.assert_allclose(mtf, mtf_ref, atol=0.07)

def test_mtf_winmf_reference_snr_correction():
    """
    Verifies MTF against WinMF reference (level + SNR correction, no masking).

    Small deviations rre expected due to differences between
    the pyrato and WinMF octave-band filter implementations. The resulting
    STI is not meaningfully affected.
    """
    time = np.loadtxt('./tests/test_data/room_impulse_response_with_noise.csv')
    ir = pf.Signal(time, 48000)
    # male speech spectrum at 65 dB(A) (IEC 60268-16:2020, Annex B)
    level = np.array([56, 60, 59, 51, 43, 32, 24], dtype=float)
    # NC-35 classroom background noise (ANSI/ASA S12.2)
    noise_level = np.array([52, 45, 40, 36, 34, 33, 32], dtype=float)
    snr = level - noise_level
    with pytest.warns(UserWarning, match="snr' should be at least 20 dB"):
        mtf = modulation_transfer_function(
            ir, rir_type="acoustical", level=level, snr=snr,
            ambient_noise_correction=False)
    mtf_ref = np.loadtxt('./tests/test_data/mtf_ir_level_snr_WINMF.csv',
                         delimiter=';').T
    np.testing.assert_allclose(mtf, mtf_ref, atol=0.07)

def test_mtf_winmf_reference_masking():
    """
    Verifies MTF against WinMF reference (level + SNR correction + masking).

    Full correction including auditory masking and absolute threshold

    Small deviations are expected due to differences between
    the pyrato and WinMF octave-band filter implementations. The resulting
    STI is not meaningfully affected.
    """
    time = np.loadtxt('./tests/test_data/room_impulse_response_with_noise.csv')
    ir = pf.Signal(time, 48000)
    # male speech spectrum at 65 dB(A) (IEC 60268-16:2020, Annex B)
    level = np.array([56, 60, 59, 51, 43, 32, 24])
    # NC-35 classroom background noise (ANSI/ASA S12.2)
    noise_level = np.array([52, 45, 40, 36, 34, 33, 32])
    snr = level - noise_level
    with pytest.warns(UserWarning, match="snr' should be at least 20 dB"):
        mtf = modulation_transfer_function(
            ir, rir_type="acoustical", level=level, snr=snr,
            ambient_noise_correction=True)
    mtf_ref = np.loadtxt(
        './tests/test_data/mtf_ir_level_snr_masking_WINMF.csv',
        delimiter=';',
    ).T
    np.testing.assert_allclose(mtf, mtf_ref, atol=0.07)

def test_sti_electrical_vs_acoustical():
    """
    STI for electrical signals differs from acoustical due to masking effects.
    """
    sig = pf.signals.impulse(70560)
    level = np.ones(7) * 60
    snr = np.ones(7) * 30

    sti_acoustical = speech_transmission_index_indirect(
        sig, rir_type="acoustical", level=level, snr=snr)
    sti_electrical = speech_transmission_index_indirect(
        sig, rir_type="electrical", level=level, snr=snr)

    # Electrical should have higher STI (no masking)
    assert sti_electrical >= sti_acoustical

def test_sti_ambient_noise_correction_effect():
    """
    Ambient noise correction affects STI values.
    """
    sig = pf.signals.impulse(70560)
    level = np.ones(7) * 60
    snr = np.ones(7) * 20

    sti_with_noise = speech_transmission_index_indirect(
        sig, rir_type="acoustical", level=level, snr=snr,
        ambient_noise_correction=True)
    sti_without_noise = speech_transmission_index_indirect(
        sig, rir_type="acoustical", level=level, snr=snr,
        ambient_noise_correction=False)

    # Ambient noise correction reduces STI
    assert sti_with_noise != sti_without_noise
    assert sti_without_noise > sti_with_noise

def test_mtf_data_input():
    """
    TypeError is raised when input data is not a pyfar.Signal.
    """
    sig = np.zeros(70560)
    snr = np.ones(7) * 30
    match = "Input data must be a pyfar.Signal."
    with pytest.raises(TypeError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=None,
            snr=snr, ambient_noise_correction=True)

def test_mtf_multichannel_error():
    """
    ValueError is raised when input has more than one channel.
    """
    sig = pf.Signal(np.ones((2, 70560)), 44100)
    snr = np.ones(7) * 30
    match = "Input must be a single-channel impulse response"
    with pytest.raises(ValueError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=None,
            snr=snr, ambient_noise_correction=True)

def test_mtf_short_signal_error():
    """
    ValueError is raised when signal is shorter than 1.6 seconds.
    """
    sig = pf.Signal(np.ones(44100), 44100)  # 1 second
    snr = np.ones(7) * 30
    match = "Input signal must be at least 1.6 seconds long"
    with pytest.raises(ValueError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=None,
            snr=snr, ambient_noise_correction=True)

def test_mtf_snr_type_error():
    """
    TypeError is raised when snr is not a numpy array.
    """
    sig = pf.signals.impulse(70560)
    snr = [30, 30, 30, 30, 30, 30, 30]  # List instead of array
    match = "snr must be a numpy array."
    with pytest.raises(TypeError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=None,
            snr=snr, ambient_noise_correction=True)

def test_mtf_snr_shape_error():
    """
    ValueError is raised when snr has wrong shape.
    """
    sig = pf.signals.impulse(70560)
    snr = np.ones(6)  # Wrong: 6 bands instead of 7
    match = re.escape('snr must have shape (7,) for 7 octave bands')
    with pytest.raises(ValueError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=None,
            snr=snr, ambient_noise_correction=True)

def test_mtf_level_type_error():
    """
    TypeError is raised when level is not a numpy array or None.
    """
    sig = pf.signals.impulse(70560)
    snr = np.ones(7) * 30
    level = [60, 60, 60, 60, 60, 60, 60]  # List instead of array
    match = "level must be a numpy array or None."
    with pytest.raises(TypeError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=level,
            snr=snr, ambient_noise_correction=True)

def test_mtf_level_shape_error():
    """
    ValueError is raised when level has wrong shape.
    """
    sig = pf.signals.impulse(70560)
    snr = np.ones(7) * 30
    level = np.ones(6) * 60  # Wrong: 6 bands instead of 7
    match = r"Level must have shape \(7,\) for 7 octave bands"
    with pytest.raises(ValueError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=level,
            snr=snr, ambient_noise_correction=True)

def test_mtf_ambient_noise_correction_type_error():
    """
    TypeError is raised when ambient_noise_correction is not a boolean.
    """
    sig = pf.signals.impulse(70560)
    snr = np.ones(7) * 30
    match = "ambient_noise_correction must be a boolean."
    with pytest.raises(TypeError, match=match):
        modulation_transfer_function(
            sig, rir_type="acoustical", level=None,
            snr=snr, ambient_noise_correction="yes")

def test_mtf_shape():
    """
    MTF output shape is (7, 14) for a valid impulse response.
    """
    sig = pf.signals.impulse(70560)
    snr = np.ones(7) * 30

    mtf = modulation_transfer_function(
        sig, rir_type="acoustical", level=None, snr=snr,
        ambient_noise_correction=True)

    assert mtf.shape == (7, 14)

def test_mtf_snr_reduction():
    """
    MTF is reduced when SNR decreases.
    """
    sig = pf.signals.impulse(70560)

    mtf_high = modulation_transfer_function(
        sig,
        rir_type="acoustical",
        level=None,
        snr=np.ones(7) * 100,
        ambient_noise_correction=False,
    )

    with pytest.warns(UserWarning, match="snr' should be at least 20 dB"):
        mtf_low = modulation_transfer_function(
            sig,
            rir_type="acoustical",
            level=None,
            snr=np.ones(7) * 10,
            ambient_noise_correction=False,
        )

    assert np.all(mtf_low < mtf_high)

def test_mtf_ambient_noise_correction_effect():
    """
    Ambient noise correction reduces MTF values.
    """
    sig = pf.signals.impulse(70560)
    level = np.ones(7) * 60
    snr = np.ones(7) * 20

    mtf_no_amb = modulation_transfer_function(
        sig, "acoustical", level=level, snr=snr,
        ambient_noise_correction=False,
    )

    mtf_amb = modulation_transfer_function(
        sig, "acoustical", level=level, snr=snr, ambient_noise_correction=True,
    )

    assert np.all(mtf_amb <= mtf_no_amb)

def test_mtf_electrical_vs_acoustical():
    """
    Auditory masking is applied only for acoustical signals.
    """
    sig = pf.signals.impulse(70560)
    level = np.ones(7) * 65
    snr = np.ones(7) * 20

    mtf_ac = modulation_transfer_function(
        sig, "acoustical", level=level, snr=snr, ambient_noise_correction=True,
    )

    mtf_el = modulation_transfer_function(
        sig, "electrical", level=level, snr=snr, ambient_noise_correction=True,
    )

    assert np.any(mtf_ac != mtf_el)

def test_mtf_bounds():
    """
    MTF values are bounded between 0 and 1.
    """
    sig = pf.signals.impulse(70560)
    snr = np.ones(7) * 5

    with pytest.warns(UserWarning, match="snr' should be at least 20 dB"):
        mtf = modulation_transfer_function(
            sig, rir_type="acoustical", level=None, snr=snr,
            ambient_noise_correction=True,
        )

    assert np.all(mtf >= 0.0)
    assert np.all(mtf <= 1.0)

def test_ambient_noise_correction_reduces_mtf():
    """
    _ambient_noise_correction returns MTF values <= the input MTF.
    """
    mtf = np.ones((7, 14)) * 0.8
    level = np.ones(7) * 60
    snr = np.ones(7) * 20
    mtf_corrected = _ambient_noise_correction(mtf, level, snr, "acoustical")
    assert np.all(mtf_corrected <= mtf)


def test_ambient_noise_correction_electrical_no_masking():
    """
    For electrical signals, only the ambient noise intensity (Ik) is applied;
    auditory masking and absolute threshold terms are omitted. The corrected
    MTF must therefore be higher than for acoustical signals.
    """
    mtf = np.ones((7, 14)) * 0.8
    level = np.ones(7) * 65
    snr = np.ones(7) * 20
    mtf_acoustic = _ambient_noise_correction(
        mtf.copy(), level, snr, "acoustical")
    mtf_electric = _ambient_noise_correction(
        mtf.copy(), level, snr, "electrical")
    assert np.all(mtf_electric >= mtf_acoustic)


def test_ambient_noise_correction_no_masking_lowest_band():
    """
    No auditory masking is applied for the lowest octave band (125 Hz),
    i.e. I_amk[0] = 0. The correction for the first band depends only on
    Ik and I_rt, not on the adjacent band.
    """
    mtf = np.ones((7, 14)) * 0.8
    level = np.ones(7) * 60
    snr = np.ones(7) * 20
    # Set the first band level very high to produce a large I_k1 masking term
    level_high_first = level.copy()
    level_high_first[0] = 100
    mtf_normal = _ambient_noise_correction(
        mtf.copy(), level, snr, "acoustical")
    mtf_high = _ambient_noise_correction(
        mtf.copy(), level_high_first, snr, "acoustical")
    # The first band should differ only due to Ik/I_rt changes, not I_amk
    # (since I_amk[0] is always forced to 0)
    # The second band is the one that gets masked by the louder first band
    assert not np.allclose(mtf_normal[1], mtf_high[1])


def test_ambient_noise_correction_output_shape():
    """
    _ambient_noise_correction preserves the MTF shape (7, 14).
    """
    mtf = np.ones((7, 14)) * 0.5
    level = np.ones(7) * 60
    snr = np.ones(7) * 25
    mtf_corrected = _ambient_noise_correction(mtf, level, snr, "acoustical")
    assert mtf_corrected.shape == (7, 14)


def test_sti_calc_type_error():
    """
    TypeError is raised when mtf is not a numpy array.
    """
    mtf = [[0.5] * 14] * 7  # List instead of array
    match = "mtf must be a numpy array."
    with pytest.raises(TypeError, match=match):
        _sti_calc(mtf)

def test_sti_calc_mtf_shape_error():
    """
    ValueError is raised when mtf has wrong shape.
    """
    mtf = np.ones((6, 14))  # Wrong: 6 bands instead of 7
    match = (
        r"mtf must have shape \(7, 14\) for 7 octave bands "
        r"and 14 modulation frequencies"
    )
    with pytest.raises(ValueError, match=match):
        _sti_calc(mtf)

def test_sti_calc_mtf_zero_clipping():
    """
    _sti_calc correctly handles MTF=0 (SNR=-inf) by clipping to -15 dB.
    """
    # MTF = 0 leads to log10(0 / (1-0)) = log10(0) = -inf
    mtf = np.zeros((7, 14))
    sti = _sti_calc(mtf)

    # With SNR clipped to -15 dB, TI = (-15 + 15)/30 = 0, STI should be 0
    assert sti == 0.0

def test_sti_calc_mtf_one_clipping():
    """
    _sti_calc correctly handles MTF=1 (SNR=+inf) by clipping to 15 dB.
    """
    # MTF = 1 leads to log10(1 / (1-1)) = log10(1/0) = +inf
    mtf = np.ones((7, 14))
    sti = _sti_calc(mtf)

    # With SNR clipped to 15 dB, TI = (15 + 15)/30 = 1, STI should be 1
    assert sti == 1.0

def test_sti_ir():
    """
    STI value for a simulated IR.
    Compare with WinMF - Measurement Software.
    """
    sti_expected = 0.698
    time = np.loadtxt('./tests/test_data/room_impulse_response_with_noise.csv')
    ir = pf.Signal(time, 48000)
    sti_test = speech_transmission_index_indirect(ir, rir_type="acoustical")
    print(f"STI calculated: {sti_test}")  # Debug-Ausgabe
    np.testing.assert_allclose(sti_test, sti_expected, atol=0.07)

def test_sti_ir_level_snr():
    """
    STI value for a simulated IR.
    Considered level and snr values.
    Compare with WinMF - Measurement Software.
    """
    sti_expected = 0.539
    # male speech spectrum at 65 dB(A) (IEC 60268-16:2020, Annex B)
    level = np.array([56, 60, 59, 51, 43, 32, 24])
    # NC-35 classroom background noise (ANSI/ASA S12.2)
    noise_level = np.array([52, 45, 40, 36, 34, 33, 32])
    snr = level - noise_level
    time = np.loadtxt('./tests/test_data/room_impulse_response_with_noise.csv')
    ir = pf.Signal(time, 48000)
    with pytest.warns(UserWarning, match="snr' should be at least 20 dB"):
        sti_test = speech_transmission_index_indirect(
            ir, rir_type="acoustical", level=level, snr=snr)
    np.testing.assert_allclose(sti_test, sti_expected, atol=0.07)

@pytest.mark.parametrize(
    ("energy", "expected_shape"),
    [
        # 1D single channel
        (np.linspace(1, 0, 1000), (1,)),
        # 2D two channels
        (np.linspace((1, 0.5), (0, 0), 1000).T, (2,)),
        # 3D multichannel (2x3 channels)
        (np.arange(2 * 3 * 1000).reshape(2, 3, 1000), (2, 3)),
    ],
)
def test_center_time_accepts_timedata_and_returns_correct_shape(
    energy, expected_shape, make_edc,
):
    """Test return shape and type of pyfar.TimeData input."""
    edc = make_edc(energy=energy, sampling_rate=1000)
    result = center_time(edc)
    assert isinstance(result, np.ndarray)
    assert result.shape == expected_shape
    assert result.shape == edc.cshape

def test_center_time_rejects_non_timedata():
    """Reject wrong input type."""
    with pytest.raises(TypeError,
                       match="energy_decay_curve must be a pyfar.TimeData"):
        center_time(np.ones(100))

def test_center_time_rejects_edc_not_starting_at_zero():
    """Reject EDC whose time axis does not start at zero."""
    edc = pf.TimeData(np.ones((1, 100)), np.arange(1, 101) / 1000)
    with pytest.raises(ValueError, match="must start at time zero"):
        center_time(edc)

def test_center_time_rejects_zero_initial_energy():
    """Reject EDC with zero initial energy (would cause division by zero)."""
    edc = pf.TimeData(np.zeros((1, 100)), np.arange(100) / 1000)
    with pytest.raises(ValueError, match="Initial energy"):
        center_time(edc)

def test_center_time_accepts_non_uniform_time_spacing():
    """Accept EDC with non-uniform time spacing (trapezoid integration)."""
    # monotonically increasing but not uniform
    times = np.concatenate([[0, 0.001, 0.003], np.arange(4, 101) / 1000])
    edc = pf.TimeData(np.ones((1, len(times))), times)
    result = center_time(edc)
    assert np.all(np.isfinite(result))

def test_center_time_non_uniform_spacing_analytical():
    r"""center_time() is correct for non-uniform spacing with known solution.

    For a linear EDC e(t) = 1 - t/T over [0, T]:

        T_s = integral(e(t), 0, T) / e(0) = (T/2) / 1 = T/2
    """
    T = 0.1  # total duration in seconds
    # non-uniform time grid: dense at start, coarse at end
    times = np.concatenate([
        np.linspace(0, 0.02, 20, endpoint=False),
        np.linspace(0.02, T, 10),
    ])
    edc_values = 1 - times / T
    edc = pf.TimeData(edc_values[np.newaxis, :], times)
    result = center_time(edc)
    npt.assert_allclose(result, T / 2, rtol=1e-6)

def test_center_time_exponential_decay_analytical(make_edc):
    r"""Center time for exponential EDC matches analytical solution.

    For e(t) = exp(-alpha * t) with alpha = 13.8155 / RT60:

        T_s = integral(e(t), 0, inf) / e(0) = 1 / alpha
    """
    rt60 = 2.0
    sampling_rate = 1000
    total_samples = 5000
    edc = make_edc(rt=rt60, sampling_rate=sampling_rate,
                   total_samples=total_samples)
    result = center_time(edc)

    # Analytical expected value
    a = 13.8155 / rt60
    expected = 1 / a
    npt.assert_allclose(result, expected, atol=1e-3)

def test_center_time_multichannel(make_edc):
    """Each channel is computed independently and results differ."""
    energy = np.stack([
        np.exp(-13.8155 / 1.0 * np.arange(2000) / 1000),
        np.exp(-13.8155 / 2.0 * np.arange(2000) / 1000),
    ])
    edc = make_edc(energy=energy, sampling_rate=1000)
    result = center_time(edc)
    assert result[1] > result[0]

def test_center_time_nan_tail_returns_finite_result(make_edc):
    """center_time() returns a finite result when the EDC tail is NaN.

    Lundeby/Chu methods set the noise tail to NaN. The finite head should
    still produce a valid Ts.
    """
    rt60 = 1.0
    sampling_rate = 1000
    total_samples = 2000
    edc = make_edc(rt=rt60, sampling_rate=sampling_rate,
                   total_samples=total_samples)
    # Simulate Lundeby/Chu truncation: set the last 500 samples to NaN
    edc.time[..., 1500:] = np.nan

    result = center_time(edc)

    assert np.all(np.isfinite(result))

@pytest.mark.parametrize(
    ("cshape", "caxis", "expected_shape"),
    [
        # single binaural pair
        ((2,), -1, ()),
        # three binaural pairs
        ((3, 2), -1, (3,)),
        # 2x3 binaural pairs
        ((2, 3, 2), -1, (2, 3)),
        # binaural axis first
        ((2, 3), 0, (3,)),
        # binaural axis in the middle, positive and negative index
        ((3, 2, 4), 1, (3, 4)),
        ((3, 2, 4), -2, (3, 4)),
        # numpy integer as caxis
        ((3, 2, 4), np.int64(1), (3, 4)),
    ],
)
def test_iacc_returns_correct_shape_and_range(cshape, caxis, expected_shape):
    """Return shape cshape without caxis and values within [0, 1]."""
    brir = pf.signals.noise(
        4800, rms=np.ones(cshape), sampling_rate=44100, seed=0)
    result = interaural_cross_correlation_coefficient(brir, caxis=caxis)
    assert result.shape == expected_shape
    assert np.all((result >= 0) & (result <= 1))

def test_iacc_rejects_non_signal_input():
    """Reject input that is not a pyfar.Signal, e.g. pyfar.TimeData."""
    brir = pf.TimeData(np.ones((2, 100)), np.arange(100) / 1000)
    expected_error_message = "brir must be a pyfar.Signal."

    with pytest.raises(TypeError, match=re.escape(expected_error_message)):
        interaural_cross_correlation_coefficient(brir)

@pytest.mark.parametrize(
    ("cshape", "caxis"),
    [
        # default caxis = -1 with one or three ears
        ((1,), -1),
        ((3,), -1),
        # caxis pointing to an axis of size 3
        ((3, 2), 0),
    ],
)
def test_iacc_rejects_wrong_number_of_ears(cshape, caxis):
    """Reject signals whose binaural channel axis is not of size 2."""
    brir = pf.Signal(np.ones((*cshape, 4800)), 44100)
    expected_error_message = (
        "The binaural channel axis given by caxis must have size 2.")

    with pytest.raises(ValueError, match=re.escape(expected_error_message)):
        interaural_cross_correlation_coefficient(brir, caxis=caxis)

@pytest.mark.parametrize("max_lag", [-1e-3, np.nan])
def test_iacc_rejects_invalid_max_lag(max_lag):
    """Reject negative and non-finite max_lag."""
    brir = pf.signals.noise(4800, rms=[1, 1], sampling_rate=44100, seed=0)
    expected_error_message = "max_lag must be finite and non-negative."

    with pytest.raises(ValueError, match=re.escape(expected_error_message)):
        interaural_cross_correlation_coefficient(brir, max_lag=max_lag)

@pytest.mark.parametrize(
    "invalid_time_range",
    [
        # strings are not supported
        "early",
        # list instead of tuple
        [0, 0.08],
        # wrong number of elements
        (0,),
        (0, 0.04, 0.08),
    ],
)
def test_iacc_rejects_invalid_time_range(invalid_time_range):
    """Reject time_range that is not a tuple (t1, t2)."""
    brir = pf.signals.noise(4800, rms=[1, 1], sampling_rate=44100, seed=0)
    expected_error_message = "time_range must be a tuple (t1, t2)."

    with pytest.raises(ValueError, match=re.escape(expected_error_message)):
        interaural_cross_correlation_coefficient(
            brir, time_range=invalid_time_range)

@pytest.mark.parametrize(
    "time_range",
    [
        # empty interval (t1 = t2)
        (0.05, 0.05),
        # negative start
        (-0.01, 0.05),
        # end beyond signal length (signal is approx. 0.11 s long)
        (0, 0.2),
    ],
)
def test_iacc_rejects_invalid_integration_interval(time_range):
    """Reject integration intervals outside the signal or with t1 >= t2."""
    brir = pf.signals.noise(4800, rms=[1, 1], sampling_rate=44100, seed=0)

    with pytest.raises(ValueError, match="Invalid integration interval."):
        interaural_cross_correlation_coefficient(brir, time_range=time_range)

def test_iacc_rejects_one_silent_ear():
    """
    Reject signals where one ear has zero energy for which the IACC is
    undefined.
    """
    brir = pf.signals.noise(4800, rms=[1, 1], sampling_rate=44100, seed=0)
    brir.time[1] = 0

    with pytest.raises(ValueError, match="IACC is undefined"):
        interaural_cross_correlation_coefficient(brir)

def test_iacc_returns_one_for_scaled_copy():
    """
    p_R = gain * p_L yields IACC = 1.
    """
    gain = -0.2
    brir = pf.signals.noise(4800, rms=[1, 1], sampling_rate=44100, seed=0)
    brir.time[1] = gain * brir.time[0]
    result = interaural_cross_correlation_coefficient(brir)
    npt.assert_allclose(result, 1.0, atol=1e-12)

@pytest.mark.parametrize("delay_samples", [-5, 5])
def test_iacc_finds_delay_within_max_lag(delay_samples):
    """
    A delayed copy within |tau| <= 1 ms: IACC = 1.
    """
    brir = pf.signals.impulse(
        1000, delay=[100, 100 + delay_samples], sampling_rate=10000)

    result = interaural_cross_correlation_coefficient(brir)
    npt.assert_allclose(result, 1.0, atol=1e-12)

def test_iacc_ignores_delay_outside_max_lag():
    """
    A copy delayed by 2 ms is outside max_lag = 1 ms (IACC = 0), but within
    max_lag = 3 ms (IACC = 1).
    """
    brir = pf.signals.impulse(1000, delay=[100, 120], sampling_rate=10000)

    result_default_lag = interaural_cross_correlation_coefficient(brir)
    result_large_lag = interaural_cross_correlation_coefficient(
        brir, max_lag=3e-3)

    npt.assert_allclose(result_default_lag, 0.0, atol=1e-12)
    npt.assert_allclose(result_large_lag, 1.0, atol=1e-12)

def test_iacc_calculates_known_reference_value():
    r"""
    Construct simple deterministic ear signals at 1 kHz.

    p_L = delta(t)
    p_R = delta(t) + delta(t - 10 ms)

    The second impulse is outside max_lag, hence
    IACC = 1 / sqrt(1 * 2) = 1 / sqrt(2).
    """
    direct = pf.signals.impulse(100, delay=[0, 0], sampling_rate=1000)
    reflection = pf.signals.impulse(
        100, delay=[0, 10], amplitude=[0, 1], sampling_rate=1000)
    brir = direct + reflection

    result = interaural_cross_correlation_coefficient(brir)
    npt.assert_allclose(result, 1 / np.sqrt(2), atol=1e-12)

def test_iacc_early_and_late_time_range():
    """
    The ISO 3382-1 intervals early (0, 0.08) and late (0.08, None) are
    separated at 80 ms.

    Both ears have an identical impulse at 10 ms (early). In the late part,
    the left ear has an impulse at 200 ms and the right ear at 300 ms,
    which never overlap within max_lag. Hence IACC_E = 1 and IACC_L = 0.
    """
    identical = pf.signals.impulse(
        5000, delay=[100, 100], sampling_rate=10000)
    different = pf.signals.impulse(
        5000, delay=[2000, 3000], sampling_rate=10000)
    brir = identical + different

    iacc_early = interaural_cross_correlation_coefficient(
        brir, time_range=(0, 0.08))
    iacc_late = interaural_cross_correlation_coefficient(
        brir, time_range=(0.08, None))

    npt.assert_allclose(iacc_early, 1.0, atol=1e-12)
    npt.assert_allclose(iacc_late, 0.0, atol=1e-12)

def test_iacc_late_integrates_up_to_end_of_long_signal():
    """
    'late' integrates up to the end of the signal, also beyond one second.

    The 2 s long ear signals contain different impulses at 0.5 s (left) and
    0.6 s (right) and an identical impulse at 1.5 s in both ears. Only the
    identical impulse correlates, hence IACC_L = 1 / sqrt(2 * 2) = 0.5.
    """
    different = pf.signals.impulse(
        20000, delay=[5000, 6000], sampling_rate=10000)
    identical = pf.signals.impulse(
        20000, delay=[15000, 15000], sampling_rate=10000)
    brir = different + identical

    result = interaural_cross_correlation_coefficient(
        brir, time_range=(0.08, None))
    npt.assert_allclose(result, 0.5, atol=1e-12)

def test_iacc_custom_time_range():
    """
    A custom time_range (t1, t2) only evaluates the given interval.

    Both ears have an identical impulse at 30 ms. Additionally, the left
    ear has an impulse at 60 ms and the right ear at 70 ms. The interval
    (20 ms, 40 ms) contains only the identical impulse, hence IACC = 1.
    The default time_range (0, None) uses the entire signal and contains
    all impulses, hence IACC = 1 / sqrt(2 * 2) = 0.5.
    """
    identical = pf.signals.impulse(
        1000, delay=[300, 300], sampling_rate=10000)
    different = pf.signals.impulse(
        1000, delay=[600, 700], sampling_rate=10000)
    brir = identical + different

    iacc_custom = interaural_cross_correlation_coefficient(
        brir, time_range=(0.02, 0.04))
    iacc_default = interaural_cross_correlation_coefficient(brir)

    npt.assert_allclose(iacc_custom, 1.0, atol=1e-12)
    npt.assert_allclose(iacc_default, 0.5, atol=1e-12)

def test_iacc_multichannel():
    """
    Each binaural pair is evaluated independently.
    """
    # delays in samples for each binaural pair and ear
    delays = [[100, 100], [100, 200]]
    brir = pf.signals.impulse(1000, delay=delays, sampling_rate=10000)

    result = interaural_cross_correlation_coefficient(brir)
    npt.assert_allclose(result, [1.0, 0.0], atol=1e-12)

@pytest.mark.parametrize("caxis", [0, -2])
def test_iacc_caxis(caxis):
    """
    The binaural axis can be selected with caxis.

    With cshape = (2, 2) and caxis = 0, the binaural pairs are the columns:
    (100, 200) is delayed by 10 ms (IACC = 0) and (100, 100) is identical
    (IACC = 1). With the default caxis = -1, the pairs are the rows:
    (100, 100) gives IACC = 1 and (200, 100) gives IACC = 0.
    """
    delays = [[100, 100], [200, 100]]
    brir = pf.signals.impulse(1000, delay=delays, sampling_rate=10000)

    result = interaural_cross_correlation_coefficient(brir, caxis=caxis)
    npt.assert_allclose(result, [0.0, 1.0], atol=1e-12)
    result_default = interaural_cross_correlation_coefficient(brir)
    npt.assert_allclose(result_default, [1.0, 0.0], atol=1e-12)

def test_iacc_caxis_matches_single_pairs():
    """Each pair along caxis gives the same IACC as computed on its own."""
    brir = pf.signals.noise(
        4800, rms=np.ones((3, 2, 4)), sampling_rate=44100, seed=0)
    result = interaural_cross_correlation_coefficient(brir, caxis=1)

    for i in range(3):
        for j in range(4):
            npt.assert_allclose(
                result[i, j],
                interaural_cross_correlation_coefficient(brir[i, :, j]),
                atol=1e-12)

@pytest.mark.parametrize("caxis", [0.5, True, "1"])
def test_iacc_rejects_non_integer_caxis(caxis):
    """Reject caxis that is not an integer."""
    brir = pf.signals.noise(
        4800, rms=np.ones((3, 2)), sampling_rate=44100, seed=0)
    expected_error_message = "caxis must be an integer."

    with pytest.raises(TypeError, match=re.escape(expected_error_message)):
        interaural_cross_correlation_coefficient(brir, caxis=caxis)

@pytest.mark.parametrize("caxis", [2, -3])
def test_iacc_rejects_out_of_range_caxis(caxis):
    """Reject caxis outside the range of the channel axes."""
    brir = pf.signals.noise(
        4800, rms=np.ones((3, 2)), sampling_rate=44100, seed=0)
    expected_error_message = "caxis must be in the range [-2, 1]."

    with pytest.raises(ValueError, match=re.escape(expected_error_message)):
        interaural_cross_correlation_coefficient(brir, caxis=caxis)
