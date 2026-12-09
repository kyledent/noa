# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Signal processing (noa::signal).

The functions are re-exported here under noa's names: ``signal.bandpass(...)``,
``signal.phase_shift_2d(...)``. Three sub-modules hold a function of their own name
(``bandpass``, ``phase_shift``, ``filter_spectrum``), so ``signal.bandpass`` is the function; to
reach such a module itself use ``importlib.import_module("noa_python.signal.bandpass")``.
"""
from .bandpass import (  # noqa: F401
    Bandpass,
    Highpass,
    Lowpass,
    bandpass,
    bandpass_1d,
    bandpass_2d,
    bandpass_3d,
    highpass,
    highpass_1d,
    highpass_2d,
    highpass_3d,
    lowpass,
    lowpass_1d,
    lowpass_2d,
    lowpass_3d,
)
from .ctf import (  # noqa: F401
    CTFAnisotropic,
    CTFIsotropic,
    DefocusAstigmatic,
    ctf_anisotropic,
    ctf_anisotropic_2d,
    ctf_isotropic,
    ctf_isotropic_1d,
    ctf_isotropic_2d,
    ctf_isotropic_3d,
    relativistic_electron_wavelength,
)
from .filter_spectrum import (  # noqa: F401
    FFTFREQ_RANGE_DEFAULT,
    Linspace,
    filter_spectrum,
    filter_spectrum_1d,
    filter_spectrum_2d,
    filter_spectrum_3d,
)
from .phase_shift import phase_shift, phase_shift_1d, phase_shift_2d, phase_shift_3d  # noqa: F401
from .standardize import (  # noqa: F401
    standardize_ifft,
    standardize_ifft1,
    standardize_ifft2,
    standardize_ifft3,
)
from .window import (  # noqa: F401
    window_blackman,
    window_blackman_sample,
    window_gaussian,
    window_gaussian_sample,
    window_sinc,
    window_sinc_sample,
)
