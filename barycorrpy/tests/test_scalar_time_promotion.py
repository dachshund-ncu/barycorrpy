"""Regression coverage for scalar Astropy Time promotion."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from astropy.coordinates import EarthLocation
from astropy.table import Table
from astropy.time import Time
from astropy.utils import iers

from barycorrpy import barycorrpy, PINT_erfautils


@contextmanager
def reject_time_lists():
    """Catch the Time constructor path that probes unrelated formats."""
    original_init = Time.__init__

    def guarded_init(self, val, *args, **kwargs):
        if isinstance(val, list) and any(isinstance(item, Time) for item in val):
            raise AssertionError("Scalar promotion should bypass Time format detection")
        original_init(self, val, *args, **kwargs)

    with patch.object(Time, "__init__", guarded_init):
        yield


class ScalarTimePromotionTests(unittest.TestCase):
    def setUp(self):
        self.site = EarthLocation.from_geodetic(-70.806789, -30.169283, 2241.9)
        self.utc = Time(2458000, 0.123456789012345, format="jd", scale="utc",
                        location=self.site)

    def test_get_bc_vel_preserves_the_time_passed_to_the_correction(self):
        with patch.object(barycorrpy, "BCPy", return_value=(12.5, [], [])) as correct:
            with reject_time_lists():
                scalar, _, _ = barycorrpy.get_BC_vel(self.utc, ra=26.0, dec=-16.0)
                vector, _, _ = barycorrpy.get_BC_vel(self.utc.reshape(1), ra=26.0, dec=-16.0)
                numeric, _, _ = barycorrpy.get_BC_vel(2458000, ra=26.0, dec=-16.0)

        self.assertEqual(correct.call_count, 3)
        for call in correct.call_args_list[:2]:
            actual = call.kwargs["JDUTC"]
            self.assertTrue(actual.isscalar)
            self.assertEqual(actual.scale, self.utc.scale)
            self.assertEqual(actual.jd1, self.utc.jd1)
            self.assertEqual(actual.jd2, self.utc.jd2)
            for coordinate, expected in zip(actual.location.to_geocentric(),
                                            self.utc.location.to_geocentric()):
                self.assertEqual(coordinate, expected)
        numeric_time = correct.call_args.kwargs["JDUTC"]
        self.assertEqual(numeric_time.scale, "utc")
        self.assertEqual(numeric_time.jd, 2458000)
        np.testing.assert_array_equal(scalar, [12.5])
        np.testing.assert_array_equal(vector, scalar)
        np.testing.assert_array_equal(numeric, scalar)

    def test_pint_scalar_matches_vector_and_table_inputs(self):
        table = iers.IERS_B.read(iers.IERS_B_FILE)
        with (iers.conf.set_temp("auto_download", False),
              iers.earth_orientation_table.set(table),
              patch.object(PINT_erfautils, "get_iers_tab", return_value=table)):
            for toa in (self.utc, self.utc.tai):
                with self.subTest(scale=toa.scale):
                    tt = toa.tt
                    vector = toa.reshape(1)
                    toas = Table({"mjd": vector})
                    with reject_time_lists():
                        scalar = PINT_erfautils.gcrs_posvel_from_itrf(self.site, toa, tt)
                        expected = PINT_erfautils.gcrs_posvel_from_itrf(self.site, vector, tt)
                        table_result = PINT_erfautils.gcrs_posvel_from_itrf(self.site, toas, tt)
                    row_result = PINT_erfautils.gcrs_posvel_from_itrf(self.site, toas[0], tt)
                    for result in (scalar, table_result, row_result):
                        for actual, reference in zip(result, expected):
                            self.assertEqual(actual.shape, (1, 3))
                            np.testing.assert_array_equal(actual, reference)
