"""Check temperature conversions using synthetic data only."""

import copy
import unittest

import numpy as np
import xarray as xr

from transform import kelvin_to_celsius, placeholders, transform, validate_unit_conversions


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = xr.Dataset({"temperature": ("x", [273.15, 293.15, np.nan]),
                                   "rain": ("x", [1., 2., 3.])},
                                  attrs={"history": "original"})
        self.dataset.temperature.attrs = {"units": "K", "long_name": "Temperature",
                                          "valid_range": [200., 330.]}
        self.dataset.temperature.encoding = {"scale_factor": 0.01, "add_offset": 200.}
        self.config = {"selection": {"variables": ["temperature", "rain"]},
                       "processing": {"unit_conversions": {
                           "enabled": True,
                           "variables": {"temperature": "kelvin_to_celsius"}},
                           "filter": {"enabled": False}, "corrections": {}}}

    def test_conversion_preserves_missing_values_other_variables_and_input(self):
        original = self.dataset.copy(deep=True)
        result = transform(self.dataset, self.config)
        np.testing.assert_allclose(result.temperature, [0., 20., np.nan], atol=1e-10)
        xr.testing.assert_identical(result.rain, original.rain)
        xr.testing.assert_identical(self.dataset, original)
        self.assertEqual(result.temperature.attrs["units"], "degC")
        self.assertEqual(result.temperature.attrs["long_name"], "Temperature")
        np.testing.assert_allclose(result.temperature.attrs["valid_range"], [-73.15, 56.85])
        self.assertNotIn("add_offset", result.temperature.encoding)
        self.assertIn("original", result.attrs["history"])
        self.assertIn("K to degC", result.attrs["history"])
        self.assertEqual(placeholders(self.config), [])

    def test_disabled_conversion_preserves_dataset(self):
        self.config["processing"]["unit_conversions"]["enabled"] = False
        self.assertIs(transform(self.dataset, self.config), self.dataset)

    def test_conversion_method_can_be_used_independently(self):
        variable = self.dataset.temperature.copy(deep=True)
        result = kelvin_to_celsius(variable)
        np.testing.assert_allclose(result, [0., 20., np.nan], atol=1e-10)
        self.assertEqual(result.attrs["units"], "degC")
        np.testing.assert_allclose(result.attrs["valid_range"], [-73.15, 56.85])
        xr.testing.assert_identical(variable, self.dataset.temperature)
        self.assertEqual(result.encoding, {})

    def test_conversion_method_rejects_invalid_input(self):
        for variable in (xr.DataArray([273.15]),
                         xr.DataArray([20.], attrs={"units": "degC"}),
                         xr.DataArray(["273.15"], attrs={"units": "K"}),
                         xr.DataArray([True], attrs={"units": "K"})):
            with self.subTest(variable=variable), self.assertRaises(ValueError):
                kelvin_to_celsius(variable)

    def test_method_name_resolves_without_definitions(self):
        result = transform(self.dataset, self.config)
        self.assertEqual(result.temperature.attrs["units"], "degC")
        self.assertIn("using kelvin_to_celsius", result.attrs["history"])

    def test_missing_or_wrong_source_units_are_rejected(self):
        for units in (None, "degC"):
            with self.subTest(units=units):
                self.dataset.temperature.attrs["units"] = units
                with self.assertRaisesRegex(ValueError, "source units K"):
                    transform(self.dataset, self.config)

    def test_missing_variable_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing from the dataset"):
            transform(self.dataset.drop_vars("temperature"), self.config)

    def test_disabled_or_unlisted_variables_preserve_dataset(self):
        for variables in ({}, {"temperature": None}):
            self.config["processing"]["unit_conversions"]["variables"] = variables
            self.assertIs(transform(self.dataset, self.config), self.dataset)

    def test_null_variable_is_preserved_while_another_is_converted(self):
        self.dataset.rain.attrs["units"] = "K"
        self.config["processing"]["unit_conversions"]["variables"]["rain"] = None
        result = transform(self.dataset, self.config)
        xr.testing.assert_identical(result.rain, self.dataset.rain)
        self.assertEqual(result.temperature.attrs["units"], "degC")

    def test_invalid_settings_are_rejected(self):
        for key, value in (
                ("definitions", {}),
                ("mappings", {}),
                ("variables", None),
                ("variables", {"unknown": "kelvin_to_celsius"}),
                ("variables", {"temperature": "unknown"}),
                ("variables", {"temperature": {"kelvin_to_celsius": True}}),
                ("variables", {"temperature": ""}),
                ("variables", {"temperature": True}),
                ("variables", {"temperature": False})):
            config = copy.deepcopy(self.config)
            config["processing"]["unit_conversions"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_unit_conversions(config)


if __name__ == "__main__":
    unittest.main()
