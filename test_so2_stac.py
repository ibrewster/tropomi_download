import importlib.util
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import shapely
from shapely.validation import explain_validity


MODULE_PATH = Path(__file__).with_name("Download SO2CBR.py")
MODULE_SPEC = importlib.util.spec_from_file_location("download_so2_cbr", MODULE_PATH)
download_so2_cbr = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = download_so2_cbr
MODULE_SPEC.loader.exec_module(download_so2_cbr)


class SearchGeometryTests(unittest.TestCase):
    def setUp(self):
        self.original_sectors = download_so2_cbr.config.SECTORS
        download_so2_cbr.get_search_geometry.cache_clear()

    def tearDown(self):
        download_so2_cbr.config.SECTORS = self.original_sectors
        download_so2_cbr.get_search_geometry.cache_clear()

    def test_geometry_is_cached_across_date_windows(self):
        download_so2_cbr.config.SECTORS = [[-10, -9, 10, 11]]
        search = Mock()
        search.matched.return_value = 0
        search.items.return_value = []

        with patch.object(download_so2_cbr, "ItemSearch", return_value=search) as item_search:
            download_so2_cbr.get_alaska_products(datetime(2019, 11, 3), datetime(2019, 11, 10))
            download_so2_cbr.get_alaska_products(datetime(2019, 10, 27), datetime(2019, 11, 3))

        self.assertEqual(item_search.call_count, 2)
        first_search = item_search.call_args_list[0].kwargs
        second_search = item_search.call_args_list[1].kwargs
        self.assertIs(first_search["intersects"], second_search["intersects"])
        self.assertEqual(first_search["datetime"], [datetime(2019, 11, 3), datetime(2019, 11, 10)])
        self.assertEqual(second_search["datetime"], [datetime(2019, 10, 27), datetime(2019, 11, 3)])
        self.assertEqual(item_search.call_args_list[0].kwargs["method"], "POST")
        self.assertEqual(first_search["filter"], download_so2_cbr._COBRA_ID_FILTER)
        self.assertEqual(first_search["filter_lang"], "cql2-json")

    def test_invalid_geometry_raises_with_validity_explanation(self):
        download_so2_cbr.config.SECTORS = [[0, 2, 0, 2], [1, 3, 1, 3]]
        geometry = shapely.geometry.MultiPolygon([
            [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]],
            [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]],
        ])

        with self.assertRaises(ValueError) as error:
            download_so2_cbr.get_search_geometry()

        self.assertIn(explain_validity(geometry), str(error.exception))

    def test_product_id_filter_is_kept_as_an_exact_local_check(self):
        patterns = [
            condition["args"][1]
            for condition in download_so2_cbr._COBRA_ID_FILTER["args"]
        ]

        self.assertEqual(patterns, ["%020700%", "%020800%"])
        self.assertTrue(download_so2_cbr._is_cobra_product_id("S5P_020700_PRODUCT"))
        self.assertTrue(download_so2_cbr._is_cobra_product_id("S5P_020800_PRODUCT"))
        self.assertFalse(download_so2_cbr._is_cobra_product_id("S5P_020900_PRODUCT"))
        self.assertFalse(download_so2_cbr._is_cobra_product_id("S5P_0207000_PRODUCT"))


if __name__ == "__main__":
    unittest.main()