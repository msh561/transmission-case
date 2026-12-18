"""Проверки выгрузки во временную папку без перезаписи результатов проекта."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from matplotlib.figure import Figure

from export_case import save_figure, save_plot_data, save_tables


class ExportTests(unittest.TestCase):
    def test_formats_and_table_labels(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "outputs"
            fig = Figure(figsize=(2, 1))
            fig.subplots().plot([1, 2])
            save_figure(fig, "rates", out)
            base = out / "figures" / "rates"
            self.assertTrue(base.with_suffix(".pdf").read_bytes().startswith(b"%PDF-"))
            self.assertTrue(base.with_suffix(".png").read_bytes().startswith(b"\x89PNG"))
            table = pd.DataFrame({"Отклик": [0.5]}, index=["1 год"])
            save_tables({"test": table}, out)
            pd.testing.assert_frame_equal(pd.read_csv(out / "tables/test.csv", index_col=0), table)

    def test_chart_dates_units_and_intervals(self):
        dates = pd.to_datetime(["2022-02-24", "2022-02-25", "2022-03-21", "2022-03-22"])
        key = pd.Series([9.5, 9.5, 20, 20], index=dates)
        market = pd.DataFrame({"spread": [-.2, -.1, .2, .4]}, index=dates)
        ofz = pd.DataFrame({"block": [0, 0, 1, 1], "y100": key, "y1000": key + 1})
        lp = pd.DataFrame({"beta": [.8, .9], "high": [.85, 1.]}, index=[0, 5])
        money = dict.fromkeys(["RUONIA", "RUSFAR"], lp)
        curve = dict.fromkeys([1, 5, 10], lp)
        rows = ["1 год", "5 лет", "10 лет", "1 год − 10 лет"]
        timing = dict.fromkeys(["Объявление", "Вступление в силу"],
                               pd.DataFrame({"beta": .2, "high": .3}, index=rows))
        regimes = dict.fromkeys(money, pd.DataFrame({"gamma": [.5], "se_gamma": [.1]}))
        with TemporaryDirectory() as tmp:
            save_plot_data(key, market, market, ofz, dates[2:3], money, curve,
                           timing, regimes, tmp)

            def read(name):
                return pd.read_csv(Path(tmp) / "data" / f"{name}.dat", sep=" ")

            self.assertEqual(list(read("ofz0").short), [9.5])
            self.assertEqual(list(read("ofz1").short), [20])
            self.assertEqual(list(read("spread_avg")["mean"]), [-15, 30, 30])
            self.assertEqual(list(read("money").h), [0, 5])
            self.assertEqual(list(read("money").b0), [80, 90])
            self.assertEqual(list(read("money").e0), [5, 10])
            self.assertEqual(list(read("summary").v), [80, 80, 80, 80, 80])
            self.assertEqual(list(read("calendar").A), [20] * 4)
            self.assertEqual(list(read("cycles").g0), [50])

