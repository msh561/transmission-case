"""Запуск из корня проекта командой python -m unittest -v."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from transmission import ecm, exclude_window, market_panel, mean_breaks, projection, weekly


class TransmissionTests(unittest.TestCase):
    def setUp(self):
        # Синтетические данные с известным календарём для проверки границ.
        rng = np.random.default_rng(42)
        self.index = pd.bdate_range("2020-01-01", periods=300)
        self.key = pd.Series(5 + rng.normal(size=300).cumsum(), index=self.index)
        y = pd.DataFrame({"rate": self.key + rng.normal(size=300)})
        self.full = market_panel(y, self.key)

    def test_calendar_and_date_alignment(self):
        # Проверяем архив решений по фактическому файлу ставок.
        root = Path(__file__).parent / "data"
        key = pd.read_excel(root / "key_rate.xlsx", sheet_name="Лист 1",
                            header=1, index_col=0).iloc[:, 0].sort_index()
        delta = key.diff().loc["2018-11-01":]
        events = pd.read_csv(root / "decisions.csv", parse_dates=[0, 1])
        self.assertListEqual(events.effective_date.tolist(), delta.index[delta.ne(0)].tolist())
        self.assertEqual((events.decision_date < events.effective_date).sum(), 41)
        raw = pd.read_csv(root / "moex_gcurve_params.csv", sep=";", skiprows=2)
        raw.index = pd.to_datetime(raw.tradedate, format="%d.%m.%Y")
        curve = market_panel(raw.loc["2018-11-01":], key)
        self.assertAlmostEqual(delta.loc["2022-02-28"], 10.5)
        self.assertEqual(curve.loc["2022-03-21", "dk"], 0)
        self.assertEqual(curve.dk.ne(0).sum(), 42)
        self.assertListEqual(curve.index[curve.block.diff().eq(1)].tolist(),
                             [pd.Timestamp("2022-03-21")])

    def test_gap_and_long_horizon(self):
        # Удаление строк не должно создавать искусственное изменение ставки.
        a, b = self.index[120], self.index[150]
        cut = exclude_window(self.full, a, b)
        direct = market_panel(cut[["rate"]], self.key)
        pd.testing.assert_frame_equal(cut, direct)
        fit = projection(cut, "rate", 20, lags=5)
        expected = self.index[6:100].append(self.index[157:280])
        pd.testing.assert_index_equal(fit.resid.index, expected)
        self.assertGreaterEqual(fit.cov_kwds["maxlags"], 20)

    def test_full_sample_matches_standard_hac(self):
        # На непрерывной выборке сравниваем со стандартным Newey–West.
        fit = projection(self.full, "rate", 5)
        ref = sm.OLS(fit.model.endog, fit.model.exog).fit(
            cov_type="HAC", cov_kwds={"maxlags": fit.cov_kwds["maxlags"]})
        np.testing.assert_allclose(fit.cov_params(), ref.cov_params(), atol=1e-10)
        response = self.full.rate.shift(-5) - self.full.rate.shift(1)
        np.testing.assert_allclose(fit.model.endog, response.loc[fit.resid.index])

    def test_weekly_gap(self):
        # Строки по разные стороны пропуска не должны стать соседними неделями.
        cut = exclude_window(self.full, self.index[120], self.index[150])
        weeks = weekly(cut, "rate")
        first = weeks.loc[self.index[151]:].iloc[0]
        self.assertTrue(pd.isna(first.dk))
        self.assertGreater(first.block, weeks.iloc[0].block)

    def test_first_change_is_in_new_regime(self):
        # Не теряем и не дублируем изменение на границе режима.
        table, _, fit = ecm(self.full, "rate", [self.index[120]])
        self.assertListEqual(table.moves.tolist(), [118, 180])
        self.assertEqual(int(fit.nobs), len(self.full) - 2)

    def test_selected_mean_break(self):
        # Два хорошо разделённых уровня дают один разрыв на первой дате нового уровня.
        noise = np.tile([-.05, .05], len(self.index) // 2)
        y = pd.Series((self.index >= self.index[145]) + noise, index=self.index)
        options = mean_breaks(y, max_breaks=2)
        self.assertListEqual(options.loc[options.bic.idxmin(), "dates"], [self.index[145]])


if __name__ == "__main__":
    unittest.main()
