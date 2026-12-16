"""Расчёты для transmission_case.ipynb. Ставки и их изменения измеряются в п.п."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.sandwich_covariance import S_nw_panel, weights_bartlett


def market_panel(data, key):
    """Сохраняем даты инструмента. Заполнять вперёд можно только действующую ставку."""
    panel = data.sort_index().copy()
    key = key.sort_index()
    index = panel.index
    panel["key_rate"] = key.reindex(index, method="ffill")

    # Дифференцируем ДО объединения. Повышение 28.02 не переносится на 21.03.
    delta = key.diff().fillna(0)
    panel["dk"] = delta.reindex(index, fill_value=0)
    # Если между сессиями пропущено изменение ставки, начинаем новый отрезок.
    # Число событий обнаружит даже два противоположных изменения с суммой ноль.
    events = delta.ne(0).cumsum().reindex(index, method="ffill")
    missed = events.diff().gt(panel["dk"].ne(0).astype(int))
    panel["block"] = missed.cumsum()
    return panel


def exclude_window(panel, start, end):
    """Вырезаем период целиком, не соединяя оставшиеся части ряда."""
    left = panel.index < pd.Timestamp(start)
    right = panel.index > pd.Timestamp(end)
    out = panel.loc[left | right].copy()
    out.loc[out.index > pd.Timestamp(end), "block"] += 1
    return out


def weekly(panel, target):
    """Недельные закрытия. Пустая неделя или разрыв внутри недели разделяют ряд."""
    weeks = panel[[target, "key_rate", "block"]].resample("W-FRI").last()
    weeks["block"] = weeks["block"].ne(weeks["block"].shift()).cumsum()
    # Даже соседние пятницы могут относиться к разным отрезкам.
    weeks["dk"] = weeks.groupby("block")["key_rate"].diff()
    return weeks.dropna(subset=[target])


def fit_hac(y, x, block, horizon=0):
    """МНК с ядром Бартлетта внутри каждого непрерывного отрезка."""
    # Одинаковая частота внутри отрезка. Не склеиваем остатки через вырезанные окна.
    valid = y.notna() & x.notna().all(axis=1)
    groups = (block.ne(block.shift()) | ~valid).cumsum()[valid]
    n = int(valid.sum())
    # Как минимум h лагов для перекрывающихся накопленных изменений.
    bandwidth = max(horizon, int(4 * (n / 100) ** 0.25))
    return sm.OLS(y[valid], x[valid]).fit(
        cov_type="hac-panel", use_t=False,
        cov_kwds=dict(groups=groups.to_numpy(), maxlags=bandwidth,
                      use_correction=False, df_correction=False),
    )


def projection(panel, target, h, lags=5, change="dk", controls=(), *, incremental=False):
    """Отклик до t+h от уровня t−1 или, при incremental=True, от уровня t."""
    if incremental and h < 1:
        raise ValueError("Для изменения после дня события нужен горизонт не менее одной сессии.")
    y, dk = panel[target], panel[change]
    x = pd.DataFrame({"const": 1.0, "change": dk})
    dy = y.diff()
    for lag in range(1, lags + 1):
        x[f"dk{lag}"] = dk.shift(lag)
        x[f"dy{lag}"] = dy.shift(lag)
    for name in controls:
        x[name] = panel[name].shift(1)

    # Самая ранняя дата нужна для Δy[t−lags], последняя — для y[t+h].
    # Нельзя использовать даже те строки, где через разрыв проходит только один лаг.
    block = panel["block"]
    inside = block.shift(lags + 1).eq(block.shift(-h))
    # Меняем только левую точку отклика. Лаги и правый край окна остаются
    # общими, поэтому можно проверить дополнительный перенос одной регрессией.
    baseline = y if incremental else y.shift(1)
    response = (y.shift(-h) - baseline).where(inside)
    return fit_hac(response, x, block, h)


def projections(panel, target, horizons, change="dk", **kwargs):
    """Интервалы, число событий и окон с последующим изменением ставки."""
    event = panel[change].notna() & panel[change].ne(0)
    count = event.cumsum()
    out = []
    for h in horizons:
        model = projection(panel, target, h, change=change, **kwargs)
        lo, hi = model.conf_int().loc["change"]
        # Учитываем только даты из регрессии. В интервал (t, t+h] не входит
        # само событие, а окно с несколькими новыми решениями считаем один раз.
        used = event.loc[model.resid.index]
        later = count.shift(-h).gt(count).loc[used.index]
        out.append(dict(h=h, beta=model.params["change"], se=model.bse["change"],
                        low=lo, high=hi, n=int(model.nobs),
                        moves=int(used.sum()), followups=int((used & later).sum()),
                        bandwidth=model.cov_kwds["maxlags"]))
    return pd.DataFrame(out).set_index("h")


def compare_responses(first, second):
    """Разность коэффициентов двух проекций на общих датах с совместной HAC-ошибкой."""
    # После удаления начальных лагов номера групп могут быть разными.
    # Для ковариации важны только позиции разрывов внутри общей выборки.
    breaks = np.flatnonzero(np.diff(first.cov_kwds["groups"])) + 1
    bandwidth = first.cov_kwds["maxlags"]
    if (not first.resid.index.equals(second.resid.index)
            or not np.array_equal(breaks, np.flatnonzero(np.diff(second.cov_kwds["groups"])) + 1)
            or bandwidth != second.cov_kwds["maxlags"]):
        raise ValueError("Для сравнения нужны одинаковые даты, отрезки и число лагов HAC.")

    def influence(fit):
        # Строка (X'X)^(-1)X' даёт вес каждой даты в оценке коэффициента.
        # У двух моделей могут различаться регрессоры, в том числе лаги.
        j = fit.model.exog_names.index("change")
        return fit.model.pinv_wexog[j] * fit.resid.to_numpy()

    # Сначала берём разность по каждой дате. Тогда в дисперсию входят
    # и ковариация в один день, и взаимные ковариации с лагами внутри отрезка.
    diff = influence(first) - influence(second)
    edges = np.r_[0, breaks, len(diff)]
    blocks = list(zip(edges[:-1], edges[1:]))
    var = S_nw_panel(diff[:, None], weights_bartlett(bandwidth), blocks)[0, 0]
    se = np.sqrt(var)
    beta = first.params["change"] - second.params["change"]
    margin = norm.ppf(.975) * se
    return dict(beta=beta, se=se, low=beta - margin, high=beta + margin,
                p=2 * norm.sf(abs(beta) / se) if se > 0 else np.nan)


def mean_breaks(series, max_breaks=3, min_frac=0.08):
    """Подбор сдвигов среднего по BIC. Даты служат для описания спреда."""
    # Префиксные суммы позволяют сравнить разбиения без повторного обхода сегментов.
    y = series.to_numpy()
    n = len(y)
    m = int(np.ceil(n * min_frac))
    totals = np.r_[0, np.cumsum(y)]
    squares = np.r_[0, np.cumsum(y ** 2)]
    loss = np.full((max_breaks + 2, n + 1), np.inf)
    previous = np.zeros_like(loss, dtype=int)
    loss[0, 0] = 0
    rows = []
    for k in range(1, max_breaks + 2):
        for end in range(k * m, n + 1):
            start = np.arange((k - 1) * m, end - m + 1) if k > 1 else np.array([0])
            sse = squares[end] - squares[start] - (totals[end] - totals[start]) ** 2 / (end - start)
            candidates = loss[k - 1, start] + sse
            best = candidates.argmin()
            loss[k, end], previous[k, end] = candidates[best], start[best]
        dates, j = [], n
        for segment in range(k, 1, -1):
            j = previous[segment, j]
            dates.append(series.index[j])
        # По одному среднему на сегмент и одна общая дисперсия.
        bic = n * np.log(loss[k, n] / n) + (k + 1) * np.log(n)
        rows.append(dict(segments=k, bic=bic, dates=dates[::-1]))
    return pd.DataFrame(rows).set_index("segments")


def ecm(panel, target, cuts, beta=1.0):
    """ECM со всеми коэффициентами по режимам и проверкой их равенства."""
    # Сначала берём лаги, затем относим t к одному периоду. Первая дата нового
    # режима использует фактическую историю, включая последний день прошлого режима.
    y, key = panel[target], panel["key_rate"]
    dy = y.diff()
    design = pd.DataFrame(dict(const=1.0, ec=(y - beta * key).shift(),
                               dk=panel["dk"], dy=dy.shift()))
    reg = np.searchsorted(pd.to_datetime(cuts), panel.index, side="right")
    indicators = pd.get_dummies(pd.Series(reg, index=panel.index), dtype=float)
    x = pd.concat([design.mul(col, axis=0).add_suffix(f"_{i}")
                   for i, col in indicators.items()], axis=1)
    inside = panel["block"].eq(panel["block"].shift(2))
    fit = fit_hac(dy.where(inside), x, panel["block"])
    stats = []
    for i in indicators:
        ix = fit.resid.index.intersection(panel.index[reg == i])
        stats.append(dict(n=len(ix), moves=int(panel.loc[ix, "dk"].ne(0).sum()),
                          lam=fit.params[f"ec_{i}"], se_lam=fit.bse[f"ec_{i}"],
                          gamma=fit.params[f"dk_{i}"], se_gamma=fit.bse[f"dk_{i}"]))
    # Совместное H0 для всех режимов, отдельно для λ и γ.
    p = {}
    for term in ("ec", "dk"):
        restrictions = [f"{term}_{i} = {term}_0" for i in list(indicators)[1:]]
        p[term] = float(fit.wald_test(restrictions, scalar=True).pvalue)
    return pd.DataFrame(stats), p, fit
