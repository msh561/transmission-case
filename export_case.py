"""Выгрузка рисунков ноутбука и исходных точек для графиков в Overleaf."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context


def save_figure(fig, stem, output="outputs"):
    """Сохраняем до plt.show(), пока ноутбук не закрыл окно рисунка."""
    folder = Path(output) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    # В PDF встраиваем шрифт с кириллицей. Для растровой копии задаём 300 dpi.
    with rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"{stem}.{ext}", dpi=300, bbox_inches="tight",
                        pad_inches=0.1, facecolor="white")


def save_tables(tables, output="outputs"):
    """CSV для проверки чисел в тексте и таблицах. Сохраняем названия строк."""
    folder = Path(output) / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", encoding="utf-8-sig",
                     index=not isinstance(table.index, pd.RangeIndex))


def save_plot_data(key, R, S, F, dates, money, curve, timing, regimes, output="outputs"):
    """Исходные точки для обеих работ. Единицы откликов — б.п. на +100 б.п."""
    folder = Path(output) / "data"
    folder.mkdir(parents=True, exist_ok=True)

    def write(stem, data):
        pd.DataFrame(data).to_csv(folder / f"{stem}.dat", sep=" ", index=False,
                                  float_format="%.6f", na_rep="nan")

    def year(index):
        return 2019 + (index - pd.Timestamp("2019-01-01")).days / 365.25

    # Последнее наблюдение недели для ОФЗ. Отдельные линии до и после паузы.
    changes = key.loc[key.ne(key.shift()) | (key.index == key.index[-1])]
    write("key", {"x": year(changes.index), "rate": changes})
    for block, part in F.groupby("block"):
        last = part.groupby(part.index.to_period("W-FRI")).tail(1)
        write(f"ofz{block}", {"x": year(last.index), "short": last.y100, "long": last.y1000})

    # Недельные средние нужны лишь для рисунка. Разбиение оценено на дневных данных.
    for stem, data in [("spread_ru", R), ("spread_rs", S)]:
        weekly = data.spread.groupby(data.index.to_period("W-FRI")).mean()
        write(stem, {"x": year(weekly.index.end_time.normalize()), "d": 100 * weekly})
    groups = pd.DatetimeIndex(dates).searchsorted(R.index, side="right")
    means = 100 * R.spread.groupby(groups).mean()
    bounds = pd.DatetimeIndex([R.index[0], *dates, R.index[-1]])
    write("spread_avg", {"x": year(bounds), "mean": [*means, means.iloc[-1]]})

    # Для симметричных 95%-х интервалов достаточно оценки v и полуширины e.
    def interval(df):
        return pd.DataFrame({"v": 100 * df.beta, "e": 100 * (df.high - df.beta)})

    instruments = ["RUONIA", "RUSFAR"]
    response = pd.DataFrame({"h": money["RUONIA"].index}).set_index("h")
    for j, instrument in enumerate(instruments):
        response[[f"b{j}", f"e{j}"]] = interval(money[instrument])
        # Небольшой сдвиг разводит маркеры. Истинный горизонт хранится в h.
        response[f"x{j}"] = response.index + (-.08 if j == 0 else .08)
    write("money", response.reset_index())

    first = pd.DataFrame({term: table.loc[0] for term, table in curve.items()}).T
    write("maturity", interval(first.sort_index()).rename_axis("t").reset_index())
    summary = pd.concat([interval(money[name].loc[[0]]) for name in instruments]
                        + [interval(first.loc[[1, 5, 10]])], ignore_index=True)
    summary["i"] = [0, 1, 2.6, 3.6, 4.6]
    write("summary", summary)

    def positions(n):
        rows = np.arange(n)
        return pd.DataFrame({"a": rows - .14, "b": rows + .14})

    terms = ["1 год", "5 лет", "10 лет", "1 год − 10 лет"]
    calendar = positions(len(terms))
    for prefix, event in [("A", "Объявление"), ("B", "Вступление в силу")]:
        calendar[[prefix, "e" + prefix]] = interval(timing[event].loc[terms]).to_numpy()
    write("calendar", calendar)

    cycles = positions(len(regimes["RUONIA"]))
    for j, name in enumerate(instruments):
        cycles[f"g{j}"] = 100 * regimes[name].gamma.to_numpy()
        cycles[f"eg{j}"] = 100 * 1.959964 * regimes[name].se_gamma.to_numpy()
    write("cycles", cycles)
