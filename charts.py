import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.dates import DateFormatter, DayLocator

INK = "#142e44"
PURPLE = "#4c4eb5"


def plot_week(test, start="2012-11-12"):
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(days=7)
    week = test[(test.index >= start) & (test.index < end)]
    if week.empty:
        raise ValueError("Choose a week between October and December 2012")
    fig, (line, errors) = plt.subplots(
        2, 1, figsize=(12, 5.7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.105, top=0.77, hspace=0.22)
    fig.text(
        0.06, 0.918, "Сколько велосипедов возьмут завтра?", fontsize=18, weight="bold", color=INK
    )
    fig.text(
        0.06,
        0.854,
        "Прокаты в час   /   "
        + start.strftime("%d.%m.%Y")
        + " – "
        + (end - pd.Timedelta(days=1)).strftime("%d.%m.%Y"),
        color="#455d6c",
        fontsize=11,
    )
    for ax in (line, errors):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor="#455d6c")
        ax.grid(color="#dce4e8", lw=0.8)
        ax.set_axisbelow(True)
    line.fill_between(
        week.index, week.low, week.high, color="#e1e2fa", alpha=0.85, label="Целевой интервал 90%"
    )
    line.plot(week.index, week.forecast, color=PURPLE, lw=2, label="Среднее за 4 недели")
    line.plot(week.index, week.actual, color="#0b806d", lw=1.8, label="Факт")
    line.legend(loc="lower right", bbox_to_anchor=(1, 1.08), ncol=3, frameon=False, fontsize=9)
    line.set_ylim(bottom=0)
    line.set_xlim(start, end)
    errors.axhline(0, color=INK, lw=0.7)
    errors.bar(
        week.index,
        week.error,
        width=0.034,
        color=["#bb4b35" if n > 0 else "#26889a" for n in week.error],
    )
    errors.set_title(
        "Прогноз минус факт  ·  выше нуля — спрос завышен", loc="left", fontsize=10, color=INK
    )
    errors.xaxis.set_major_locator(DayLocator())
    errors.xaxis.set_major_formatter(DateFormatter("%d.%m"))
    return fig


def plot_mae(monthly):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    fig.subplots_adjust(left=0.09, right=0.94, bottom=0.14, top=0.77)
    fig.text(
        0.065, 0.9, "Как менялась средняя ошибка за час", fontsize=16, weight="bold", color=INK
    )
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce4e8")
    ax.tick_params(length=0, pad=7, labelcolor="#455d6c")
    ax.axvspan(2.5, 5.25, color="#eff1fa")
    for col, name, color in [
        ("week_ago", "Неделю назад", "#83929c"),
        ("four_weeks", "4 недели", PURPLE),
        ("ridge", "Ridge", "#077466"),
        ("boosting", "Бустинг", "#c96032"),
    ]:
        ax.plot(range(6), monthly[col], color=color, lw=2.2, marker="o", label=name)
    ax.set_xticks(range(6), ["Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь"])
    ax.set(xlim=(-0.2, 5.25), ylim=(30, 87))
    ax.text(2.62, 82, "Контрольный период", color=PURPLE, fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), frameon=False, ncol=4, fontsize=9)
    return fig


if __name__ == "__main__":
    from forecast import REPORT, run

    test, chosen, _ = run()
    plot_week(test).savefig(REPORT / "week.png", dpi=140)
    monthly = pd.read_csv(REPORT / "monthly.csv").pivot(
        index="month", columns="model", values="mae"
    )
    plot_mae(monthly).savefig(REPORT / "errors.png", dpi=140)
